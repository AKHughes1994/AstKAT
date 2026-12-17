"""
AstKAT source extraction.

Runs the source finder chosen by EXTRACTION.method, PyBDSF ('pybdsf') or the
AstKAT finder ('astkat', finder.py), on every epoch image and on the deep image,
in parallel as cores and memory allow (run_extractions); records the
observation properties of each epoch; and sets the project phase centre in
astkat.yaml from the image headers. Both finders write the same FITS source
list (PyBDSF's columns), so the later steps do not depend on the choice.

Usage
    python extraction.py

Writes
    extract_files/catalog_{DATE-OBS}_{project}.fits  one source list per epoch (either finder)
    extract_files/catalog_deep_{project}.fits        source list of the deep image
    results/observation_properties.json              per-epoch metadata, in time order
"""

import csv
import json
import multiprocessing
import os
import resource
import sys
import re
import textwrap
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import nullcontext
from pathlib import Path

import yaml
from astropy.coordinates import Angle, SkyCoord
from astropy.io import fits

try:
    from .utils import (msg, title, remove_observation_properties_entries, is_simulated, load_system_resources,
                        extraction_settings, epoch_image_paths)
    from .finder import extract_image
except ImportError:
    from utils import (msg, title, remove_observation_properties_entries, is_simulated, load_system_resources,
                       extraction_settings, epoch_image_paths)
    from finder import extract_image

try:
    from threadpoolctl import threadpool_limits   # caps the AstKAT finder's BLAS threads in a parallel worker
except ImportError:
    threadpool_limits = None

# PyBDSF's Gaussian fitter reports hitting its evaluation limit on some islands; harmless here.
warnings.filterwarnings("ignore", message=r"Number of calls to function has reached maxfev",
                        category=RuntimeWarning)


CONFIG_FILE = Path('astkat_files') / 'astkat.yaml'
CATALOG_DIR = Path('extract_files')
RESULTS_DIR = Path('results')

DEEP_SNR_THRESHOLD = 7.0        # detection threshold for the deep image (either finder), as THRESHOLDS.snr_threshold
                                # ... keeps
DEEP_ISLAND_THRESHOLD = 5.0     # PyBDSF thresh_isl for the deep image; high, so faint wings do not join neighbours
DEEP_GROUP_BY_ISLAND = False    # deep image: each source its own entry, not one per island at the flux centroid
DEEP_FIX_TO_BEAM = False        # deep image: Gaussian shapes fitted, as the stacked PSF need not match the header beam
DEEP_RMS_FACTOR = 0.25          # a fixed BOOKKEEPING.rms is scaled by this for the deep image
PHASE_CENTRE_TOLERANCE_ARCSEC = 1e-3
MEMORY_HEADROOM = 1.5           # parallel images are budgeted this times the first image's measured peak memory


# ============================================================================
# IMAGES AND PHASE CENTRE
# ============================================================================

def find_images(config):
    """
    Epoch images and the deep image.

    Epoch images are every FITS file in BOOKKEEPING.image_dir apart from the
    deep image, sorted by name. The deep image (BOOKKEEPING.deep_image) may
    sit anywhere.

    Returns
    -------
    (epoch_images, deep_image)
        A list of paths, and a path or None.
    """
    bookkeeping = config['BOOKKEEPING']
    image_dir = Path(bookkeeping.get('image_dir', '.'))
    if not image_dir.exists():
        raise FileNotFoundError(f"Image directory not found: {image_dir}")

    deep_image = bookkeeping.get('deep_image', False)
    deep_path = Path(deep_image) if isinstance(deep_image, str) else None
    if deep_path is not None and not deep_path.exists():
        raise FileNotFoundError(f"Deep image not found: {deep_path}")

    epoch_images = [str(p) for p in epoch_image_paths(image_dir, None if deep_path is None else deep_path.name)]
    if not epoch_images:
        raise FileNotFoundError(f"No epoch images found in {image_dir}")

    msg(f"Found {len(epoch_images)} epoch images in {image_dir}")
    if deep_path is not None:
        msg(f"Deep image: {deep_path}")
    return epoch_images, (str(deep_path) if deep_path is not None else None)


def _header_phase_centre(header):
    """Phase centre (CRVAL1, CRVAL2 in their CUNIT units) as a SkyCoord, or None if absent."""
    ra, dec = header.get('CRVAL1'), header.get('CRVAL2')
    if ra is None or dec is None:
        return None
    return SkyCoord(Angle(float(ra), unit=header.get('CUNIT1', 'deg')),
                    Angle(float(dec), unit=header.get('CUNIT2', 'deg')), frame='icrs')


def common_phase_centre(images):
    """
    Phase centre shared by all epoch images.

    Raises
    ------
    ValueError
        If any image lacks CRVAL1/CRVAL2 or its phase centre differs from the
        first image's by more than PHASE_CENTRE_TOLERANCE_ARCSEC.
    """
    centre = _header_phase_centre(fits.getheader(images[0]))
    if centre is None:
        raise ValueError(f"No phase centre (CRVAL1/CRVAL2) in {Path(images[0]).name}")

    mismatches = []
    for image in images[1:]:
        other = _header_phase_centre(fits.getheader(image))
        if other is None:
            mismatches.append(f"{Path(image).name}: no CRVAL1/CRVAL2")
        elif centre.separation(other).arcsec > PHASE_CENTRE_TOLERANCE_ARCSEC:
            mismatches.append(f"{Path(image).name}: RA={other.ra.deg:.9f}, Dec={other.dec.deg:.9f} deg, "
                              f"{centre.separation(other).arcsec:.4f} arcsec from the first image")
    if mismatches:
        for line in mismatches[:10]:
            msg(f"  {line}")
        raise ValueError(f"{len(mismatches)} epoch image(s) do not share the phase centre of "
                         f"{Path(images[0]).name} (tolerance {PHASE_CENTRE_TOLERANCE_ARCSEC} arcsec)")
    return centre


def phase_centre_string(centre):
    """A phase centre as BOOKKEEPING.phase_ctr stores it, 'HH:MM:SS.sssss +DD:MM:SS.ssss'."""
    return (f"{centre.ra.wrap_at('24h').to_string(unit='hourangle', sep=':', precision=5)} "
            f"{centre.dec.to_string(unit='deg', sep=':', precision=4, alwayssign=True)}")


def write_phase_centre(centre, config_file=CONFIG_FILE):
    """Set BOOKKEEPING.phase_ctr in astkat.yaml (see phase_centre_string)."""
    with open(config_file, 'r') as f:
        config = yaml.safe_load(f)
    config['BOOKKEEPING']['phase_ctr'] = phase_centre_string(centre)
    with open(config_file, 'w') as f:
        yaml.dump(config, f, default_flow_style=False, indent=2)
    msg(f"Phase centre {config['BOOKKEEPING']['phase_ctr']} written to {config_file}")


# ============================================================================
# OBSERVATION PROPERTIES
# ============================================================================

def image_properties(image_path):
    """
    Header properties of one epoch image.

    Returns
    -------
    dict
        image_identifier, obs_isot (DATE-OBS), bmaj_deg, bmin_deg, bpa_deg
        (wrapped to [-90, 90)), freq_ghz (CRVAL3), cdelt1_deg and cdelt2_deg
        (absolute pixel sizes).
    """
    header = fits.getheader(image_path)
    freq_hz = header.get('CRVAL3', 0.0)
    return {
        'image_identifier': Path(image_path).name,
        'obs_isot': header.get('DATE-OBS', 'unknown'),
        'bmaj_deg': header.get('BMAJ', 0.0),
        'bmin_deg': header.get('BMIN', 0.0),
        'bpa_deg': ((header.get('BPA', 0.0) + 90) % 180) - 90,
        'freq_ghz': freq_hz / 1e9 if freq_hz > 0 else 0.0,
        'cdelt1_deg': abs(header.get('CDELT1', 0.0)),
        'cdelt2_deg': abs(header.get('CDELT2', 0.0)),
    }


def write_observation_properties(images, results_dir=RESULTS_DIR):
    """
    Save the properties of all epoch images to observation_properties.json, in time order.

    Each property is stored as a list with one entry per epoch, so the file
    lines up with the matched catalogue's epoch axis.
    """
    properties = sorted((image_properties(im) for im in images), key=lambda p: p['obs_isot'])
    table = {key: [p[key] for p in properties] for key in properties[0]}
    out_file = Path(results_dir) / 'observation_properties.json'
    with open(out_file, 'w') as f:
        json.dump(table, f, indent=4)
    msg(f"Saved observation properties for {len(properties)} epochs: {out_file}")
    return out_file


def remove_failed_epoch(image_path, results_dir=RESULTS_DIR):
    """
    Drop an epoch whose extraction failed from the bookkeeping files.

    Removes its entry from observation_properties.json and, for simulations
    whose per_epoch_offsets.csv sits next to the images, the truth row whose
    epoch_index matches the number at the end of the image file name.
    """
    remove_observation_properties_entries(Path(results_dir) / 'observation_properties.json',
                                          image_identifiers_to_remove=[Path(image_path).name],
                                          reason="source extraction failed")

    match = re.search(r'(\d+)(?=\.fits$)', Path(image_path).name)
    csv_path = Path(image_path).parent / 'per_epoch_offsets.csv'
    if not match or not csv_path.exists():
        return

    epoch_index = int(match.group(1))
    with open(csv_path, 'r', newline='') as f:
        rows = list(csv.DictReader(f))
    kept = [r for r in rows if int(r['epoch_index']) != epoch_index]
    if len(kept) == len(rows):
        return

    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(kept)
    msg(f"Removed epoch {epoch_index} from {csv_path.name} (source extraction failed)")


# ============================================================================
# SOURCE EXTRACTION
# ============================================================================

def catalogue_path(image_path, config, deep=False, output_dir=CATALOG_DIR):
    """The catalogue either finder writes for an image."""
    project_name = config['BOOKKEEPING'].get('project_name', 'astkat')
    if deep:
        return Path(output_dir) / f'catalog_deep_{project_name}.fits'
    obs_isot = fits.getheader(image_path).get('DATE-OBS', 'unknown')
    return Path(output_dir) / f'catalog_{obs_isot}_{project_name}.fits'


def fixed_rms(image_path, config, deep=False):
    """
    The fixed rms that replaces a finder's measured noise, or None to measure it.

    BOOKKEEPING.rms, scaled by DEEP_RMS_FACTOR for the deep image; in a simulated project an epoch image's own
    NOISE header, the unit rms times its flux scale, takes its place.
    """
    rms = config['BOOKKEEPING'].get('rms', False)
    if rms is False:
        return None
    if deep:
        return rms * DEEP_RMS_FACTOR
    noise = fits.getheader(image_path).get('NOISE') if is_simulated(config) else None
    return float(noise) if noise is not None else rms


def run_pybdsf(image_path, config, output_file, deep=False, ncores=None, log=msg):
    """
    PyBDSF on one image, its source list saved as a FITS catalogue.

    Uses the PYBDSF section of astkat.yaml and EXTRACTION.snr_threshold. The deep image uses
    DEEP_SNR_THRESHOLD, DEEP_ISLAND_THRESHOLD and DEEP_GROUP_BY_ISLAND instead: its round, wide stacked beam
    and low noise join neighbouring sources into one island, and grouping by island would place the reference
    of each at the island's flux centroid. A fixed rms (fixed_rms) replaces PyBDSF's noise map.

    Parameters
    ----------
    image_path : str
    config : dict
        Parsed astkat.yaml.
    output_file : Path
    deep : bool
        The image is the deep image.
    ncores : int or None
        Cores for PyBDSF's own Gaussian fitting; None leaves PyBDSF's default.
    log : callable
        Takes each log line.
    """
    pybdsf = config.get('PYBDSF', {})
    thresh_pix = DEEP_SNR_THRESHOLD if deep else extraction_settings(config)['snr_threshold']
    thresh_isl = DEEP_ISLAND_THRESHOLD if deep else pybdsf['thresh_isl']
    fix_to_beam = DEEP_FIX_TO_BEAM if deep else pybdsf.get('fix_to_beam', True)
    extra = dict(pybdsf.get('zargs') or {})
    if ncores is not None:
        extra.setdefault('ncores', ncores)   # PYBDSF.zargs ncores, if set, wins
    rms = fixed_rms(image_path, config, deep)
    if rms is not None:
        extra['rms_value'], extra['rms_map'] = rms, False

    log(f"PyBDSF on {Path(image_path).name}: thresh_pix={thresh_pix}, thresh_isl={thresh_isl}, "
        f"group_by_isl={DEEP_GROUP_BY_ISLAND if deep else True}, fix_to_beam={fix_to_beam}"
        + (f", extra arguments {extra}" if extra else ""))
    import bdsf
    img = bdsf.process_image(image_path,
                             thresh_pix=thresh_pix,
                             thresh_isl=thresh_isl,
                             fix_to_beam=fix_to_beam,
                             group_by_isl=DEEP_GROUP_BY_ISLAND if deep else True,
                             flag_maxsize_fwhm=pybdsf.get('flag_maxsize_fwhm', 0.1),
                             **extra)
    img.write_catalog(format='fits', catalog_type='srl', outfile=str(output_file), clobber=True)


def run_finder(image_path, config, output_file, deep=False, ncores=None, log=msg):
    """
    The AstKAT finder on one image, its source list saved as a FITS catalogue with PyBDSF's columns.

    Uses the FINDER section of astkat.yaml and EXTRACTION.snr_threshold (DEEP_SNR_THRESHOLD for the deep image;
    the finder separates neighbours by curvature, so it needs no deep island threshold), and fixed_rms. Arguments
    as run_pybdsf; ncores caps the BLAS threads.
    """
    threshold = DEEP_SNR_THRESHOLD if deep else extraction_settings(config)['snr_threshold']
    options = config.get('FINDER') or {}
    # FINDER save_rms: every image's rms map, or only the first epoch's as a reference (True reads as 'all')
    save = options.get('save_rms', 'first')
    if save not in ('all', 'first', True, False, None):
        raise ValueError(f"FINDER.save_rms must be 'all', 'first' or false, not {save!r}")
    first = (config.get('EXTRACTION') or {}).get('first_epoch')
    rms_file = (RESULTS_DIR / 'rms_maps' / f"{Path(image_path).stem}_rms.fits"
                if save in ('all', True) or (save == 'first' and Path(image_path).name == first) else None)
    log(f"AstKAT finder on {Path(image_path).name}")
    settings = ", ".join([f"snr_threshold={threshold}"] + [f"{k}={v}" for k, v in options.items()])
    for line in textwrap.wrap(settings, 100):
        log(f"  {line}")
    with threadpool_limits(ncores) if ncores and threadpool_limits else nullcontext():
        extract_image(image_path, output_file, threshold, options, fixed_rms(image_path, config, deep), log,
                      zoom_radius_deg=(config.get('MCMC') or {}).get('max_phase_offset_deg'), rms_file=rms_file)


def extract(image_path, config, overwrite=False, deep=False, ncores=None, log=msg):
    """
    The source finder of EXTRACTION.method on one image.

    Parameters
    ----------
    image_path : str
    config : dict
    overwrite : bool
        Re-run even if the catalogue exists.
    deep, ncores, log
        As run_pybdsf.

    Returns
    -------
    bool
        True on success or when an existing catalogue is kept.
    """
    method = extraction_settings(config)['method']
    image_name = Path(image_path).name
    output_file = catalogue_path(image_path, config, deep)
    if output_file.exists() and not overwrite:
        log(f"Catalogue exists for {image_name}; skipped (EXTRACTION.overwrite is false)")
        return True
    try:
        (run_finder if method == 'astkat' else run_pybdsf)(image_path, config, output_file, deep, ncores, log)
    except Exception as e:
        log(f"{'AstKAT finder' if method == 'astkat' else 'PyBDSF'} failed on {image_name}: {e}")
        return False
    log(f"Saved catalogue: {output_file}")
    return True


def _extract_task(image_path, config, deep, ncores):
    """extract in a worker: image_path, its result, its log lines and the worker's peak memory (GB, Linux kB)."""
    lines = []
    ok = extract(image_path, config, overwrite=True, deep=deep, ncores=ncores, log=lines.append)
    return image_path, ok, lines, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2


def run_extractions(jobs, config, overwrite, resources):
    """
    The source finder on every image: the first alone to measure its peak memory, then the rest in parallel.

    Images with a catalogue already are skipped first (unless overwrite).
    With EXTRACTION.parallel false (low-memory machines) the rest run one at a
    time in this process. Otherwise they run in spawned workers with
    OMP_NUM_THREADS=1: the first alone with every core for its fitting
    (PyBDSF's cores, or the finder's BLAS threads), then as many workers as
    cores and usable memory /
    (MEMORY_HEADROOM x its peak) allow, each with the cores left over; one
    worker when memory allows no more.

    Parameters
    ----------
    jobs : list of (str, bool)
        Image path and whether it is the deep image.
    config : dict
    overwrite : bool
    resources : dict
        From load_system_resources.

    Returns
    -------
    dict of str to bool
        Each image's extract result.
    """
    results, total = {}, len(jobs)
    for image, deep in jobs:
        if not overwrite and catalogue_path(image, config, deep).exists():
            msg(f"Catalogue exists for {Path(image).name}; skipped (EXTRACTION.overwrite is false)")
            results[image] = True
    jobs = [job for job in jobs if job[0] not in results]
    if not extraction_settings(config)['parallel']:
        # Low-memory machines: one image at a time in this process, fitting on the finder's default cores
        for image, deep in jobs:
            msg("")
            msg(f"({len(results) + 1}/{total}) {image}")
            results[image] = extract(image, config, overwrite=True, deep=deep)
        return results
    if not jobs:
        return results

    def run(pool_jobs, n_workers, ncores):
        peak = 0.0
        with ProcessPoolExecutor(n_workers, mp_context=multiprocessing.get_context('spawn')) as pool:
            futures = [pool.submit(_extract_task, image, config, deep, ncores) for image, deep in pool_jobs]
            for future in as_completed(futures):
                image, ok, lines, peak_gb = future.result()
                msg("")
                msg(f"({len(results) + 1}/{total}) {image}")
                for line in lines:
                    msg(line)
                msg(f"Peak memory {peak_gb:.2f} GB")
                results[image], peak = ok, max(peak, peak_gb)
        return peak

    cores = resources['optimal_processes_cpu']
    os.environ['OMP_NUM_THREADS'] = '1'   # inherited by spawned workers before they import numpy
    peak = run(jobs[:1], 1, cores)
    if len(jobs) > 1:
        by_memory = int(resources['usable_memory_gb'] / (MEMORY_HEADROOM * peak))
        n_workers = max(1, min(cores, by_memory, len(jobs) - 1))
        threads = max(1, cores // n_workers)
        msg("")
        msg(f"Parallel extraction of the remaining {len(jobs) - 1} images")
        msg(f"  memory   {resources['usable_memory_gb']:.1f} GB usable / ({MEMORY_HEADROOM:g} x {peak:.2f} GB peak per "
            f"image) = {by_memory} at once")
        msg(f"  cores    {cores}; images left {len(jobs) - 1}")
        msg(f"  so       {n_workers} process(es) = min of the three, each fitting on {cores} // {n_workers} = "
            f"{threads} core(s)")
        run(jobs[1:], n_workers, threads)
    return results


def extract_sources_from_images():
    """Extract sources from every epoch image and the deep image of the project."""
    title("AstKAT source extraction")
    with open(CONFIG_FILE, 'r') as f:
        config = yaml.safe_load(f)
    settings = extraction_settings(config)
    if settings['method'] == 'pybdsf':
        try:
            import bdsf  # noqa: F401  loaded here so the other steps run without PyBDSF installed
        except ImportError:
            sys.exit("PyBDSF is not installed; install it with: pip install 'astkat[extraction]' (see README), "
                     "or set EXTRACTION.method to 'astkat' for AstKAT's own finder")
    msg(f"Source finder: {'AstKAT finder' if settings['method'] == 'astkat' else 'PyBDSF'} (EXTRACTION.method)")
    if not CATALOG_DIR.exists() and Path('pybdsf_files').exists():
        sys.exit(f"The catalogue folder is now {CATALOG_DIR}/; rename it: mv pybdsf_files {CATALOG_DIR}")
    for d in (CATALOG_DIR, RESULTS_DIR):
        if not d.exists():
            raise FileNotFoundError(f"Directory {d} not found; run initialise.py first")

    epoch_images, deep_image = find_images(config)
    # The first epoch by name, whose rms map FINDER save_rms 'first' keeps; set for this run only, not written
    config.setdefault('EXTRACTION', {})['first_epoch'] = Path(epoch_images[0]).name

    # All epochs must share one phase centre; later steps measure every position relative to it.
    write_phase_centre(common_phase_centre(epoch_images))

    # Per-epoch times, beams and pixel sizes, in time order to line up with the catalogue epochs.
    obs_file = write_observation_properties(epoch_images)

    # Every epoch, and the deep image with its own thresholds (it becomes the matching reference), in parallel
    overwrite = settings['overwrite']
    jobs = [(image, False) for image in epoch_images] + ([(deep_image, True)] if deep_image else [])
    results = run_extractions(jobs, config, overwrite, load_system_resources())
    n_ok = sum(results.values())
    failed = [image for image in results if not results[image]]
    if failed and not settings['drop_failed']:
        # A failure is a fault to fix, not an epoch to lose quietly: nothing is dropped, and the run stops here
        msg("")
        msg(f"{len(failed)} image(s) failed (the reason is logged at each); the others' catalogues are kept, so a "
            f"re-run extracts only these:")
        for image in failed:
            msg(f"  {Path(image).name}")
        sys.exit("Source extraction failed for some images; fix them, or set EXTRACTION.drop_failed: true to drop "
                 "those epochs from the project")
    for image in epoch_images:
        if not results[image]:
            # EXTRACTION.drop_failed: the epoch is dropped from the bookkeeping so the epoch lists stay aligned
            remove_failed_epoch(image)

    title("AstKAT extraction complete")
    msg(f"  Successful extractions: {n_ok}/{len(epoch_images) + (1 if deep_image else 0)}")
    msg(f"  Observation properties: {obs_file}")
    msg(f"  Catalogues: {CATALOG_DIR}")


if __name__ == "__main__":
    extract_sources_from_images()
