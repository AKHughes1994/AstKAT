"""
AstKAT source finder: point-source positions for astrometry, an alternative to PyBDSF.

find_sources takes one image and returns every component it finds, fitted. In order:
    1. Noise.        A local rms from a sliding box of box_beams beams, computed on a grid of blocks and
                     interpolated: first about zero from the negative pixels, then from both signs with the
                     emission masked and a 3 sigma clip. The noise correlation R comes from the masked image
                     within the primary beam's half-power radius.
    2. Components.   Islands are connected regions above thresh_isl. A component is the brightest pixel of a
                     region of negative curvature, at or above snr_threshold. Two components of an island stay
                     separate if the dip between them is deep (saddle_separate) or two Gaussians beat one by BIC.
    3. Island gate.  An island larger than its peaks explain (island_max_beams) or with more than
                     max_components components is flagged as extended and not fitted.
    4. Fits.         One elliptical Gaussian per component, jointly within an island of several, by gaussfit.py,
                     starting at the component's brightest pixel with its value as the peak and the beam's shape:
                     the component's own island within a window 2 fit_half_width BMAJ a side (fit_region
                     'island', as PyBDSF), or every pixel of the window with other islands' at zero weight ('box').
                     With fix_to_beam (the default) a second fit over the same pixels, the shape held at the
                     beam, gives the position and peak; the free fit gives the shape and its size test.
                     WLS by default; GLS is an option, with the caveat gaussfit.py describes. Errors are sandwich
                     errors under R either way. The two-against-one comparison always uses the GLS likelihood,
                     since BIC needs the right one.

Nothing is cut on size: chi2_size (fitted shape against the beam) is reported only. Which sources are point-like
is decided later, from their medians over epochs (matching.py), as for PyBDSF.

For the pipeline, extract_image reads an image, finds its sources and writes them as a FITS source list with
PyBDSF's column names, so filtering.py reads either finder's catalogues. For scripts:

    from astkat.finder import read_image, image_noise, find_sources
    image, beam, pixel_scale, frequency_hz, wcs = read_image('epoch.fits')
    catalogue = find_sources(image, beam, pixel_scale, frequency_hz, snr_threshold=4.0)
    sigma, acf = image_noise(image, beam, pixel_scale, frequency_hz)   # the noise alone, for gaussfit.py
"""

import time
import warnings
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS, FITSFixedWarning
from astropy.wcs.utils import proj_plane_pixel_scales
from scipy.ndimage import (binary_dilation, distance_transform_edt, find_objects, gaussian_filter, label, maximum,
                           maximum_position, uniform_filter)
from scipy.stats import norm

try:
    from .gaussfit import NoiseModel, beam_covariance, fit_at, fit_group, noise_correlation, size_chi2, shape_of
    from .utils import msg
except ImportError:
    from gaussfit import NoiseModel, beam_covariance, fit_at, fit_group, noise_correlation, size_chi2, shape_of
    from utils import msg


PB_FWHM_1500 = 57.5              # MeerKAT primary beam FWHM at 1.5 GHz, arcmin (Mauch et al. 2020), as 1 / frequency
EIGHT_CONNECTED = np.ones((3, 3), dtype=bool)

# Options: the FINDER section of astkat.yaml overrides these
DEFAULTS = {
    'fit': 'wls',                # 'wls' or 'gls' (see gaussfit.py)
    'gls_floor': 1e-4,           # GLS: eigenvalue floor of R, as a fraction of its largest
    'thresh_isl': 3.0,           # island boundary, in rms
    'box_beams': 900.0,          # beams per rms box; the rms scatters by about 1 / (2 sqrt(box_beams))
    'fit_half_width': 1.0,       # fit window half-side, in BMAJ
    'fix_to_beam': True,         # positions and peaks from a fit with the shape held at the beam (as PyBDSF's
                                 # ... fix_to_beam); a free fit over the same pixels still gives the shape, chi2_size
                                 # ... and the total flux. 5% less scatter between epochs below SNR 30 on real images
                                 # ... (diagnose_real.py, box region, WLS)
    'beam_shape': 'header',      # 'header' or 'effective': the shape fix_to_beam holds and the size test's
                                 # ... reference (Chi2_size); matching's size clip follows it (both tests written)
    'fit_region': 'island',      # 'island': only the component's island, as PyBDSF; 'box': the whole window, other
                                 # ... islands' pixels at zero weight. Island scattered 20% less at SNR 5-10 and 10%
                                 # ... less at 10-30 in simulation (100 images, WLS); the same above
    'max_components': 3,         # an island with more components is flagged, not fitted
    'island_max_beams': 4.0,     # an island this many beam areas larger than point sources at its brightest
                                 # ... max_components peaks would be (ln(peak / thresh_isl) beam areas each) is flagged
    'saddle_separate': 3.0,      # a component this many rms above the saddle to a brighter one is separate; below,
                                 # ... two Gaussians against one (BIC) decide
    'size_floor': 0.01,          # chi2_size: fractional systematic on each beam axis width
    'save_rms': 'first',         # extraction: write rms maps to results/rms_maps/: 'all' images, 'first' (the first
                                 # ... epoch, a reference) or False
    'field_figures': True,       # extraction: per image, its SNR map and islands painted by outcome, the full field
                                 # ... and a zoom on the joint fit's region (plots/extraction/)
}

# The effective beam: the median free-fit shape of single components at or above EFFECTIVE_SNR, at least
# EFFECTIVE_MIN of them (else the header beam). Real images render point sources 1-2% wider than the header beam
# (diagnose_real.py), which a size test against the header beam would read as resolved at high SNR. FINDER
# beam_shape 'effective' holds positions' fits at this shape and tests sizes against it.
EFFECTIVE_SNR = 10.0
EFFECTIVE_MIN = 5

# Fixed internals of the rms
RMS_BLOCKS = 9                   # rms box computed as this many blocks a side (odd, so a box centres on a block)
MIN_COVERAGE = 0.1               # an rms box with less than this share of usable pixels takes its nearest neighbour's
CLIP = 3.0                       # rms clip, in rms
MASK_FRACTION = 0.5              # emission is masked out to this fraction of the rms
SEED_BOXES = 3                   # the first rms's median is taken over boxes this many rms boxes a side
HALO_SIGMA = 3.0                 # masks grow into connected beam-smoothed |SNR| this far above its noise ...
HALO_BEAMS = 10.0                # ... up to this many beam FWHM beyond the beam ellipse
BRIGHT_N = 20                    # rms diagnostic: the rms about this many brightest components ...
BRIGHT_RADIUS = 5.0              # ... within this many beam FWHM, over the field's median


# ============================================================================
# NOISE
# ============================================================================

def rms_blocks(image, use, box, clip_sigma=None):
    """
    Sliding-box rms about zero of the pixels in use, on a grid of blocks of box / RMS_BLOCKS pixels.

    Each block's sums are smoothed over RMS_BLOCKS x RMS_BLOCKS blocks (one box), boxes with too few usable
    pixels take the nearest covered box's value, and the block map is interpolated bilinearly to every pixel.
    With clip_sigma, pixels beyond CLIP clip_sigma are left out.

    Returns
    -------
    ndarray of float32, shape of image
    """
    ny, nx = image.shape
    block = max(1, int(round(box / RMS_BLOCKS)))
    starts = np.arange(0, nx, block)
    count = np.zeros((-(-ny // block), len(starts)))
    squares = np.zeros_like(count)
    # A strip of block rows at a time, so nothing image-sized is made
    for i, r in enumerate(range(0, ny, block)):
        strip, in_use = image[r:r + block], use[r:r + block]
        if clip_sigma is not None:
            in_use = in_use & (np.abs(strip) < CLIP * clip_sigma[r:r + block])
        values = np.where(in_use, strip, 0.0).astype(np.float64)
        count[i] = np.add.reduceat(in_use.sum(axis=0), starts)
        squares[i] = np.add.reduceat((values * values).sum(axis=0), starts)
    count, squares = (uniform_filter(a, size=RMS_BLOCKS, mode='constant') for a in (count, squares))
    with np.errstate(invalid='ignore', divide='ignore'):
        sigma = np.sqrt(squares / count)
    covered = count / block ** 2 >= MIN_COVERAGE
    if not covered.all():
        sigma = sigma[tuple(distance_transform_edt(~covered, return_distances=False, return_indices=True))]
    return upsample(sigma, block, image.shape)


def robust_negative_rms(image, finite, box):
    """
    A first rms from the negative pixels by their median, in boxes of box pixels (float32, every pixel).

    The median of |x| over a box's negative pixels is 0.6745 rms for Gaussian noise and moves little when a
    negative bowl covers part of the box, which an rms of the same pixels would not survive; it seeds the clipped
    rms of noise_map. Boxes with too few negative pixels take the nearest covered box's value.
    """
    ny, nx = image.shape
    n_rows, n_cols = -(-ny // box), -(-nx // box)
    sigma = np.full((n_rows, n_cols), np.nan)
    for i in range(n_rows):
        strip = np.full((box, n_cols * box), np.nan, dtype=np.float32)
        rows = image[i * box:(i + 1) * box]
        strip[:rows.shape[0], :nx] = np.where((rows < 0) & finite[i * box:(i + 1) * box], -rows, np.nan)
        blocks = strip.reshape(box, n_cols, box).transpose(1, 0, 2).reshape(n_cols, -1)
        enough = np.isfinite(blocks).mean(axis=1) >= MIN_COVERAGE / 2.0
        if enough.any():
            sigma[i, enough] = np.nanmedian(blocks[enough], axis=1) / norm.ppf(0.75)
    covered = np.isfinite(sigma)
    if not covered.any():
        return np.full(image.shape, np.nan, dtype=np.float32)
    if not covered.all():
        sigma = sigma[tuple(distance_transform_edt(~covered, return_distances=False, return_indices=True))]
    return upsample(sigma, box, image.shape)


def upsample(coarse, block, shape):
    """Bilinear interpolation of a map at block centres to every pixel (float32), a strip of rows at a time."""
    ny, nx = shape

    def centres(n):
        return (np.arange(n) + 0.5) * block - 0.5

    rows = np.array([np.interp(np.arange(nx), centres(coarse.shape[1]), r) for r in coarse])
    if coarse.shape[0] == 1:
        return np.broadcast_to(rows[0], shape).astype(np.float32)
    position = np.interp(np.arange(ny), centres(coarse.shape[0]), np.arange(coarse.shape[0]))
    low = np.minimum(position.astype(int), coarse.shape[0] - 2)
    weight = (position - low)[:, None]
    out = np.empty(shape, dtype=np.float32)
    for r in range(0, ny, 1024):
        sl = slice(r, r + 1024)
        out[sl] = rows[low[sl]] * (1.0 - weight[sl]) + rows[low[sl] + 1] * weight[sl]
    return out


def emission_mask(snr, beam_cov, snr_threshold, thresh_isl):
    """
    Pixels to leave out of the rms: emission and the negative bowls and halos about it.

    Islands of |snr| >= thresh_isl peaking at |snr| >= snr_threshold, of either sign (a negative bowl beside a
    bright source is as far from noise as the source), are each grown by a beam ellipse: a Gaussian of peak rho
    falls to thresh_isl at sqrt(2 ln(rho / thresh_isl)) beam sigmas and to MASK_FRACTION at
    sqrt(2 ln(rho / MASK_FRACTION)), and the island grows by the difference, exact for a point source. A source
    is often wider than that (a resolved core, a halo, sidelobe spokes), so the mask then grows further into
    connected pixels where the beam-smoothed |snr| stays HALO_SIGMA above its own noise, up to HALO_BEAMS beam
    FWHM beyond the ellipse.
    """
    mask = np.zeros(snr.shape, dtype=bool)
    precision = np.linalg.inv(beam_cov)
    sigma_major = np.sqrt(np.linalg.eigvalsh(beam_cov)[1])
    for signed in (snr, -snr):
        labels, n = label(signed >= thresh_isl, structure=EIGHT_CONNECTED)
        for i, (slc, peak) in enumerate(zip(find_objects(labels), maximum(signed, labels, np.arange(1, n + 1))), 1):
            if peak < snr_threshold:
                continue
            grow = np.sqrt(2.0 * np.log(peak / MASK_FRACTION)) - np.sqrt(2.0 * np.log(peak / thresh_isl))
            half = max(int(np.ceil(grow * sigma_major)), 1)
            dy, dx = np.mgrid[-half:half + 1, -half:half + 1]
            element = (precision[0, 0] * dx ** 2 + 2.0 * precision[0, 1] * dx * dy + precision[1, 1] * dy ** 2
                       <= grow ** 2)
            element[half, half] = True
            ys = slice(max(slc[0].start - half, 0), slc[0].stop + half)
            xs = slice(max(slc[1].start - half, 0), slc[1].stop + half)
            mask[ys, xs] |= binary_dilation(labels[ys, xs] == i, structure=element)
    if not mask.any():
        return mask

    # Halos: smoothing over the beam lifts coherent faint emission (or a bowl) above the smoothed noise
    smoothed = gaussian_filter(snr.astype(np.float32), np.sqrt(np.linalg.eigvalsh(beam_cov)), mode='constant')
    off = smoothed[~mask][::17]                                   # a sample is plenty for a robust spread
    noise = 1.4826 * np.median(np.abs(off - np.median(off)))
    np.abs(smoothed, out=smoothed)
    halo = label(smoothed >= HALO_SIGMA * noise, structure=EIGHT_CONNECTED)[0]
    del smoothed
    touching = np.unique(halo[mask])
    halo = np.isin(halo, touching[touching > 0])
    # Within HALO_BEAMS of the ellipse-grown mask, by distance on a grid of about a beam sigma
    step = max(1, int(sigma_major))
    ny, nx = mask.shape
    padded = np.zeros((-(-ny // step) * step, -(-nx // step) * step), dtype=bool)
    padded[:ny, :nx] = mask
    coarse = padded.reshape(padded.shape[0] // step, step, -1, step).any(axis=(1, 3))
    del padded
    reach = HALO_BEAMS * np.sqrt(8.0 * np.log(2.0)) * sigma_major / step
    near = (distance_transform_edt(~coarse) <= reach)[np.arange(ny)[:, None] // step, np.arange(nx)[None] // step]
    return mask | (halo & near)


def noise_map(image, finite, beam_cov, box, snr_threshold, thresh_isl):
    """
    Local rms (float32) and the mask the rms was taken off.

    A first rms about zero from the negative pixels (emission is positive), seeded by their median
    (robust_negative_rms, over SEED_BOXES boxes a side so a bowl is a small share) and clipped at CLIP so the
    deepest bowls do not inflate it, finds the emission and the
    bowls (emission_mask); the rms is then taken from both signs off the mask, clipped at CLIP. Each clipped rms is
    corrected for the clip's truncation.
    """
    truncation = np.float32(np.sqrt(1.0 - 2.0 * CLIP * norm.pdf(CLIP) / (2.0 * norm.cdf(CLIP) - 1.0)))
    negative = (image < 0) & finite
    sigma = robust_negative_rms(image, finite, SEED_BOXES * box)
    for _ in range(3):
        sigma = rms_blocks(image, negative, box, clip_sigma=sigma) / truncation
    detected = emission_mask(image / sigma, beam_cov, snr_threshold, thresh_isl)
    for _ in range(3):
        sigma = rms_blocks(image, ~detected & finite, box, clip_sigma=sigma) / truncation
    return sigma, detected


# ============================================================================
# COMPONENTS
# ============================================================================

def saddle(snr, inside, a, b, low, high, steps=20):
    """Highest level at which pixels a and b are connected within inside, by bisection between low and high."""
    for _ in range(steps):
        level = 0.5 * (low + high)
        regions = label(inside & (snr >= level), structure=EIGHT_CONNECTED)[0]
        if regions[a] > 0 and regions[a] == regions[b]:
            low = level
        else:
            high = level
    return low


def find_components(snr, labels, beam_cov, half, compare, snr_threshold, options):
    """
    Islands, their components, and which islands the gate flags.

    Parameters
    ----------
    snr : ndarray, shape (ny, nx)
    labels : ndarray of int, shape (ny, nx)
        Island labels, 0 outside islands.
    beam_cov : ndarray, shape (2, 2)
    half : int
        Fit window half-side; components closer to the image edge are dropped.
    compare : callable
        compare(xa, ya, xb, yb) is True if two Gaussians there fit clearly better than one.
    snr_threshold : float
    options : dict

    Returns
    -------
    px, py : ndarray of int
        Component pixels, brightest first.
    island : ndarray of int
        Island label of each.
    flagged : ndarray of bool
    """
    thresh_isl, max_components = options['thresh_isl'], options['max_components']
    boxes = find_objects(labels)

    # Curvature components: the brightest pixel of each region of negative-definite Hessian within an island.
    # A 2-pixel margin around each island's box gives the same differences as over the whole map.
    candidates = []
    for isl, box in enumerate(boxes, 1):
        rows = slice(max(box[0].start - 2, 0), min(box[0].stop + 2, snr.shape[0]))
        cols = slice(max(box[1].start - 2, 0), min(box[1].stop + 2, snr.shape[1]))
        cut = snr[rows, cols].astype(float)
        gy, gx = np.gradient(cut)
        gyy, gyx = np.gradient(gy)
        gxy, gxx = np.gradient(gx)
        gxy = 0.5 * (gxy + gyx)
        concave = (gxx < 0) & (gyy < 0) & (gxx * gyy > gxy ** 2) & (labels[rows, cols] == isl)
        regions, n = label(concave, structure=EIGHT_CONNECTED)
        ids = np.arange(1, n + 1)
        for value, (r, c) in zip(np.atleast_1d(maximum(cut, regions, ids)), maximum_position(cut, regions, ids)):
            candidates.append((value, r + rows.start, c + cols.start))
    if not candidates:
        empty = np.array([], dtype=int)
        return empty, empty, empty, np.array([], dtype=bool)

    peak, py, px = (np.array(v) for v in zip(*candidates))
    py, px = py.astype(int), px.astype(int)
    keep = ((peak >= snr_threshold) & (px >= half) & (px < snr.shape[1] - half)
            & (py >= half) & (py < snr.shape[0] - half))
    order = np.argsort(-peak[keep])
    px, py, peak = px[keep][order], py[keep][order], peak[keep][order]
    island = labels[py, px]

    # Area gate: the island against point sources at its brightest max_components peaks, each covering
    # ln(peak / thresh_isl) beam areas above thresh_isl
    omega = 2.0 * np.pi * np.sqrt(np.linalg.det(beam_cov))
    order = np.lexsort((-peak, island))                       # by island, brightest first within each
    rank = np.empty(len(order), dtype=int)
    rank[order] = np.arange(len(order)) - np.searchsorted(island[order], island[order])
    explained = np.bincount(island, weights=np.where(rank < max_components, np.log(peak / thresh_isl), 0.0),
                            minlength=labels.max() + 1)
    area = np.bincount(labels.ravel())
    too_large = (area[island] / omega - explained[island]) > options['island_max_beams']

    # Brightest first, each against the brighter components kept in its island: separate if the dip to every one
    # of them is at least saddle_separate, or else two Gaussians beat one
    kept = []
    for i in range(len(px)):
        separate = True
        if not too_large[i]:
            box = boxes[island[i] - 1]
            cut, inside = snr[box], labels[box] == island[i]
            for j in kept:
                if island[j] != island[i]:
                    continue
                a = (py[i] - box[0].start, px[i] - box[1].start)
                b = (py[j] - box[0].start, px[j] - box[1].start)
                depth = peak[i] - saddle(cut, inside, a, b, thresh_isl, peak[i])
                if depth < options['saddle_separate'] and not compare(px[j], py[j], px[i], py[i]):
                    separate = False
                    break
        if separate:
            kept.append(i)
    px, py, island, too_large = px[kept], py[kept], island[kept], too_large[kept]

    # Island gate: too large, or too many components
    n_components = np.bincount(island, minlength=labels.max() + 1)[island]
    return px, py, island, too_large | (n_components > max_components)


def primary_beam_radius(frequency_hz):
    """MeerKAT primary beam's half-power radius at a frequency, degrees (PB_FWHM_1500 scaled as 1 / frequency)."""
    return 0.5 * PB_FWHM_1500 * (1.5e9 / frequency_hz) / 60.0


def measure_noise(image, beam, pixel_scale, frequency_hz, snr_threshold=4.0, options=None, rms=None,
                  radius_deg=None):
    """
    The rms map of an image, and the noise correlation within a radius of its centre, emission masked.

    Parameters
    ----------
    image : ndarray, shape (ny, nx)
        Non-finite pixels are left out.
    beam : tuple
        (bmaj, bmin) in pixels and bpa in degrees East of North.
    pixel_scale, frequency_hz : float
        Arcsec per pixel, and the frequency that sets the default radius.
    snr_threshold : float
        Emission peaking at or above this is masked out of the noise.
    options : dict or None
        Overrides of DEFAULTS (thresh_isl and box_beams are used).
    rms : float or None
        A fixed rms instead of the measured map.
    radius_deg : float or None
        Radius of the region the correlation is measured in; None takes the primary beam's half-power radius.

    Returns
    -------
    dict
        sigma (float32 rms map), acf (from gaussfit.noise_correlation), masked (bool, the pixels left out of the
        rms: emission, bowls and halos), inside (bool, the pixels within the radius), used (bool, those of them
        unmasked and finite) and radius_deg.
    """
    options = {**DEFAULTS, **(options or {})}
    beam_cov = beam_covariance(*beam)
    finite = np.isfinite(image)
    image = np.where(finite, image, 0.0).astype(np.float32)
    if rms is None:
        box = int(round(np.sqrt(options['box_beams'] * 2.0 * np.pi * np.sqrt(np.linalg.det(beam_cov))))) | 1
        sigma, detected = noise_map(image, finite, beam_cov, box, snr_threshold, options['thresh_isl'])
    else:
        sigma = np.full(image.shape, rms, dtype=np.float32)
        detected = emission_mask(image / sigma, beam_cov, snr_threshold, options['thresh_isl'])
    radius_deg = primary_beam_radius(frequency_hz) if radius_deg is None else radius_deg
    radius = radius_deg * 3600.0 / pixel_scale
    ny, nx = image.shape
    y, x = np.ogrid[:ny, :nx]
    inside = np.hypot(x - nx / 2, y - ny / 2) <= radius
    used = inside & ~detected & finite
    return {'sigma': sigma, 'acf': noise_correlation(image / sigma, used, radius), 'masked': detected,
            'inside': inside, 'used': used, 'radius_deg': radius_deg}


def image_noise(image, beam, pixel_scale, frequency_hz, snr_threshold=4.0, options=None, rms=None):
    """
    The rms map and the noise correlation of an image, as find_sources measures them (measure_noise, within the
    primary beam's half-power radius).

    Returns
    -------
    sigma : ndarray of float32, shape (ny, nx)
    acf : ndarray
        From gaussfit.noise_correlation; NoiseModel(acf) is the weighting gaussfit.py takes.
    """
    noise = measure_noise(image, beam, pixel_scale, frequency_hz, snr_threshold, options, rms)
    return noise['sigma'], noise['acf']


# ============================================================================
# THE FINDER
# ============================================================================

def find_sources(image, beam, pixel_scale, frequency_hz, snr_threshold, options=None, rms=None, return_maps=False):
    """
    Every component of one image, fitted.

    Parameters
    ----------
    image : ndarray, shape (ny, nx)
        Non-finite pixels are treated as blank.
    beam : tuple
        Restoring beam (bmaj, bmin) in pixels and bpa in degrees East of North.
    pixel_scale : float
        Arcsec per pixel.
    frequency_hz : float
        Sets the primary beam's half-power radius, within which the noise correlation is measured.
    snr_threshold : float
        Least peak SNR of a component.
    options : dict or None
        Overrides of DEFAULTS.
    rms : float or None
        A fixed rms instead of the measured map (simulated images of known noise).
    return_maps : bool
        Also return the SNR map, the island labels, the rms map and the rms mask, for plot.finder_field_figure,
        rms_file and the rms diagnostics.

    Returns
    -------
    dict of ndarray, one entry per component, brightest first
        x, y, sx, sy                 position and its sandwich error, pixels (0-based); from the fit with the
                                     shape fixed to the beam (beam_shape) when fix_to_beam
        peak, rms, snr               fitted peak, local rms at the component's pixel, their ratio
        total                        integrated flux density of the free fit, peak x (fitted area / beam area)
        fwhm_major, fwhm_minor, pa   shape of the free fit, pixels and degrees East of North
        chi2_size_header             the free fit's shape against the header beam (3 degrees of freedom),
                                     not cut on here
        chi2_size_effective          the same against the effective beam (EFFECTIVE_SNR)
        chi2_size                    whichever of the two beam_shape picks
        chi2_fit                     weighted chi2 per weighted window pixel
        island, n_components         island label and its number of components
        status                       'single', 'blend' (fitted jointly in its island) or 'flagged' (not fitted;
                                     x, y at its brightest pixel, peak and snr there, the rest NaN)
    and effective_beam, the effective beam's (2, 2) pixel covariance. With return_maps, also a dict of snr
    (float32), labels (int, 0 outside islands), rms (float32, image units) and masked (bool, left out of the rms),
    the maps the components came from.
    """
    options = {**DEFAULTS, **(options or {})}
    beam_cov = beam_covariance(*beam)
    fitting = dict(beam=beam, half_width=options['fit_half_width'], size_floor=options['size_floor'],
                   region=options['fit_region'])

    # 1. Noise: the rms map, then R from the noise off the emission within the primary beam's half-power radius
    noise = measure_noise(image, beam, pixel_scale, frequency_hz, snr_threshold, options, rms)
    sigma, acf = noise['sigma'], noise['acf']
    image = np.where(np.isfinite(image), image, 0.0).astype(np.float32)
    snr = image / sigma
    weighting = NoiseModel(acf, options['fit'], options['gls_floor'])
    likelihood = NoiseModel(acf, 'gls', options['gls_floor'])   # for the BIC comparison
    labels = label(snr >= options['thresh_isl'], structure=EIGHT_CONNECTED)[0]

    def compare(xa, ya, xb, yb):
        # Two Gaussians against one over the same window, both components' windows; BIC for 6 more parameters
        own = labels[ya, xa]
        _, one, n_pixels = fit_group(image, sigma, likelihood, ([xa], [ya]), labels=labels, own=own,
                                     span=([xb], [yb]), **fitting)
        _, two, _ = fit_group(image, sigma, likelihood, ([xa, xb], [ya, yb]), labels=labels, own=own, **fitting)
        return one - two > 6.0 * np.log(n_pixels)

    # 2-3. Components and the island gate
    half = int(np.ceil(options['fit_half_width'] * beam[0]))
    px, py, island, flagged = find_components(snr, labels, beam_cov, half, compare, snr_threshold, options)
    n_components = np.bincount(island, minlength=labels.max() + 1)[island]
    status = np.where(flagged, 'flagged', np.where(n_components == 1, 'single', 'blend'))
    columns = ('x', 'y', 'sx', 'sy', 'peak', 'fwhm_major', 'fwhm_minor', 'pa', 'chi2_size', 'chi2_fit', 'c_obs',
               'cov_precision')

    def fit_all(fix_shape, shape=None):
        # 4. Fits: every single in one batch, then each island of several jointly; shape (bmaj, bmin, pa) starts
        # every Gaussian (the header beam when None)
        out = {key: np.full((len(px),) + {'c_obs': (2, 2), 'cov_precision': (3, 3)}.get(key, ()), np.nan)
               for key in columns}
        single = np.flatnonzero(status == 'single')
        if len(single):
            fitted = fit_at(image, sigma, weighting, (px[single], py[single]), shape=shape, fix_shape=fix_shape,
                            labels=labels, own=island[single], **fitting)
            for key in columns:
                out[key][single] = fitted[key]
        for isl in np.unique(island[status == 'blend']):
            members = np.flatnonzero(island == isl)
            fitted = fit_group(image, sigma, weighting, (px[members], py[members]), shape=shape,
                               fix_shape=fix_shape, labels=labels, own=isl, **fitting)[0]
            for key in columns:
                out[key][members] = fitted[key]
        return out

    # The shape, its size test and the total flux density always come from a free fit. With fix_to_beam, position,
    # its error and the peak come from a second fit over the same pixels with the shape held at the beam_shape beam.
    if options['beam_shape'] not in ('header', 'effective'):
        raise ValueError(f"FINDER.beam_shape must be 'header' or 'effective', not {options['beam_shape']!r}")
    out = fit_all(fix_shape=False)
    out['total'] = out['peak'] * out['fwhm_major'] * out['fwhm_minor'] / (beam[0] * beam[1])

    # The effective beam, the shape the image gives its bright single components, and the size test against it
    bright = (status == 'single') & (out['peak'] / sigma[py, px] >= EFFECTIVE_SNR) & np.isfinite(out['fwhm_major'])
    effective = np.median(out['c_obs'][bright], axis=0) if bright.sum() >= EFFECTIVE_MIN else beam_cov
    fitted = np.isfinite(out['fwhm_major'])
    out['chi2_size_header'] = out.pop('chi2_size')
    out['chi2_size_effective'] = np.full(len(px), np.nan)
    out['chi2_size_effective'][fitted] = size_chi2(out['c_obs'][fitted], out['cov_precision'][fitted], effective,
                                                   options['size_floor'])
    out['chi2_size'] = out[f"chi2_size_{options['beam_shape']}"].copy()
    del out['c_obs'], out['cov_precision']
    if options['fix_to_beam']:
        held = None if options['beam_shape'] == 'header' else tuple(float(v[0]) for v in shape_of(effective[None]))
        fixed = fit_all(fix_shape=True, shape=held)
        for key in ('x', 'y', 'sx', 'sy', 'peak', 'chi2_fit'):
            out[key] = fixed[key]

    # Flagged components: their brightest pixel only
    out['x'][flagged], out['y'][flagged] = px[flagged], py[flagged]
    out['peak'][flagged] = image[py[flagged], px[flagged]]
    out['rms'] = sigma[py, px].astype(float)
    out['snr'] = out['peak'] / out['rms']
    catalogue = {**out, 'island': island, 'n_components': n_components, 'status': status, 'effective_beam': effective}
    maps = {'snr': snr, 'labels': labels, 'rms': np.broadcast_to(np.float32(sigma), snr.shape),
            'masked': noise['masked']}
    return (catalogue, maps) if return_maps else catalogue


# ============================================================================
# IMAGES AND CATALOGUES
# ============================================================================

def read_image(path):
    """
    An image and what the finder needs from its header.

    Returns
    -------
    image : ndarray of float32, 2-D
    beam : tuple
        (bmaj, bmin) in pixels and bpa in degrees East of North.
    pixel_scale : float
        Arcsec per pixel, along declination.
    frequency_hz : float
        CRVAL of the frequency axis, else RESTFRQ.
    wcs : astropy WCS
        Celestial.
    """
    with fits.open(path) as hdul:
        header, image = hdul[0].header, np.squeeze(hdul[0].data).astype(np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', FITSFixedWarning)            # astropy noting header fixes it made
        wcs = WCS(header).celestial
    pixel_scale = proj_plane_pixel_scales(wcs)[1] * 3600.0
    beam = (header['BMAJ'] * 3600.0 / pixel_scale, header['BMIN'] * 3600.0 / pixel_scale, float(header['BPA']))
    axes = [i for i in range(1, header['NAXIS'] + 1) if 'FREQ' in str(header.get(f'CTYPE{i}', ''))]
    frequency_hz = float(header[f'CRVAL{axes[0]}'] if axes else header['RESTFRQ'])
    return image, beam, pixel_scale, frequency_hz, wcs


def write_catalogue(catalogue, path, wcs, pixel_scale, frequency_hz, beam_shape='header'):
    """
    The fitted components of a find_sources catalogue as a FITS source list with PyBDSF's column names.

    Flagged components (extended islands, not fitted) are left out. Sizes are fitted, not deconvolved, and
    Total_flux is the free fit's integral (find_sources' total). S_Code is S for a component alone in
    its island and C for one of several fitted jointly. Positional errors assume the pixel axes run along right
    ascension and declination. The finder's own quantities follow PyBDSF's columns, among them the size tests
    Chi2_size_header and Chi2_size_effective (Chi2_size is beam_shape's, written as BEAMSHP); the header holds the
    effective beam as EFF_BMAJ, EFF_BMIN (deg) and EFF_BPA.

    Parameters
    ----------
    catalogue : dict of ndarray
        From find_sources.
    path : str or Path
    wcs : astropy WCS
    pixel_scale, frequency_hz : float
        Arcsec per pixel, and the frequency written as FREQ0 (filtering.py reads it).
    beam_shape : str
        The FINDER option the catalogue was made with, written as BEAMSHP.

    Returns
    -------
    int
        Rows written.
    """
    keep = catalogue['status'] != 'flagged'
    c = {k: v[keep] for k, v in catalogue.items() if k != 'effective_beam'}
    ra, dec = wcs.pixel_to_world_values(c['x'], c['y'])
    degrees = pixel_scale / 3600.0
    table = Table({
        'Source_id': np.arange(len(c['x'])), 'Isl_id': c['island'],
        'RA': ra, 'E_RA': c['sx'] * degrees, 'DEC': dec, 'E_DEC': c['sy'] * degrees,
        'Total_flux': c['total'],
        'Peak_flux': c['peak'], 'isl_rms': c['rms'],
        'Maj': c['fwhm_major'] * degrees, 'Min': c['fwhm_minor'] * degrees, 'PA': c['pa'],
        'S_Code': np.where(c['status'] == 'single', 'S', 'C'),
        'Xposn': c['x'], 'Yposn': c['y'], 'E_Xposn': c['sx'], 'E_Yposn': c['sy'],
        'SNR': c['snr'], 'Chi2_size': c['chi2_size'], 'Chi2_size_header': c['chi2_size_header'],
        'Chi2_size_effective': c['chi2_size_effective'], 'Chi2_fit': c['chi2_fit'],
    })
    eff_major, eff_minor, eff_pa = shape_of(catalogue['effective_beam'][None])
    table.meta.update({'FREQ0': frequency_hz, 'FINDER': 'AstKAT', 'BEAMSHP': beam_shape,
                       'EFF_BMAJ': float(eff_major[0]) * degrees,
                       'EFF_BMIN': float(eff_minor[0]) * degrees, 'EFF_BPA': float(eff_pa[0])})
    table.write(path, overwrite=True)
    return len(table)


def log_rms(catalogue, maps, beam, log):
    """
    Log the rms map the fits used: its range, the share of pixels masked out of it, and the rms about the brightest
    components (median within BRIGHT_RADIUS beam FWHM of the BRIGHT_N brightest) over the field's median. A ratio
    well above 1 means bowls or halos about bright sources are still inflating the rms there.
    """
    rms, valid = maps['rms'], np.isfinite(maps['rms']) & (maps['rms'] > 0)
    if not valid.any():
        return
    field = np.median(rms[valid])
    log(f"rms map: median {1e6 * field:.1f}, min {1e6 * rms[valid].min():.1f}, max {1e6 * rms[valid].max():.1f} "
        f"uJy/beam; {100 * maps['masked'][valid].mean():.1f}% of pixels masked out of it")
    fitted = np.flatnonzero((catalogue['status'] != 'flagged') & np.isfinite(catalogue['snr']))
    if fitted.size:
        top = fitted[np.argsort(catalogue['snr'][fitted])[::-1][:BRIGHT_N]]
        r = int(np.ceil(BRIGHT_RADIUS * beam[0]))
        ny, nx = rms.shape
        near = []
        for x, y in zip(np.rint(catalogue['x'][top]).astype(int), np.rint(catalogue['y'][top]).astype(int)):
            dy, dx = np.ogrid[max(y - r, 0) - y:min(y + r + 1, ny) - y, max(x - r, 0) - x:min(x + r + 1, nx) - x]
            cut = rms[max(y - r, 0):y + r + 1, max(x - r, 0):x + r + 1][dx ** 2 + dy ** 2 <= r ** 2]
            near.append(np.median(cut))
        log(f"rms about the {top.size} brightest (within {BRIGHT_RADIUS:g} beams) over the field median: "
            f"median {np.median(near) / field:.2f}, max {np.max(near) / field:.2f}")


def extract_image(image_path, output_file, snr_threshold, options=None, rms=None, log=msg, zoom_radius_deg=None,
                  rms_file=None):
    """
    find_sources on one image file, its catalogue written by write_catalogue; the pipeline's entry point.

    Parameters
    ----------
    image_path, output_file : str or Path
    snr_threshold : float
    options : dict or None
        The FINDER section of astkat.yaml.
    rms : float or None
        A fixed rms instead of the measured map.
    log : callable
        Takes each log line.
    zoom_radius_deg : float or None
        With FINDER field_figures, the radius about the phase centre (the reference pixel) the zoomed figure shows
        and the circle drawn; None draws the full field only.
    rms_file : str, Path or None
        Write the rms map the fits used here (extraction.py picks the images by FINDER save_rms).
    """
    start = time.perf_counter()
    settings = {**DEFAULTS, **(options or {})}
    figures = settings['field_figures']
    image, beam, pixel_scale, frequency_hz, wcs = read_image(image_path)
    catalogue, maps = find_sources(image, beam, pixel_scale, frequency_hz, snr_threshold, options, rms,
                                   return_maps=True)
    del image
    log_rms(catalogue, maps, beam, log)
    n = write_catalogue(catalogue, output_file, wcs, pixel_scale, frequency_hz, settings['beam_shape'])
    if rms_file is not None:
        # The rms map on the image's celestial grid, with its beam and units
        header = wcs.to_header()
        with fits.open(image_path) as hdul:
            for key in ('BMAJ', 'BMIN', 'BPA', 'BUNIT', 'DATE-OBS'):
                if key in hdul[0].header:
                    header[key] = hdul[0].header[key]
        Path(rms_file).parent.mkdir(parents=True, exist_ok=True)
        fits.writeto(rms_file, np.ascontiguousarray(maps['rms'], dtype=np.float32), header, overwrite=True)
        log(f"rms map saved: {rms_file}")
    if figures:
        try:
            from .plot import finder_field_figure
        except ImportError:
            from plot import finder_field_figure
        circle = None
        if zoom_radius_deg is not None:
            cx, cy = wcs.wcs.crpix - 1.0
            circle = (cx, cy, zoom_radius_deg * 3600.0 / pixel_scale, f"Joint fit region, {zoom_radius_deg:g} deg")
        # The brightest fitted component, marked and labelled on the figures
        fitted = np.flatnonzero((catalogue['status'] != 'flagged') & np.isfinite(catalogue['snr']))
        top = fitted[np.argmax(catalogue['snr'][fitted])] if fitted.size else None
        brightest = None if top is None else (catalogue['x'][top], catalogue['y'][top], catalogue['snr'][top])
        paths = finder_field_figure(f"extraction/{Path(image_path).stem}", maps['snr'], maps['labels'],
                                    catalogue['island'], catalogue['status'], snr_threshold, circle, brightest)
        log("Field figures:")
        for path in paths:
            log(f"  {path}")
    status = catalogue['status']
    log(f"{n} components written ({int(np.sum(status == 'single'))} alone in their island, "
        f"{int(np.sum(status == 'blend'))} fitted jointly), {int(np.sum(status == 'flagged'))} in extended islands "
        f"left out, {time.perf_counter() - start:.0f} s")
