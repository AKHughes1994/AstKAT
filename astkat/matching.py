"""
AstKAT source matching.

Cross-matches the epoch catalogues against a reference catalogue (the deep
image if there is one, otherwise THRESHOLDS.ref_index), measures the rate of
chance matches, keeps sources that are detected often enough, point-like over
their epochs and not variable, drops epochs with too few sources, and saves
the matched catalogue. The sources that pass every test but variability are
written out as variable sources with their light curves.

Usage
    python matching.py

Writes
    results/matched_catalog_{project}.npz
        data, shape (n_sources, n_epochs, n_columns), NaN where a source was
        not detected; columns as in utils.CATALOG_COLUMNS; peak_noise, the
        measured scatter k of a fitted peak over the rms; per source,
        reference_ra_deg and reference_dec_deg, the reference position of
        the final match (refined for a deep reference), and original_ra_deg
        and original_dec_deg, its position in the reference catalogue.
    results/false_matches_{project}.json
        chance matches by each detection's SNR and per epoch (false_match_rate)
    results/variable_sources_{project}.csv
        one row per variable source: position, detections, median peak and
        SNR, variability significance (sigma)
    results/variable_lightcurves_{project}.csv
        one row per variable source and epoch: date, frequency, peak, rms,
        S_Code (NaN where not detected) and whether the variability test
        set the detection aside as a failed fit
    results/set_aside_lightcurves_{project}.csv
        the same for the other sources with detections set aside
    plots/variables/variable_{source}.png, set_aside_{source}.png
        their light curves, set-aside detections marked
"""

import csv
import json
from pathlib import Path

import numpy as np
import bottleneck as bn
import yaml
from astropy.coordinates import SkyCoord, match_coordinates_sky
import astropy.units as u
from scipy.spatial import cKDTree
from scipy.stats import chi2, norm

try:
    from .utils import (msg, title, parse_phase_center, column_index, CATALOG_COLUMNS, S_CODES, AMBIGUOUS,
                        epoch_frequencies, frequency_bands, tangent_plane_arcsec, beam_frame,
                        remove_truth_csv_rows_by_position, remove_observation_properties_entries)
    from .plot import variable_lightcurve_figure
except ImportError:
    from utils import (msg, title, parse_phase_center, column_index, CATALOG_COLUMNS, S_CODES, AMBIGUOUS,
                       epoch_frequencies, frequency_bands, tangent_plane_arcsec, beam_frame,
                       remove_truth_csv_rows_by_position, remove_observation_properties_entries)
    from plot import variable_lightcurve_figure


CONFIG_FILE = Path('astkat_files') / 'astkat.yaml'
FILTERED_DIR = Path('astkat_files')
RESULTS_DIR = Path('results')

RA, DEC = column_index('ra_deg'), column_index('dec_deg')
FLUX, RMS, SNR = column_index('peak_flux_Jy'), column_index('rms_Jy'), column_index('snr')
NEIGHBOUR_BEAMS = 2.0      # a matched source closer than this many BMAJ counts as a neighbour
SELECTION_SNR_EDGES = (0.0, 5.0, 10.0, 30.0, 100.0, np.inf)   # SNR bins of the chance-match and selection tables
VARIABILITY_CLIP = 5.0          # a flux this many robust deviations from its band's median is a failed fit, not variability
PEAK_NOISE_SNR = (10.0, 30.0)   # sources whose peak scatter measures k: untruncated, flux scale negligible
PEAK_NOISE_MIN_DETECTIONS = 10  # ... each detected at least this often
REFINE_TIGHTNESS = 2.0          # a refined reference's matches may scatter at most this times the expected error
REFINE_FLOOR = 0.05             # ... which has this floor per axis, in beam sigma (epoch shifts, systematic floor)
REFINE_MERGE_BMIN = 0.25        # refined references closer than this many BMIN are one source seen twice
FWHM_TO_SIGMA = 1.0 / (2.0 * np.sqrt(2.0 * np.log(2.0)))
SIZE_CHI2_FLOOR = 1e-3          # the size metric's log is taken of at least this
FALSE_SHIFT_BMAJ = 5.0          # chance matches: the reference list shifted this many BMAJ ...
FALSE_DIRECTIONS = 8            # ... in this many directions, evenly spaced


def load_json(path):
    """Contents of a JSON file."""
    with open(path, 'r') as f:
        return json.load(f)


# ============================================================================
# REFERENCE AND CROSS-MATCHING
# ============================================================================

def project_phase_centre(config):
    """Phase centre from astkat.yaml; raises if extraction.py has not set it yet."""
    centre = parse_phase_center(config['BOOKKEEPING']['phase_ctr'])
    if centre.separation(SkyCoord(0 * u.deg, 0 * u.deg)).arcsec < 1e-6:
        raise ValueError("BOOKKEEPING.phase_ctr is still the placeholder; run extraction.py first")
    msg(f"Phase centre: {config['BOOKKEEPING']['phase_ctr']}")
    return centre


def reference_catalogue(config):
    """
    The reference catalogue and the epoch catalogues, in time order.

    The deep catalogue is the reference when it exists. Otherwise the epoch
    catalogue at THRESHOLDS.ref_index is, and it also stays in the epoch list.

    Returns
    -------
    reference : dict
        Filtered catalogue contents.
    epoch_files : list of Path
    ref_epoch : int or None
        Epoch index of the reference, or None for the deep catalogue.
    """
    project_name = config['BOOKKEEPING']['project_name']
    deep_file = FILTERED_DIR / f'filtered_catalog_deep_{project_name}.json'
    epoch_files = sorted(f for f in FILTERED_DIR.glob('filtered_catalog_*.json') if f != deep_file)
    if not epoch_files:
        raise FileNotFoundError(f"No filtered epoch catalogues in {FILTERED_DIR}; run filtering.py first")
    msg(f"Found {len(epoch_files)} epoch catalogues")

    if deep_file.exists():
        msg(f"Reference: deep catalogue {deep_file.name}")
        return load_json(deep_file), epoch_files, None

    ref_epoch = int(config['THRESHOLDS']['ref_index'])
    if ref_epoch >= len(epoch_files):
        raise IndexError(f"THRESHOLDS.ref_index {ref_epoch} exceeds the {len(epoch_files)} epoch catalogues")
    msg(f"Reference: epoch {ref_epoch}, {epoch_files[ref_epoch].name} (no deep catalogue)")
    return load_json(epoch_files[ref_epoch]), epoch_files, ref_epoch


def epoch_table(cat, phase_centre):
    """Rows of one filtered catalogue in CATALOG_COLUMNS order, shape (n, n_columns)."""
    coords = SkyCoord(np.array(cat['ra_deg']) * u.deg, np.array(cat['dec_deg']) * u.deg, frame='icrs')
    peak, rms = np.array(cat['peak_Jy']), np.array(cat['rms_Jy'])
    values = {
        'ra_deg': cat['ra_deg'], 'dec_deg': cat['dec_deg'],
        'peak_flux_Jy': peak, 'rms_Jy': rms, 'snr': peak / rms,
        'phase_offset_deg': coords.separation(phase_centre).deg,
        'bmaj_deg': cat['beam_bmaj_deg'], 'bmin_deg': cat['beam_bmin_deg'], 'bpa_deg': cat['beam_bpa_deg'],
        'freq_Hz': cat['freq_Hz'],
        'flux_ratio': cat['flux_ratio'], 'maj_ratio': cat['maj_ratio'], 'min_ratio': cat['min_ratio'],
        's_code': cat['s_code'], 'size_chi2': cat.get('size_chi2', [np.nan] * len(peak)),
    }
    return np.column_stack([values[name] for name in CATALOG_COLUMNS])


def beam_text(cat):
    """An epoch's header beam and, from the AstKAT finder, its effective beam over it, axis by axis."""
    bmaj, bmin, bpa = cat['beam_bmaj_deg'][0], cat['beam_bmin_deg'][0], cat['beam_bpa_deg'][0]
    text = f"header beam {bmaj * 3600:.2f}\" x {bmin * 3600:.2f}\" at {bpa:.0f} deg"
    effective = cat.get('effective_beam_deg')
    if effective:
        text += (f"; effective {effective[0] * 3600:.2f}\" x {effective[1] * 3600:.2f}\" at {effective[2]:.0f} deg,"
                 f" {effective[0] / bmaj:.3f} x {effective[1] / bmin:.3f} the header's")
    return text


def beam_summary(epoch_files):
    """Log the effective over the header beam, per axis, over the epochs that have both."""
    ratios = []
    for epoch_file in epoch_files:
        cat = load_json(epoch_file)
        if cat['ra_deg'] and cat.get('effective_beam_deg'):
            effective = cat['effective_beam_deg']
            ratios.append((effective[0] / cat['beam_bmaj_deg'][0], effective[1] / cat['beam_bmin_deg'][0]))
    if ratios:
        ratios = np.array(ratios)
        msg(f"Effective over header beam, {len(ratios)} epochs: " + ", ".join(
            f"{axis} median {np.median(r):.3f} ({r.min():.3f} to {r.max():.3f})"
            for axis, r in zip(('major', 'minor'), ratios.T)))


def match_epochs(reference, epoch_files, ref_epoch, phase_centre, match_threshold, quiet=False):
    """
    Place each epoch's sources against the reference sources.

    Separations are measured in the epoch's beam, along each axis in units
    of that axis's FWHM (utils.beam_frame), so the matching region follows
    the beam's shape. A source matches the reference source nearest in that
    measure within match_threshold, an ellipse with semi-axes match_threshold
    times BMAJ and BMIN (0.75: 1.5 times the beam). Reference sources matched
    by more than one source in an epoch keep none of them and are marked
    ambiguous (S_Code A) in that epoch. So is a reference source left without
    a match while a source assigned to another lies inside its ellipse: the
    two were blended, so it was not seen on its own rather than missed.

    Returns
    -------
    ndarray, shape (n_reference, n_epochs, n_columns), NaN where unmatched
    """
    ref_xy = tangent_plane_arcsec(np.array(reference['ra_deg']), np.array(reference['dec_deg']), phase_centre)
    catalog = np.full((len(ref_xy), len(epoch_files), len(CATALOG_COLUMNS)), np.nan)

    for e, epoch_file in enumerate(epoch_files):
        cat = reference if e == ref_epoch else load_json(epoch_file)
        if not cat['ra_deg']:
            if not quiet:
                msg(f"{epoch_file.name}: no sources")
            continue
        table = epoch_table(cat, phase_centre)

        if e == ref_epoch:
            catalog[:, e, :] = table
            if not quiet:
                msg(f"{epoch_file.name}: reference epoch, {len(table)} sources")
                msg(f"  {beam_text(cat)}")
            continue

        beam = (cat['beam_bmaj_deg'][0], cat['beam_bmin_deg'][0], cat['beam_bpa_deg'][0])
        xy = tangent_plane_arcsec(table[:, RA], table[:, DEC], phase_centre)
        ref_beam, epoch_beam = beam_frame(ref_xy, *beam), beam_frame(xy, *beam)
        distance, nearest = cKDTree(ref_beam).query(epoch_beam)
        close = np.nonzero(distance < match_threshold)[0]
        targets, counts = np.unique(nearest[close], return_counts=True)
        unique_targets = set(targets[counts == 1])
        keep = np.array([i for i in close if nearest[i] in unique_targets], dtype=int)
        if keep.size:
            catalog[nearest[keep], e, :] = table[keep]
        catalog[targets[counts > 1], e, column_index('s_code')] = AMBIGUOUS
        # Unmatched, yet a source assigned to a neighbour lies inside the ellipse: blended, not missed.
        unmatched = np.setdiff1d(np.arange(len(ref_xy)), targets)
        inside = cKDTree(epoch_beam).query_ball_point(ref_beam[unmatched], match_threshold)
        blended = unmatched[np.array([len(i) > 0 for i in inside], dtype=bool)]
        catalog[blended, e, column_index('s_code')] = AMBIGUOUS

        if not quiet:
            n_ambiguous = int(np.sum(counts > 1))
            msg(f"{epoch_file.name}: {keep.size} matched within {match_threshold * beam[0] * 3600:.2f}\" x "
                f"{match_threshold * beam[1] * 3600:.2f}\" at {beam[2]:.0f} deg"
                + (f", {n_ambiguous} ambiguous" if n_ambiguous else "")
                + (f", {blended.size} blended" if blended.size else "")
                + (" (marked A)" if n_ambiguous or blended.size else ""))
            msg(f"  {beam_text(cat)}")
    return catalog


def false_match_rate(ref_ra, ref_dec, catalog, epoch_files, ref_epoch, phase_centre, match_threshold):
    """
    Chance matches: each epoch matched again against the reference list shifted off its sources.

    The reference positions are shifted by FALSE_SHIFT_BMAJ times the epoch's BMAJ in FALSE_DIRECTIONS directions,
    far enough that no source matches itself while the local source density is kept. Every epoch source within
    match_threshold of a shifted reference (as match_epochs measures it) is a chance match; their mean over the
    directions, binned by the detection's own SNR (SELECTION_SNR_EDGES), is the number of the real matches expected to be
    false. Shifted references near the field's edge see fewer sources, so the rate is slightly low there. The
    reference epoch, matched to itself, is left out.

    Parameters
    ----------
    ref_ra, ref_dec : ndarray
        Reference positions (deg), one per catalog row.
    catalog : ndarray, shape (n_reference, n_epochs, n_columns)
        The real match (match_epochs).

    Returns
    -------
    dict
        snr_edges, matched and expected_false per SNR bin (summed over epochs), and per epoch its file name,
        matches and expected false matches.
    """
    ref_xy = tangent_plane_arcsec(ref_ra, ref_dec, phase_centre)
    angles = 2.0 * np.pi * np.arange(FALSE_DIRECTIONS) / FALSE_DIRECTIONS
    n_bins = len(SELECTION_SNR_EDGES) - 1
    matched, expected = np.zeros(n_bins), np.zeros(n_bins)
    epochs = []
    for e, epoch_file in enumerate(epoch_files):
        cat = load_json(epoch_file)
        if e == ref_epoch or not cat['ra_deg']:
            continue
        beam = (cat['beam_bmaj_deg'][0], cat['beam_bmin_deg'][0], cat['beam_bpa_deg'][0])
        xy = tangent_plane_arcsec(np.array(cat['ra_deg']), np.array(cat['dec_deg']), phase_centre)
        epoch_beam = beam_frame(xy, *beam)
        snr = np.array(cat['peak_Jy']) / np.array(cat['rms_Jy'])
        chance = np.zeros(n_bins)
        for angle in angles:
            shift = FALSE_SHIFT_BMAJ * beam[0] * 3600.0 * np.array([np.sin(angle), np.cos(angle)])
            distance, _ = cKDTree(beam_frame(ref_xy + shift, *beam)).query(epoch_beam)
            chance += snr_counts(snr[distance < match_threshold])[:-1]
        chance /= FALSE_DIRECTIONS
        real = np.array(snr_counts(catalog[:, e, SNR][np.isfinite(catalog[:, e, SNR])])[:-1], float)
        matched += real
        expected += chance
        epochs.append({'file': epoch_file.name, 'matched': int(real.sum()), 'expected_false': float(chance.sum())})
    return {'snr_edges': [float(edge) for edge in SELECTION_SNR_EDGES], 'matched': matched.tolist(),
            'expected_false': expected.tolist(), 'epochs': epochs}


def log_false_matches(rates):
    """Log false_match_rate's result: by each detection's SNR, then the epochs' spread."""
    msg(f"Chance matches: every epoch matched again against the reference list shifted {FALSE_SHIFT_BMAJ:g} BMAJ "
        f"({FALSE_DIRECTIONS} directions)")
    msg("  Counts are detections (one per source per epoch), binned by each detection's own SNR in its epoch;")
    msg("  for bright detections the fraction is an upper bound, as their true counterpart would win the match")
    labels = snr_labels()
    matched, expected = np.array(rates['matched']), np.array(rates['expected_false'])
    with np.errstate(all='ignore'):
        rows = [('Detections matched', [f"{m:.0f}" for m in np.append(matched, matched.sum())]),
                ('Chance (expected)', [f"{x:.1f}" for x in np.append(expected, expected.sum())]),
                ('Chance fraction', [f"{100 * f:.2f}%" if np.isfinite(f) else '.'
                                    for f in np.append(expected / matched, expected.sum() / matched.sum())])]
    msg(f"  {'':<20}" + "".join(f"{label:>10}" for label in labels))
    for label, values in rows:
        msg(f"  {label:<20}" + "".join(f"{v:>10}" for v in values))
    fraction = np.array([e['expected_false'] / max(e['matched'], 1) for e in rates['epochs']])
    if fraction.size:
        worst = rates['epochs'][int(np.argmax(fraction))]['file']
        msg(f"  Per epoch: median {100 * np.median(fraction):.2f}%, largest {100 * fraction.max():.2f}% ({worst})")


def refine_positions(reference, catalog, phase_centre, match_threshold, min_matches):
    """
    Reference positions moved onto their sources where the first match shows them clearly offset.

    The deep image can place a reference off its source (a blended island,
    the non-Gaussian stacked beam), so the epochs' own detections are the
    better position. A reference is moved to the median of its matched
    epoch positions only if all of these hold:
        at least min_matches unambiguous S_Code S matches, which alone set the median
        their scatter about it, in each epoch's beam, is at most REFINE_TIGHTNESS times
            the expected sqrt((1 / SNR)^2 + REFINE_FLOOR^2) beam sigma per axis, so they
            are one source, not two
        the move is within match_threshold in the beam of every one of those epochs, so
            it stays inside the region the matches came from
    Two moved references landing within REFINE_MERGE_BMIN of each other whose
    matches never share an epoch are one source seen twice; the one with fewer
    matches is dropped.

    Returns
    -------
    ra, dec : ndarray, the refined positions (unchanged where not moved), degrees
    moved : ndarray of bool
    keep : ndarray of bool, False for the dropped duplicates
    shift : ndarray, the move in arcsec (0 where not moved)
    tally : dict, how many references had enough S matches, and how many of those were too loose or
        would have moved outside the matching ellipse
    """
    ra, dec = np.array(reference['ra_deg'], dtype=float), np.array(reference['dec_deg'], dtype=float)
    ref_xy = tangent_plane_arcsec(ra, dec, phase_centre)
    code = catalog[:, :, column_index('s_code')]
    single = np.isfinite(catalog[:, :, RA]) & (code == S_CODES.index('S'))
    moved, shift = np.zeros(len(ra), bool), np.zeros(len(ra))
    offset = np.zeros((len(ra), 2))
    candidates = np.nonzero(single.sum(axis=1) >= min_matches)[0]
    tally = {'candidates': candidates.size, 'loose': 0, 'outside': 0}
    for j in candidates:
        rows = catalog[j, single[j]]
        d = tangent_plane_arcsec(rows[:, RA], rows[:, DEC], phase_centre) - ref_xy[j]
        median = np.median(d, axis=0)
        beam = (rows[:, column_index('bmaj_deg')], rows[:, column_index('bmin_deg')], rows[:, column_index('bpa_deg')])
        # Scatter about the median in units of each epoch's beam sigma, against the expected per-axis error.
        residual = beam_frame(d - median, *beam) / FWHM_TO_SIGMA
        expected = np.sqrt(1.0 / rows[:, SNR] ** 2 + REFINE_FLOOR ** 2)[:, None]
        tight = np.sqrt(np.mean((residual / expected) ** 2)) <= REFINE_TIGHTNESS
        inside = np.all(np.hypot(*beam_frame(np.tile(median, (len(rows), 1)), *beam).T) < match_threshold)
        tally['loose'] += int(not tight)
        tally['outside'] += int(tight and not inside)
        if tight and inside:
            moved[j], offset[j], shift[j] = True, median, np.hypot(*median)

    # Duplicates: moved onto the same spot, with matches in different epochs.
    keep = np.ones(len(ra), bool)
    new_xy = ref_xy + offset
    radius = REFINE_MERGE_BMIN * bn.nanmedian(catalog[:, :, column_index('bmin_deg')]) * 3600.0
    shifted = np.nonzero(moved)[0]
    for a, b in cKDTree(new_xy[shifted]).query_pairs(radius):
        i, k = shifted[a], shifted[b]
        if keep[i] and keep[k] and not np.any(single[i] & single[k]):
            keep[k if single[k].sum() < single[i].sum() else i] = False

    # Small offsets, so a local shift in RA and Dec is exact enough.
    ra = ra + offset[:, 0] / 3600.0 / np.cos(np.radians(dec))
    dec = dec + offset[:, 1] / 3600.0
    return ra, dec, moved, keep, shift, tally


def subset_reference(reference, keep, ra, dec):
    """A copy of the reference catalogue with only the kept sources, at positions ra and dec."""
    out = {name: [v for v, k in zip(values, keep) if k] if isinstance(values, list) and len(values) == len(keep)
           else values for name, values in reference.items()}
    out['ra_deg'], out['dec_deg'] = list(ra[keep]), list(dec[keep])
    return out


def two_pass_match(reference, epoch_files, phase_centre, match_threshold, min_matches):
    """
    Match against the deep reference, refine its positions on the matches, and match again.

    The refined positions (refine_positions) are kept per source only if the
    second match gives it at least as many matches and no more ambiguous (A)
    epochs as the first; otherwise it goes back to its deep position. The final
    match uses the accepted positions, so a refinement can only add matches.

    Returns
    -------
    catalog : ndarray, shape (n_kept, n_epochs, n_columns), as match_epochs
    reference : ndarray, shape (n_kept, 2)
        RA and Dec (deg) of each row's reference in the final match.
    original : ndarray, shape (n_kept, 2)
        RA and Dec (deg) of each row's reference in the deep catalogue.
    """
    first = match_epochs(reference, epoch_files, None, phase_centre, match_threshold, quiet=True)
    ra, dec, moved, keep, shift, tally = refine_positions(reference, first, phase_centre, match_threshold,
                                                          min_matches)
    second = match_epochs(subset_reference(reference, keep, ra, dec), epoch_files, None, phase_centre,
                          match_threshold, quiet=True)

    def counts(catalog):
        return (np.sum(np.isfinite(catalog[:, :, RA]), axis=1),
                np.sum(catalog[:, :, column_index('s_code')] == AMBIGUOUS, axis=1))

    (n1, a1), (n2, a2) = counts(first[keep]), counts(second)
    worse = moved[keep] & ((n2 < n1) | (a2 > a1))
    index = np.nonzero(keep)[0][worse]
    ra[index], dec[index] = np.array(reference['ra_deg'])[index], np.array(reference['dec_deg'])[index]
    accepted = moved & keep
    accepted[index] = False

    final = match_epochs(subset_reference(reference, keep, ra, dec), epoch_files, None, phase_centre, match_threshold)
    moves = (f", shift median {np.median(shift[accepted]):.2f}\", largest {shift[accepted].max():.2f}\""
             if accepted.any() else "")
    s_code = column_index('s_code')
    msg(f"Reference refinement: {tally['candidates']} of {len(moved)} references with >= {min_matches} S matches")
    msg(f"{tally['loose']} too loose (scatter > {REFINE_TIGHTNESS:g}x expected), {tally['outside']} would leave the "
        f"matching ellipse, {int(moved.sum())} moved")
    msg(f"{int(worse.sum())} reverted as worse, {int((~keep).sum())} duplicates (< {REFINE_MERGE_BMIN:g} BMIN) "
        f"dropped; {int(accepted.sum())} kept{moves}")
    for j, n_before, n_after, a_before, a_after in zip(index, n1[worse], n2[worse], a1[worse], a2[worse]):
        position = SkyCoord(reference['ra_deg'][j], reference['dec_deg'][j], unit='deg').to_string('hmsdms', precision=2)
        msg(f"  reverted {position}: moved {shift[j]:.2f}\", matches {n_before} -> {n_after}, "
            f"A epochs {a_before} -> {a_after}")
    msg(f"Matches {int(np.isfinite(first[:, :, RA]).sum())} -> {int(np.isfinite(final[:, :, RA]).sum())}, A epochs "
        f"{int((first[:, :, s_code] == AMBIGUOUS).sum())} -> {int((final[:, :, s_code] == AMBIGUOUS).sum())}")
    original = np.column_stack([reference['ra_deg'], reference['dec_deg']])[keep]
    return final, np.column_stack([ra, dec])[keep], original


# ============================================================================
# SOURCE AND EPOCH SELECTION
# ============================================================================

def variability_significance(flux, rms, band, k, frac_flux_sys, min_epochs_per_band):
    """
    Variability of one source in sigma, from the chi-squared of its fluxes, robust to failed fits.

    Epochs are grouped by frequency band (utils.frequency_bands, one label per
    epoch) and each band is compared with its own median, so spectral-index
    offsets between bands do not count as variability. Each measurement's
    error is the larger of k times its rms (k from peak_noise_factor) and
    frac_flux_sys times the band's median flux (flux-scale calibration).

    A failed PyBDSF fit can report a peak far from the image's (a near-zero
    peak beside a bright source, or a several-Gaussian island's inflated one),
    and one such epoch would dominate the chi-squared. So within each band the
    measurements' deviations from the median, in units of their errors, are
    compared with their own robust spread (1.4826 MAD, at least 1); those more
    than VARIABILITY_CLIP spreads out are set aside before the chi-squared. A
    truly variable source has a wide spread, so its epochs are kept and it is
    still caught. Bands with fewer than min_epochs_per_band epochs left are
    skipped. Per-band chi-squared values are summed and converted to a
    one-sided significance.

    Returns
    -------
    significance : float
        In sigma, or NaN if no band had enough epochs.
    set_aside : ndarray of bool, one per epoch
        The measurements set aside as failed fits.
    """
    ok = np.isfinite(flux) & np.isfinite(rms)
    set_aside = np.zeros(flux.size, bool)
    epochs = np.flatnonzero(ok)
    flux, rms, band = flux[ok], rms[ok], band[ok]
    chi2_stat, dof = 0.0, 0
    for label in np.unique(band):
        in_band = band == label
        f = flux[in_band]
        err = np.maximum(k * rms[in_band], frac_flux_sys * abs(np.median(f)))
        z = (f - np.median(f)) / err
        spread = max(1.4826 * np.median(np.abs(z - np.median(z))), 1.0)
        good = np.abs(z - np.median(z)) <= VARIABILITY_CLIP * spread
        set_aside[epochs[in_band][~good]] = True
        if good.sum() < min_epochs_per_band:
            continue
        f, err = f[good], err[good]
        chi2_stat += np.sum((f - np.median(f)) ** 2 / err ** 2)
        dof += int(good.sum()) - 1
    if dof <= 0:
        return np.nan, set_aside
    p_value = np.clip(chi2.sf(chi2_stat, dof), 1e-10, 1 - 1e-10)
    return norm.isf(p_value), set_aside


def peak_noise_factor(catalog, candidates, snr_range=PEAK_NOISE_SNR, min_detections=PEAK_NOISE_MIN_DETECTIONS):
    """
    Scatter of a fitted peak over the image rms, k, measured from the data.

    The residuals (peak - median peak) / rms of every candidate source with
    median detected SNR inside snr_range and at least min_detections
    detections are pooled, and k is their robust (1.4826 MAD) scatter. The
    range keeps sources bright enough that the detection threshold does not
    truncate their peaks and faint enough that flux-scale errors do not
    dominate; the MAD keeps the few variable ones out.
    """
    peak, rms = catalog[:, :, FLUX], catalog[:, :, RMS]
    with np.errstate(all='ignore'):
        median_snr = bn.nanmedian(catalog[:, :, SNR], axis=1)
        z = (peak - bn.nanmedian(peak, axis=1)[:, None]) / rms
    use = (candidates & (median_snr >= snr_range[0]) & (median_snr < snr_range[1])
           & (np.sum(np.isfinite(peak), axis=1) >= min_detections))
    if not use.any():
        raise ValueError(f"No source at median SNR {snr_range[0]:g}-{snr_range[1]:g} with at least "
                         f"{min_detections} detections to measure the peak noise from")
    pooled = z[use]
    k = float(1.4826 * np.median(np.abs(pooled[np.isfinite(pooled)])))
    msg(f"Peak noise: k = {k:.3f} rms, from {int(use.sum())} sources at median SNR "
        f"{snr_range[0]:g}-{snr_range[1]:g}")
    return k


def nearest_neighbour_beams(catalog):
    """Distance from each source's median position to the nearest other matched source, in median BMAJ."""
    with np.errstate(all='ignore'):
        ra, dec = bn.nanmedian(catalog[:, :, RA], axis=1), bn.nanmedian(catalog[:, :, DEC], axis=1)
    seen = np.isfinite(ra) & np.isfinite(dec)
    distance = np.full(len(ra), np.inf)
    coords = SkyCoord(ra[seen] * u.deg, dec[seen] * u.deg, frame='icrs')
    _, separation, _ = match_coordinates_sky(coords, coords, nthneighbor=2)
    distance[seen] = separation.deg / bn.nanmedian(catalog[:, :, column_index('bmaj_deg')])
    return distance


def snr_counts(snr, edges=SELECTION_SNR_EDGES):
    """Number of sources in each SNR bin, then the total."""
    return list(np.histogram(snr, bins=edges)[0]) + [snr.size]


def snr_labels(edges=SELECTION_SNR_EDGES):
    """Column labels of the SNR bins (snr_counts), then 'all'."""
    labels = [f"<{edges[1]:g}"] + [f"{lo:g}-{hi:g}" for lo, hi in zip(edges[1:-2], edges[2:-1])]
    return labels + [f">{edges[-2]:g}", 'all']


def size_clip(metric, use, n_sigma, iterations=10):
    """
    One-sided, relative clip of the sources' size metric (log of the median size chi2 over epochs).

    The size test is against each epoch's header or effective beam (FINDER.beam_shape), so a point source's chi2
    follows roughly chi2_3 at any SNR while a resolved one's grows with SNR. Against the header beam a slightly
    broadened beam raises every bright source's chi2 too, which the relative clip absorbs. Sources are compared
    with the population rather than with a fixed cut: the median and robust scatter (1.4826 MAD) of the metric are
    taken over the sources not yet clipped, those above median + n_sigma scatter are clipped, and this repeats
    until nothing changes. Nothing is clipped on the low side.

    Parameters
    ----------
    metric : ndarray, shape (n_sources,)
    use : ndarray of bool
        Sources taking part; the rest pass.
    n_sigma : float

    Returns
    -------
    passed : ndarray of bool
    centre, spread : float
        The final median and robust scatter.
    """
    passed = np.ones(len(metric), dtype=bool)
    centre = spread = np.nan
    for _ in range(iterations):
        values = metric[use & passed]
        if len(values) < 3:
            break
        centre = np.median(values)
        spread = 1.4826 * np.median(np.abs(values - centre))
        clipped = use & (metric > centre + n_sigma * spread)
        if np.array_equal(~clipped, passed):
            break
        passed = ~clipped
    return passed, centre, spread


def select_sources(catalog, thresholds, tolerance, radius, beam_shape='header'):
    """
    Keep sources detected in enough epochs that are point-like, mostly single Gaussians and not variable.

    Sources further than radius (MCMC.max_phase_offset_deg, by their median
    phase offset) from the phase centre are removed first, as the fit never
    uses them.
    A source needs max(epoch_fraction * n_epochs, epoch_min) detections (all
    epochs if there are fewer than epoch_min). It is point-like when the
    medians over its detections satisfy |Gaussian total flux / peak - 1| <
    flux_threshold and |axis / beam axis - 1| < size_threshold on both axes;
    testing medians, not single epochs, keeps every detection of a point
    source however noisy. With the AstKAT finder's catalogues, which carry
    its size test (against the beam FINDER.beam_shape names, as filtering.py
    passes it), that test replaces these: see size_clip. At least single_fraction of its detections must
    have PyBDSF S_Code S (one Gaussian alone in its island); a source mostly
    C or M is blended or structured, which can displace even its S epochs.
    Its variability significance must lie below variability_threshold;
    sources that cannot be tested are kept. Epochs are grouped into
    frequency bands with tolerance (MCMC.frequency_match_tolerance) as the fit
    groups them: the variability test compares each band with its own
    median, and the peak noise k is measured in the dominant band only, so a
    spectral index between bands does not inflate it.

    Logs a table of the sources each step removes in bins of median detected
    SNR (SELECTION_SNR_EDGES), with the point-like tests failed (a source can
    fail several) and how many removed sources have another matched source
    within NEIGHBOUR_BEAMS times BMAJ.

    Returns
    -------
    catalog : ndarray
        The kept sources.
    k : float
        The measured peak noise (see peak_noise_factor).
    keep : ndarray of bool, shape (n_sources,)
        Which input rows were kept.
    variability : dict
        variable, (n_sources,) bool: the rows that passed every test but variability (clearly detected, compact,
        single variable sources); significance, (n_sources,): in sigma, NaN where not tested; set_aside,
        (n_sources, n_epochs) bool: detections the test set aside as failed fits.
    """
    n_sources, n_epochs, _ = catalog.shape
    with np.errstate(all='ignore'):
        median_snr = bn.nanmedian(catalog[:, :, SNR], axis=1)
    neighbour = nearest_neighbour_beams(catalog) < NEIGHBOUR_BEAMS
    keep = np.isfinite(median_snr)
    rows = [('Sources matched', snr_counts(median_snr[keep]))]
    notes = []

    def remove(label, passed):
        """Record the sources a step removes, narrow keep to those that pass, and return the removed."""
        removed = keep & ~passed
        rows.append((label, [-n for n in snr_counts(median_snr[removed])]))
        keep[:] = keep & passed
        return removed

    with np.errstate(all='ignore'):
        offset = bn.nanmedian(catalog[:, :, column_index('phase_offset_deg')], axis=1)
    remove(f"Phase centre (<= {radius:g} deg)", offset <= radius)

    epoch_min = float(thresholds['epoch_min'])
    if n_epochs < epoch_min:
        need = n_epochs
        msg(f"Warning: only {n_epochs} epochs, fewer than epoch_min ({epoch_min:.0f}); requiring all of them")
    else:
        need = max(float(thresholds['epoch_fraction']) * n_epochs, epoch_min)
    remove(f"Detection (>= {need:.0f} epochs)", np.sum(np.isfinite(catalog[:, :, FLUX]), axis=1) >= need)

    # A source ambiguous or blended (A) in many epochs is a pair the matching cannot separate.
    code = catalog[:, :, column_index('s_code')]
    ambiguous_fraction = float(thresholds['ambiguous_fraction'])
    with np.errstate(all='ignore'):
        ambiguous = np.sum(code == AMBIGUOUS, axis=1) / np.sum(np.isfinite(code), axis=1)
    remove(f"Unblended (A <= {ambiguous_fraction * 100:.0f}%)", ambiguous <= ambiguous_fraction)

    size = catalog[:, :, column_index('size_chi2')]
    if np.isfinite(size).any():
        # AstKAT finder: each source's median size test over its epochs, against each epoch's beam_shape beam,
        # clipped on the high side only, relative to the population (size_clip)
        n_sigma = float(thresholds.get('size_clip_sigma', 5.0))
        with np.errstate(all='ignore'):
            metric = np.log(np.maximum(bn.nanmedian(size, axis=1), SIZE_CHI2_FLOOR))
        compact, centre, spread = size_clip(metric, keep & np.isfinite(metric), n_sigma)
        removed = remove(f"Compact (size chi2 clip, {n_sigma:g} sigma)", compact)
        notes.append(f"Size clip against the {beam_shape} beam: median size chi2 of the sources "
                     f"{np.exp(centre):.2f}, robust scatter of its log {spread:.2f}, sources above "
                     f"{np.exp(centre + n_sigma * spread):.1f} removed; neighbour < {NEIGHBOUR_BEAMS:g} beams: "
                     f"{int((removed & neighbour).sum())}")
    else:
        flux_threshold, size_threshold = float(thresholds['flux_threshold']), float(thresholds['size_threshold'])
        with np.errstate(all='ignore'):
            median = {name: bn.nanmedian(catalog[:, :, column_index(name)], axis=1)
                      for name in ('flux_ratio', 'maj_ratio', 'min_ratio')}
        fails = {'flux ratio': ~(np.abs(median['flux_ratio'] - 1.0) < flux_threshold),
                 'major': ~(np.abs(median['maj_ratio'] - 1.0) < size_threshold),
                 'minor': ~(np.abs(median['min_ratio'] - 1.0) < size_threshold)}
        removed = remove("Point-like (medians)", ~(fails['flux ratio'] | fails['major'] | fails['minor']))
        notes.append("Point-like failures: " + ", ".join(f"{name} {int((removed & fail).sum())}"
                                                         for name, fail in fails.items())
                     + f"; neighbour < {NEIGHBOUR_BEAMS:g} beams: {int((removed & neighbour).sum())}")

    single_fraction = float(thresholds['single_fraction'])
    with np.errstate(all='ignore'):
        single = (np.sum(code == S_CODES.index('S'), axis=1) / np.sum(np.isfinite(code) & (code != AMBIGUOUS), axis=1)
                  >= single_fraction)
    removed = remove(f"Single Gaussian (S >= {single_fraction * 100:.0f}%)", single)
    notes.append(f"Single Gaussian removals with a neighbour < {NEIGHBOUR_BEAMS:g} beams: "
                 f"{int((removed & neighbour).sum())}")

    # Peaks scatter by more than the rms (position and size fitted, correlated noise), so the
    # variability test uses the measured factor, from the dominant band alone.
    band = frequency_bands(epoch_frequencies(catalog), tolerance)
    if band.max() > 0:
        msg(f"Frequency bands (within {tolerance * 100:g}%): {band.max() + 1}, the dominant one with "
            f"{int((band == 0).sum())} of {n_epochs} epochs")
    k = peak_noise_factor(catalog[:, band == 0], keep)
    significance = np.full(n_sources, np.nan)
    set_aside = np.zeros(catalog.shape[:2], bool)
    for i in np.nonzero(keep)[0]:
        significance[i], set_aside[i] = variability_significance(
            catalog[i, :, FLUX], catalog[i, :, RMS], band, k, float(thresholds['frac_flux_sys']),
            float(thresholds['min_epochs_per_freq_group']))
    clipped = int(set_aside.sum())
    threshold = float(thresholds['variability_threshold'])
    untested = int((keep & np.isnan(significance)).sum())
    variable = remove(f"Variability (< {threshold:g} sigma)", ~(significance >= threshold))
    if untested:
        notes.append(f"Variability: {untested} sources kept untested")
    if clipped:
        notes.append(f"Variability: {clipped} detections more than {VARIABILITY_CLIP:g} robust deviations from their "
                     f"source's median flux set aside as failed fits")
    rows.append(('Kept', snr_counts(median_snr[keep])))

    labels = snr_labels()
    msg("Source selection")
    msg("  Counts are sources, binned by each source's median SNR over the epochs it is detected in;")
    msg("  a source's single detections can be brighter or fainter than its bin")
    msg(f"  {'':<34}" + "".join(f"{label:>10}" for label in labels))
    for label, counts in rows:
        msg(f"  {label:<34}" + "".join(f"{c:>10}" if c else f"{'.':>10}" for c in counts))
    for note in notes:
        msg(f"  {note}")
    return catalog[keep], k, keep, {'variable': variable, 'significance': significance, 'set_aside': set_aside}


def drop_sparse_epochs(catalog, config):
    """
    Remove epochs with fewer than THRESHOLDS.min_sources_per_epoch sources.

    The same epochs are removed from observation_properties.json and, for
    simulations, from per_epoch_offsets.csv, so all three stay aligned.
    """
    minimum = config['THRESHOLDS']['min_sources_per_epoch']
    sparse = np.sum(np.isfinite(catalog[:, :, RA]), axis=0) < minimum
    if not sparse.any():
        msg(f"Epoch filter (< {minimum} sources): no epochs removed")
        return catalog

    positions = np.nonzero(sparse)[0].tolist()
    reason = f"< {minimum} sources detected"
    image_dir = config['BOOKKEEPING'].get('image_dir')
    if image_dir:
        remove_truth_csv_rows_by_position(Path(image_dir) / 'per_epoch_offsets.csv', positions, reason=reason)
    remove_observation_properties_entries(RESULTS_DIR / 'observation_properties.json',
                                          positions_to_remove=positions, reason=reason)
    msg(f"Epoch filter (< {minimum} sources): removed epochs {positions}, {int((~sparse).sum())} kept")
    return catalog[:, ~sparse, :]


def epoch_date(epoch_file, project_name):
    """DATE-OBS of an epoch from its filtered catalogue's name, filtered_catalog_{DATE-OBS}_{project}.json."""
    return epoch_file.stem[len('filtered_catalog_'):-len(f'_{project_name}')]


def write_light_curves(path, catalog, rows, dates, set_aside):
    """Write rows' light curves as CSV: one line per source and epoch, NaN where not detected."""
    with open(path, 'w', newline='') as f:
        curves = csv.writer(f)
        curves.writerow(['source', 'epoch', 'date_obs', 'freq_Hz', 'peak_Jy', 'rms_Jy', 's_code', 'set_aside'])
        for source, row in enumerate(rows):
            for e, date in enumerate(dates):
                values = catalog[row, e]
                code = values[column_index('s_code')]
                curves.writerow([source, e, date, f"{values[column_index('freq_Hz')]:.6e}",
                                 f"{values[FLUX]:.6e}", f"{values[RMS]:.6e}",
                                 S_CODES[int(code)] if np.isfinite(code) and int(code) < len(S_CODES) else 'nan',
                                 int(set_aside[row, e])])


def write_variable_sources(catalog, variability, ref_pos, epoch_files, project_name, k=1.0, frac_flux_sys=0.0):
    """
    Write the variable sources and the sources with detections set aside as failed fits (select_sources'
    variability), their light curves as CSV and as plots.

    catalog and epoch_files are the full match, before sources or epochs were removed, so every epoch keeps its
    place; ref_pos (n_sources, 2) are the reference positions (deg) the match used. The plots' error bars are the
    variability test's, max(k rms, frac_flux_sys median), with the median over all bands; set-aside detections
    are marked. Sources that are both variable and have detections set aside are listed as variable only.
    """
    variable, significance, set_aside = (variability[key] for key in ('variable', 'significance', 'set_aside'))
    rows = np.flatnonzero(variable)
    clipped_rows = np.flatnonzero(set_aside.any(axis=1) & ~variable)
    dates = [epoch_date(f, project_name) for f in epoch_files]

    sources_file = RESULTS_DIR / f"variable_sources_{project_name}.csv"
    with open(sources_file, 'w', newline='') as f:
        sources = csv.writer(f)
        sources.writerow(['source', 'ra_deg', 'dec_deg', 'n_detections', 'median_peak_Jy', 'median_snr',
                          'significance_sigma', 'n_set_aside'])
        for source, row in enumerate(rows):
            detected = np.isfinite(catalog[row, :, FLUX])
            sources.writerow([source, f"{ref_pos[row, 0]:.7f}", f"{ref_pos[row, 1]:.7f}", int(detected.sum()),
                              f"{np.median(catalog[row, detected, FLUX]):.6e}",
                              f"{np.median(catalog[row, detected, SNR]):.2f}", f"{significance[row]:.2f}",
                              int(set_aside[row].sum())])
    curves_file = RESULTS_DIR / f"variable_lightcurves_{project_name}.csv"
    write_light_curves(curves_file, catalog, rows, dates, set_aside)
    clipped_file = RESULTS_DIR / f"set_aside_lightcurves_{project_name}.csv"
    write_light_curves(clipped_file, catalog, clipped_rows, dates, set_aside)

    for prefix, chosen in (('variable', rows), ('set_aside', clipped_rows)):
        for source, row in enumerate(chosen):
            peak, rms = catalog[row, :, FLUX], catalog[row, :, RMS]
            systematic = frac_flux_sys * abs(np.nanmedian(peak))
            variable_lightcurve_figure(f"{prefix}_{source:03d}", ref_pos[row, 0], ref_pos[row, 1], dates, peak,
                                       np.maximum(k * rms, systematic), systematic, significance[row],
                                       set_aside[row])
    msg(f"Variable sources (compact, single, failed only variability): {len(rows)}, saved {sources_file} and "
        f"{curves_file}")
    msg(f"Sources with detections set aside as failed fits: {len(clipped_rows)}, saved {clipped_file}")
    if len(rows) or len(clipped_rows):
        msg("Light curves of both in plots/variables/ (variable_*, set_aside_*)")


# ============================================================================
# MAIN
# ============================================================================

def main():
    """Match, select and save the project's sources."""
    title("AstKAT source matching")
    with open(CONFIG_FILE, 'r') as f:
        config = yaml.safe_load(f)

    phase_centre = project_phase_centre(config)

    # Sources are identified against one reference list: the deep image if available.
    reference, epoch_files, ref_epoch = reference_catalogue(config)
    msg(f"Reference catalogue: {len(reference['ra_deg'])} sources")

    # One row per reference source and one column per epoch; NaN where a source is not detected. A deep
    # reference is refined on a first match, as the stack can place it off its source; an epoch reference
    # is already an epoch's own fit.
    match_threshold = float(config['THRESHOLDS']['match_threshold'])
    if ref_epoch is None:
        catalog, ref_pos, original = two_pass_match(reference, epoch_files, phase_centre, match_threshold,
                                                    int(config['THRESHOLDS']['epoch_min']))
    else:
        catalog = match_epochs(reference, epoch_files, ref_epoch, phase_centre, match_threshold)
        ref_pos = original = np.column_stack([reference['ra_deg'], reference['dec_deg']])
    beam_summary(epoch_files)

    # Chance matches, from the reference list shifted off its sources; a diagnostic only.
    project_name = config['BOOKKEEPING']['project_name']
    rates = false_match_rate(ref_pos[:, 0], ref_pos[:, 1], catalog, epoch_files, ref_epoch, phase_centre,
                             match_threshold)
    log_false_matches(rates)
    rates_file = RESULTS_DIR / f"false_matches_{project_name}.json"
    with open(rates_file, 'w') as f:
        json.dump(rates, f, indent=4)
    msg(f"Saved {rates_file}")

    # Keep sources detected often enough and with steady flux, as variable sources make poor references.
    matched = catalog
    catalog, k, keep, variability = select_sources(
        catalog, config['THRESHOLDS'], float(config['MCMC']['frequency_match_tolerance']),
        float(config['MCMC']['max_phase_offset_deg']), (config.get('FINDER') or {}).get('beam_shape', 'header'))

    write_variable_sources(matched, variability, ref_pos, epoch_files, project_name, k,
                           float(config['THRESHOLDS']['frac_flux_sys']))

    # Epochs with too few sources cannot constrain their own translation in the fit.
    catalog = drop_sparse_epochs(catalog, config)

    # The measured peak noise k is where fit.py starts its own.
    out_file = RESULTS_DIR / f"matched_catalog_{project_name}.npz"
    np.savez(out_file, data=catalog, columns=list(CATALOG_COLUMNS), shape=catalog.shape, peak_noise=k,
             reference_ra_deg=ref_pos[keep, 0], reference_dec_deg=ref_pos[keep, 1],
             original_ra_deg=original[keep, 0], original_dec_deg=original[keep, 1],
             description="AstKAT matched source catalogue (n_sources, n_epochs, n_columns); "
                         "snr is each detection's peak flux over its rms; peak_noise the measured k")
    msg(f"Saved {out_file}: {catalog.shape[0]} sources x {catalog.shape[1]} epochs, peak noise k = {k:.3f}")
    log_snr_range(catalog)


def log_snr_range(catalog):
    """Log the curated catalogue's SNR range: of each source's median over its detections, and of all detections."""
    snr = catalog[:, :, SNR]
    detected = np.isfinite(snr)
    if not detected.any():
        return
    median = np.array([np.median(row[np.isfinite(row)]) for row in snr[detected.any(axis=1)]])
    msg(f"Curated catalogue SNR: source medians {median.min():.1f} to {median.max():.1f}, "
        f"single detections {snr[detected].min():.1f} to {snr[detected].max():.1f}")


if __name__ == "__main__":
    main()
