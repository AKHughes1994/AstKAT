#!/usr/bin/env python3
"""
AstKAT image simulation.

Makes a set of epoch images of one field with known source positions, known
astrometric errors and known per-epoch translations, for testing the
pipeline end to end.

Modes
    noise   realistic images: noise whose autocorrelation is the beam, the
            systematic floor B injected, and the SNR-dependent error left to
            PyBDSF's own fitting
    flat    a flat background with every error injected directly:
            sigma = sqrt(s^2 + B^2) in beam units, with
            s = A SNR^-beta [(1 + SNR_b / SNR) / (1 + SNR_b)]^gamma (A at SNR 1),
            an optional outlier fraction, and peaks p = S + k N(0, 1) at
            unit rms, so PyBDSF detects exactly the peaks at or above its
            threshold
    catalogue
            the joint model's own data, written straight to the matched
            catalogue and observation_properties.json so fit.py can run
            without extraction or matching: positions, outliers and peaks
            as in flat mode, and a detection only where p >=
            CATALOGUE_DETECTION_SNR; the flat images are written too
    reference
            one epoch per real image given with --reference (files, or
            directories whose *.fits files are used), as noise mode
            but with each image's pixel scale, phase centre, frequency, date
            and beam, at the size set by -s (so the true pixel positions
            match the other modes), and noise synthesised with the
            autocorrelation and rms of the image's own noise. By default
            these are measured as the source finder measures them
            (finder.measure_noise): emission masked, within the primary
            beam's half-power radius or --noise-radius; --reference-region
            measures them in a source-free box instead. Only the most common
            frequency band is used, and the images kept are listed
    target  a moving target in an existing project's epochs, written as a
            catalogue for target.py; needs fit.py and offsets.py outputs and
            runs from the project directory

    For a given seed the noise, flat and catalogue modes share the field
    centre, true positions, SNRs, epoch translations, flux scales and beams;
    reference mode shares the same draws but takes its centre and beams from
    the images. Each of these comes from its own random stream, so draws made
    by one mode alone never shift them.

    In noise, flat, catalogue and reference modes each epoch's image (sources and noise)
    is multiplied by 1 + g_e, a flux-scale error shared by every source, with
    g_e normal of sigma f_sys (--flux-sys), and each source's peak by
    1 + f_frac N(0, 1), an error of its own (--flux-frac).

    Noise and reference modes also add extended sources, --extended-fraction
    of the point sources and at least one when on, each a
    chain of overlapping elliptical Gaussians of intrinsic FWHM 1 to 3 times
    the median BMAJ. Every epoch convolves them with its own beam at a fixed
    integrated flux density and shifts them by its translation. They test how
    extended emission is handled and are not in true_source_positions.csv.

    In noise and reference modes the noise level also varies smoothly across
    the field: each epoch's noise is multiplied by s = exp(a f), f a unit-variance
    Gaussian random field of correlation FWHM --noise-variation-fwhm and a set by
    --noise-variation, with mean(s^2) = 1 so the image rms is still the epoch rms.
    The map is fixed on the sky, the same in every epoch.

Usage
    python simulate.py --mode noise -b 0.01
    python simulate.py --mode noise --extended-fraction 0.05
    python simulate.py --mode flat -a 1.0 -b 0.01
    python simulate.py --mode catalogue -a 1.0 -b 0.01 -k 1.3
    python simulate.py --mode reference --reference images/ -b 0.01
    python simulate.py --mode reference --reference images/ --noise-radius 0.3
    python simulate.py --mode reference --reference images/ --reference-region "2048 1800 400" -b 0.01
    python simulate.py --mode reference --reference images/*.fits --reference-region "17:27:43.3 -16:12:04 400"
    python simulate.py --mode reference --reference images/*.fits --reference-region "2048 1800 400"
    python simulate.py --mode target -i 20 --v0 3 --decel 0.04

Writes, in the output directory
    {prefix}NNNN.fits                 one image per epoch (sim_ref_img_ in reference mode)
    true_source_positions.csv/.reg    true source positions (and *_pixels.reg)
    expected_values.json              injected parameters and per-epoch truth
    per_epoch_offsets.csv             injected epoch translations, RA and Dec in arcsec, and flux scales g_e
    noise and reference modes also
    true_extended_sources.csv         extended source components, with their intrinsic shapes
    true_extended_sources_pixels.reg  their intrinsic half-maximum ellipses (DS9, image pixels)
    truth/noise_scale.fits            the noise-level map s, when --noise-variation is above 0 (in a subfolder,
                                      so the image folder holds only epoch images)
    catalogue mode also
    matched_catalog.npz               the matched catalogue, columns as in utils.CATALOG_COLUMNS
    observation_properties.json       per-epoch image properties, as extraction.py writes them
    target mode instead
    target_trajectory.txt             the target catalogue, input to target.py
    target_trajectory_truth.csv       true track and injected translation per epoch

Writes, in plots/ of the working directory
    noise mode with correlated noise
    simulate_noise_correlation.pdf/.png   the simulated noise autocorrelation against the beam
    reference mode
    simulate_reference_noise/{image}.png  per reference image: its noise box (--reference-region only), and
                                          the reference and synthesised autocorrelations against the beam
    simulate_reference_noise.pdf/.png     correlation FWHM ratios of every epoch
"""

import argparse
import csv
import json
import multiprocessing
import os
import resource
import secrets
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import astropy.units as u
from astropy.convolution import Gaussian2DKernel
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.modeling.models import Gaussian2D
from astropy.table import QTable
from astropy.time import Time
from astropy.wcs import WCS, FITSFixedWarning
from photutils.datasets import make_model_image
from scipy.ndimage import binary_dilation, label, map_coordinates
from scipy.optimize import curve_fit
from scipy.signal import fftconvolve

try:
    from .utils import get_system_resources
    from .utils import msg, title, DEFAULT_SEED, SIMULATION_TRUTH_FILE, CATALOG_COLUMNS, S_CODES, \
        PYBDSF_SNR_THRESHOLD, parse_phase_center
    from .extraction import image_properties
    from .finder import measure_noise, read_image, primary_beam_radius, DEFAULTS as FINDER_DEFAULTS
    from .plot import simulation_noise_figure, reference_noise_epoch_figure, reference_noise_summary_figure
except ImportError:
    from utils import get_system_resources
    from utils import msg, title, DEFAULT_SEED, SIMULATION_TRUTH_FILE, CATALOG_COLUMNS, S_CODES, \
        PYBDSF_SNR_THRESHOLD, parse_phase_center
    from extraction import image_properties
    from finder import measure_noise, read_image, primary_beam_radius, DEFAULTS as FINDER_DEFAULTS
    from plot import simulation_noise_figure, reference_noise_epoch_figure, reference_noise_summary_figure


# Per-mode settings: file prefix and default output directory.
MODES = {
    'noise': {'prefix': 'sim_img_', 'output_dir': 'sim_images'},
    'flat': {'prefix': 'sim_flat_img_', 'output_dir': 'sim_images_flat'},
    'catalogue': {'prefix': 'sim_cat_img_', 'output_dir': 'sim_catalogue'},
    'reference': {'prefix': 'sim_ref_img_', 'output_dir': 'sim_reference'},
    'target': {'output_dir': 'sim_target'},
}

PIXEL_SCALE = 1.0                # arcsec per pixel
IMAGE_SIZE = 2560                # pixels per side
N_IMAGES = 100
N_SOURCES = 500
EDGE_BUFFER = 50                 # pixels kept free of sources at the image edge
MIN_BEAM_PIXELS = 3.0            # least BMIN in pixels
MIN_BEAM_RATIO = 1.15            # least BMAJ / BMIN; PyBDSF's fix_to_beam fits peaks ~5% low for near-circular beams
MAX_BEAM_RATIO = 3.0             # largest BMAJ / BMIN of the first epoch's beam

SNR_POWERLAW = -1.5              # source SNR distribution, P(SNR) ~ SNR^-1.5
MIN_SNR, MAX_SNR = 4.0, 1000.0
MIN_RMS, MAX_RMS = 1.0, 100.0    # noise mode: range of the field's RMS when not given
RMS_VARIATION = 0.05             # noise mode: fractional epoch-to-epoch RMS scatter
FLAT_BACKGROUND = 1e-5           # flat mode: background level ...
FLAT_BACKGROUND_SIGMA = 1e-3     # ... and a tiny pixel scatter, far below the unit RMS of the SNR scale
CATALOGUE_DETECTION_SNR = PYBDSF_SNR_THRESHOLD   # catalogue mode: a peak at or above this many rms is detected
CATALOGUE_FILE = 'matched_catalog.npz'
OBSERVATION_FILE = 'observation_properties.json'

EPOCH_OFFSET_SIGMA = 0.2         # injected epoch translation per axis, arcsec
START_DATE = '1994-09-20T03:00:00'
CADENCE_DAYS = 1.0               # days between epochs
FREQ_HZ = 1.284e9                # MeerKAT L band
BANDWIDTH_HZ = 856e6
BAD_FREQ_FACTOR = 10.0           # frequency of the deliberately wrong epochs (--n-bad-freq-epochs)
FWHM_TO_SIGMA = 1.0 / (2.0 * np.sqrt(2.0 * np.log(2.0)))

NOISE_CHECK_SIZE = 512           # pixels per side of the region whose noise autocorrelation is measured
NOISE_CHECK_MAX_LAG = 10.0       # default largest lag measured (--max-lag), in BMAJ; capped at a quarter of the
                                 # ... noise field's side
NOISE_CHECK_LOBE = 0.2           # the connected region above this rho around zero lag is fitted
MEMORY_FRACTION = 0.75          # reference mode: share of available memory the parallel measurements may use
MEMORY_HEADROOM = 1.5           # ... and each one's measured peak memory is budgeted at this many times
SOURCE_LEVEL = 5.0               # reference mode: pixels beyond this many robust sigma are masked as sources
MAD_TO_SIGMA = 1.4826
RANDOM_STREAMS = ('truth', 'beams', 'field_rms', 'epochs', 'extended', 'noise_scale')   # independent random
                                                                          # ... streams, one per purpose; appending
                                                                          # ... one leaves the rest unchanged

NOISE_VARIATION = 0.2            # noise and reference modes: noise level s = exp(a f), a this (--noise-variation)
NOISE_VARIATION_FWHM = 0.1       # FWHM of f's correlation, as a fraction of the image side (--noise-variation-fwhm)

EXTENDED_FRACTION = 0.03         # noise and reference modes: extended sources per point source (--extended-fraction)
EXTENDED_COMPONENTS = (3, 6)     # Gaussians per extended source, inclusive
EXTENDED_SIZE = (1.0, 3.0)       # intrinsic FWHM of each component's major axis, in units of the median BMAJ;
                                 # ... the minor axis lies between the lower bound and the major axis
EXTENDED_STEP = (0.25, 0.5)      # separation of neighbouring components over the sum of their major FWHMs;
                                 # ... at most 0.5, so neighbours overlap at half maximum
EXTENDED_BEND = 30.0             # sigma of the change in chain direction from one component to the next, degrees
EXTENDED_PA_SCATTER = 20.0       # sigma of each component's major axis about the chain direction, degrees
EXTENDED_SNR = (10.0, 100.0)     # peak SNR of each component in an image at the median beam, log-uniform


# ============================================================================
# FIELD AND BEAMS
# ============================================================================

def random_pointing(rng):
    """Random field centre (RA, Dec) in degrees, uniform on the sky away from the poles."""
    return rng.uniform(0.0, 360.0), np.degrees(np.arcsin(rng.uniform(-0.9, 0.9)))


def make_beam(bmaj, bmin, bpa):
    """Beam dict from FWHM axes in pixels and position angle in degrees (East of North)."""
    return {'bmaj_pixels': bmaj, 'bmin_pixels': bmin, 'bpa_deg': bpa,
            'bmaj_sigma': bmaj * FWHM_TO_SIGMA, 'bmin_sigma': bmin * FWHM_TO_SIGMA}


def first_beam(rng):
    """
    Random beam with BMIN from MIN_BEAM_PIXELS to MIN_BEAM_PIXELS + 2 pixels and an axis ratio
    log-uniform in [MIN_BEAM_RATIO, MAX_BEAM_RATIO], so elongated beams are rare.
    """
    bmin = MIN_BEAM_PIXELS + 2.0 * rng.random()
    ratio = np.exp(rng.uniform(np.log(MIN_BEAM_RATIO), np.log(MAX_BEAM_RATIO)))
    return make_beam(bmin * ratio, bmin, rng.uniform(-90.0, 90.0))


def perturbed_beam(rng, first):
    """
    Beam with each axis scaled by 0.66-1.33 of the first epoch's and a new random position angle.

    Neither axis falls below MIN_BEAM_PIXELS, and the major axis is stretched
    where needed so BMAJ / BMIN is at least MIN_BEAM_RATIO.
    """
    axes = sorted([max(first['bmaj_pixels'] * rng.uniform(0.66, 1.33), MIN_BEAM_PIXELS),
                   max(first['bmin_pixels'] * rng.uniform(0.66, 1.33), MIN_BEAM_PIXELS)])
    return make_beam(max(axes[1], MIN_BEAM_RATIO * axes[0]), axes[0], rng.uniform(-90.0, 90.0))


def epoch_beam_list(rng, n_epochs, same_beam=False, circular=False):
    """One beam per epoch: the first drawn at random, then perturbations of it unless same_beam."""
    ref = first_beam(rng)
    beams = [ref] + [ref if same_beam else perturbed_beam(rng, ref) for _ in range(n_epochs - 1)]
    if circular:
        beams = [make_beam(b['bmaj_pixels'], b['bmaj_pixels'], b['bpa_deg']) for b in beams]
    return beams


def truncated_powerlaw(rng, alpha, xmin, xmax, size):
    """Samples from P(x) ~ x^alpha on [xmin, xmax] by inverse-transform sampling."""
    u_ = rng.uniform(0.0, 1.0, size)
    if abs(alpha + 1.0) < 1e-8:
        return xmin * (xmax / xmin) ** u_
    a1 = alpha + 1.0
    return (u_ * (xmax ** a1 - xmin ** a1) + xmin ** a1) ** (1.0 / a1)


# ============================================================================
# POSITIONS AND ERRORS
# ============================================================================

def pixels_to_radec(x, y, centre, image_size, pixel_scale):
    """RA and Dec in degrees of 0-indexed pixel positions, with the images' SIN projection (pixel_scale in arcsec)."""
    header = fits.Header()
    header.update({'NAXIS': 2, 'CTYPE1': 'RA---SIN', 'CTYPE2': 'DEC--SIN',
                   'CRPIX1': image_size / 2 + 1, 'CRPIX2': image_size / 2 + 1,
                   'CRVAL1': float(centre[0]), 'CRVAL2': float(centre[1]),
                   'CDELT1': -pixel_scale / 3600.0, 'CDELT2': pixel_scale / 3600.0,
                   'CUNIT1': 'deg', 'CUNIT2': 'deg'})
    return WCS(header).wcs_pix2world(np.asarray(x, float) + 1.0, np.asarray(y, float) + 1.0, 1)


def error_sigma(snr, A, beta, snr_break, gamma, beam, B, b_absolute, pixel_scale):
    """
    Astrometric error along the beam's major and minor axes, each in units of that axis's beam sigma.

    The SNR term is A SNR^-beta [(1 + snr_break / SNR) / (1 + snr_break)]^gamma,
    A at SNR 1; beta = 1 and gamma = 0 give the textbook A / SNR. The floor B
    adds in quadrature: a fraction of each axis's beam sigma, or with
    b_absolute B arcsec on both axes, B over that axis's beam sigma here
    (pixel_scale arcsec per pixel).

    Returns
    -------
    sigma_major, sigma_minor : ndarray
    """
    s = A * snr ** -beta * ((1.0 + snr_break / snr) / (1.0 + snr_break)) ** gamma
    if b_absolute:
        floor_major = B / (beam['bmaj_sigma'] * pixel_scale)
        floor_minor = B / (beam['bmin_sigma'] * pixel_scale)
    else:
        floor_major = floor_minor = B
    return np.sqrt(s ** 2 + floor_major ** 2), np.sqrt(s ** 2 + floor_minor ** 2)


def beam_offsets(rng, beam, sigma_major, sigma_minor):
    """
    Random position offsets in pixels for errors given in beam units.

    Each source gets a normal offset of width sigma_major along the beam's
    major axis and sigma_minor along its minor axis, each scaled by that axis's
    beam sigma and rotated by the position angle (major axis along
    (sin BPA, cos BPA) in RA, Dec). Pixel x increases to the West.
    """
    major = rng.normal(0.0, sigma_major) * beam['bmaj_sigma']
    minor = rng.normal(0.0, sigma_minor) * beam['bmin_sigma']
    pa = np.radians(beam['bpa_deg'])
    ra = minor * np.cos(pa) + major * np.sin(pa)
    dec = major * np.cos(pa) - minor * np.sin(pa)
    return -ra, dec


def write_true_positions(output_dir, positions, fluxes, centre, image_size, pixel_scale):
    """True source positions to true_source_positions.csv and DS9 region files (sky and pixel)."""
    x, y = positions
    ra, dec = pixels_to_radec(x, y, centre, image_size, pixel_scale)
    with open(output_dir / 'true_source_positions.csv', 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['source_id', 'ra_deg', 'dec_deg', 'x_pixels', 'y_pixels', 'flux_density'])
        for i in range(len(x)):
            writer.writerow([i] + [f"{v:.17g}" for v in (ra[i], dec[i], x[i], y[i], fluxes[i])])

    style = 'dashlist=8 3 font="helvetica 10 normal roman" select=1 highlite=1 dash=0 fixed=0 edit=1 move=1'
    coords = SkyCoord(ra * u.deg, dec * u.deg, frame='icrs')
    with open(output_dir / 'true_source_positions.reg', 'w') as f:
        f.write(f"# Region file format: DS9 version 4.1\nglobal color=green width=1 {style}\nfk5\n")
        for i, c in enumerate(coords):
            f.write(f"circle({c.ra.to_string(unit=u.hourangle, sep=':', precision=6, pad=True)},"
                    f"{c.dec.to_string(sep=':', precision=5, pad=True, alwayssign=True)},5\") # text={{S{i}}}\n")
    with open(output_dir / 'true_source_positions_pixels.reg', 'w') as f:
        f.write(f"# Region file format: DS9 version 4.1\nglobal color=red width=2 {style}\nimage\n")
        for i in range(len(x)):
            f.write(f"circle({x[i] + 1:.9f},{y[i] + 1:.9f},5) # text={{P{i}}}\n")
    msg(f"True source positions saved to {output_dir / 'true_source_positions.csv'} (with DS9 regions)")


# ============================================================================
# IMAGES
# ============================================================================

def epoch_date(epoch, cadence_days):
    """Observation date (ISO) of a simulated epoch, one every cadence_days from START_DATE."""
    return Time(Time(START_DATE, format='isot').mjd + epoch * cadence_days, format='mjd').isot


def fits_header(beam, centre, image_size, pixel_scale, date_obs, frequency_hz, mode, rms=None):
    """4-D radio FITS header (RA, Dec, frequency, Stokes) for one simulated epoch (pixel_scale in arcsec)."""
    scale = pixel_scale / 3600.0
    header = fits.Header()
    header.update({
        'SIMPLE': True, 'BITPIX': -32, 'NAXIS': 4, 'NAXIS1': image_size, 'NAXIS2': image_size,
        'NAXIS3': 1, 'NAXIS4': 1, 'BSCALE': 1.0, 'BZERO': 0.0, 'BUNIT': 'Jy/beam',
        'BMAJ': beam['bmaj_pixels'] * scale, 'BMIN': beam['bmin_pixels'] * scale, 'BPA': beam['bpa_deg'],
        'CTYPE1': 'RA---SIN', 'CRPIX1': image_size / 2 + 1, 'CRVAL1': centre[0], 'CDELT1': -scale, 'CUNIT1': 'deg',
        'CTYPE2': 'DEC--SIN', 'CRPIX2': image_size / 2 + 1, 'CRVAL2': centre[1], 'CDELT2': scale, 'CUNIT2': 'deg',
        'CTYPE3': 'FREQ', 'CRPIX3': 1, 'CRVAL3': frequency_hz, 'CDELT3': BANDWIDTH_HZ, 'CUNIT3': 'Hz',
        'CTYPE4': 'STOKES', 'CRPIX4': 1, 'CRVAL4': 1.0, 'CDELT4': 1.0,
        'EQUINOX': 2000.0, 'SPECSYS': 'TOPOCENT',
        'DATE-OBS': date_obs,
        'OBSERVER': 'AstKAT simulation', 'TELESCOP': 'MeerKAT', 'INSTRUME': f'Simulated ({mode})',
    })
    if rms is not None:
        header['NOISE'] = (rms, 'RMS noise level')
    return header


def correlated_noise(rng, image_size, beam, rms, correlated=True):
    """
    Gaussian noise of the given RMS whose autocorrelation is the beam, or white if correlated is False.

    White noise convolved with a Gaussian kernel of covariance K has
    autocorrelation of covariance 2 K, so the kernel has the beam's
    orientation and each axis's sigma divided by sqrt(2). An interferometer's
    thermal noise has the PSF as its autocorrelation, here the Gaussian beam.
    """
    noise = rng.standard_normal((image_size, image_size))
    if correlated:
        size = max(51, int(6 * max(beam['bmaj_sigma'], beam['bmin_sigma']))) | 1
        kernel = Gaussian2DKernel(x_stddev=beam['bmaj_sigma'] / np.sqrt(2.0),
                                  y_stddev=beam['bmin_sigma'] / np.sqrt(2.0),
                                  theta=np.radians(beam['bpa_deg'] + 90), x_size=size, y_size=size,
                                  mode='center').array
        noise = fftconvolve(noise, kernel, mode='same')
    return noise / np.sqrt(np.mean(noise ** 2)) * rms


def noise_autocorrelation(field, max_lag_pix, mask=None):
    """
    Unbiased autocorrelation coefficient of a mean-subtracted square field, optionally masked.

    Zero-padding to twice the field size removes circular wrap-around, and
    dividing by the number of unmasked pixel pairs at each lag removes the
    taper of the raw sum toward large lags and the pixels masked out.

    Parameters
    ----------
    field : ndarray, shape (n, n)
        Pixel values.
    max_lag_pix : int
        Largest lag L kept along each axis, in pixels.
    mask : ndarray of bool, shape (n, n), or None
        Pixels to use; None uses them all.

    Returns
    -------
    ndarray, shape (2 L + 1, 2 L + 1)
        Correlation coefficient indexed [dy, dx], 1 at zero lag in the centre.
    """
    n = field.shape[0]
    weight = np.ones(field.shape) if mask is None else mask.astype(float)
    residual = np.where(weight > 0, field - field[weight > 0].mean(), 0.0)
    shape = (2 * n, 2 * n)
    acf = np.fft.fftshift(np.fft.irfft2(np.abs(np.fft.rfft2(residual, s=shape)) ** 2, s=shape))
    pairs = np.fft.fftshift(np.fft.irfft2(np.abs(np.fft.rfft2(weight, s=shape)) ** 2, s=shape))
    # Zero lag sits at index n after the shift
    window = slice(n - max_lag_pix, n + max_lag_pix + 1)
    acf = acf[window, window] / np.round(pairs[window, window])
    return acf / acf[max_lag_pix, max_lag_pix]


def pixel_covariance(fwhm_major, fwhm_minor, pa_deg):
    """
    Covariance of an elliptical Gaussian in pixel coordinates (x West, y North).

    Parameters
    ----------
    fwhm_major, fwhm_minor : float
        FWHM along each axis, pixels.
    pa_deg : float
        Position angle of the major axis, degrees East of North.

    Returns
    -------
    ndarray, shape (2, 2)
        Covariance in pixels^2.
    """
    t = np.radians(pa_deg + 90.0)
    u_major, u_minor = np.array([np.cos(t), np.sin(t)]), np.array([-np.sin(t), np.cos(t)])
    return ((fwhm_major * FWHM_TO_SIGMA) ** 2 * np.outer(u_major, u_major)
            + (fwhm_minor * FWHM_TO_SIGMA) ** 2 * np.outer(u_minor, u_minor))


def gaussian_map(dx, dy, cov):
    """Unit-peak Gaussian exp(-1/2 d^T cov^-1 d) at pixel offsets (dx, dy), any matching shape."""
    inv = np.linalg.inv(cov)
    return np.exp(-0.5 * (inv[0, 0] * dx ** 2 + 2.0 * inv[0, 1] * dx * dy + inv[1, 1] * dy ** 2))


def fit_central_lobe(rho, beam):
    """
    Elliptical Gaussian fitted to the central lobe of an autocorrelation, starting from the beam.

    The lobe is the connected region above NOISE_CHECK_LOBE containing zero
    lag, so detached sidelobes stay out of the fit.

    Parameters
    ----------
    rho : ndarray, shape (2 L + 1, 2 L + 1)
        Correlation coefficient indexed [dy, dx], zero lag at the centre.
    beam : dict
        From make_beam.

    Returns
    -------
    fwhm : ndarray, shape (2,)
        FWHM in pixels, major and minor.
    pa_deg : float
        Position angle of the major axis, degrees East of North, in [-90, 90).
    """
    max_lag = rho.shape[0] // 2
    lags = np.arange(-max_lag, max_lag + 1)
    dx, dy = np.meshgrid(lags, lags)
    labels, _ = label(rho > NOISE_CHECK_LOBE)
    lobe = labels == labels[max_lag, max_lag]

    def model(coords, amplitude, fwhm_a, fwhm_b, pa):
        return amplitude * gaussian_map(coords[0], coords[1], pixel_covariance(abs(fwhm_a), abs(fwhm_b), pa))

    p0 = [1.0, beam['bmaj_pixels'], beam['bmin_pixels'], beam['bpa_deg']]
    (_, fwhm_a, fwhm_b, pa), _ = curve_fit(model, (dx[lobe], dy[lobe]), rho[lobe], p0=p0)
    # Major axis first, its angle in [-90, 90) as the beams are drawn
    fwhm_a, fwhm_b = abs(fwhm_a), abs(fwhm_b)
    if fwhm_b > fwhm_a:
        fwhm_a, fwhm_b, pa = fwhm_b, fwhm_a, pa + 90.0
    return np.array([fwhm_a, fwhm_b]), ((pa + 90.0) % 180.0) - 90.0


def central_field(image, size):
    """The central size x size pixels of a square image (all of it when smaller)."""
    size = min(size, image.shape[0])
    start = (image.shape[0] - size) // 2
    return image[start:start + size, start:start + size]


def beam_axis_cuts(maps, beam, pixel_scale):
    """
    Lag maps sampled along the beam's major and minor axes through zero lag, by bilinear interpolation.

    Parameters
    ----------
    maps : dict of str to ndarray, shape (2 L + 1, 2 L + 1)
        Correlation coefficients indexed [dy, dx], zero lag at the centre.
    beam : dict
        From make_beam.
    pixel_scale : float
        Arcsec per pixel.

    Returns
    -------
    dict
        For 'major' and 'minor': offset (2 L + 1,) along the axis in arcsec,
        beam, the beam's own correlation there, and each map sampled, under
        its name in maps.
    """
    max_lag = next(iter(maps.values())).shape[0] // 2
    steps = np.arange(-max_lag, max_lag + 1, dtype=float)
    t = np.radians(beam['bpa_deg'] + 90.0)
    cuts = {}
    for name, angle, sigma in (('major', t, beam['bmaj_sigma']), ('minor', t + 0.5 * np.pi, beam['bmin_sigma'])):
        rows, cols = max_lag + steps * np.sin(angle), max_lag + steps * np.cos(angle)
        cuts[name] = {'offset': steps * pixel_scale, 'beam': np.exp(-0.5 * (steps / sigma) ** 2),
                      **{key: map_coordinates(m, [rows, cols], order=1) for key, m in maps.items()}}
    return cuts


def noise_correlation_check(noise, beam, pixel_scale, max_lag_beams, keep_maps=False):
    """
    Autocorrelation of the centre of an epoch's noise field, fitted and compared with its beam.

    The autocorrelation of the central NOISE_CHECK_SIZE pixels is computed out
    to max_lag_beams BMAJ (at most a quarter of that field), and an elliptical Gaussian is fitted to its
    central lobe, the connected region above NOISE_CHECK_LOBE containing zero
    lag, starting from the beam.

    Parameters
    ----------
    noise : ndarray, shape (n, n)
        The epoch's noise field, before sources are added.
    beam : dict
        The epoch's beam, from make_beam.
    pixel_scale : float
        Arcsec per pixel.
    max_lag_beams : float
        Largest lag, in units of BMAJ.
    keep_maps : bool
        Also return the maps and beam-axis cuts that plot.simulation_noise_figure draws.

    Returns
    -------
    dict
        fwhm_pixels : ndarray, shape (2,)
            Fitted noise correlation FWHM, major and minor.
        pa_deg : float
            Its position angle, degrees East of North, in [-90, 90).
        ratio : ndarray, shape (2,)
            fwhm_pixels over the beam FWHM, major and minor; 1 when the
            autocorrelation is the beam.
        With keep_maps, also rho and beam_rho (2 L + 1, 2 L + 1), the
        measured map and the beam expectation; d_ra and d_dec, each lag's
        offset in arcsec; cuts, for 'major' and 'minor' the offsets in arcsec
        and rho measured and for the beam; pixel_scale.
    """
    field = central_field(noise, NOISE_CHECK_SIZE)
    max_lag = min(int(np.ceil(max_lag_beams * beam['bmaj_pixels'])), field.shape[0] // 4)
    rho = noise_autocorrelation(field, max_lag)
    fwhm, pa = fit_central_lobe(rho, beam)
    result = {'fwhm_pixels': fwhm, 'pa_deg': pa,
              'ratio': fwhm / np.array([beam['bmaj_pixels'], beam['bmin_pixels']])}

    if keep_maps:
        lags = np.arange(-max_lag, max_lag + 1)
        dx, dy = np.meshgrid(lags, lags)
        beam_cov = pixel_covariance(beam['bmaj_pixels'], beam['bmin_pixels'], beam['bpa_deg'])
        result.update(rho=rho, beam_rho=gaussian_map(dx, dy, beam_cov), d_ra=-dx * pixel_scale,
                      d_dec=dy * pixel_scale, cuts=beam_axis_cuts({'measured': rho}, beam, pixel_scale),
                      pixel_scale=pixel_scale)
    return result


def synthesise_noise(residual, image_size, sigma, rng):
    """
    Stationary Gaussian noise with a noise box's correlation, by filtering white noise with its power spectrum.

    The spectrum is the squared Fourier transform of the box itself,
    zero-padded to at least twice its side so it holds no wrap-around. It
    cannot be negative, so it needs no clipping or taper, and the output has
    the box's sample autocorrelation at every lag. The field is scaled by the
    variance the filter implies, not by its own std, so the real rms scatter
    of a small field is kept.

    Parameters
    ----------
    residual : ndarray, shape (n, n)
        The box less its mean, zero at flagged pixels, from measure_region.
    image_size : int
        Pixels per side of the output.
    sigma : float
        Standard deviation of the noise process.
    rng : numpy.random.Generator

    Returns
    -------
    ndarray, shape (image_size, image_size)
    """
    side = max(2 * residual.shape[0], image_size)
    shape = (side, side)
    power = np.abs(np.fft.rfft2(residual, s=shape)) ** 2
    variance = np.fft.irfft2(power, s=shape)[0, 0]   # Zero lag of the autocovariance this filter gives white noise
    noise = np.fft.irfft2(np.fft.rfft2(rng.standard_normal(shape)) * np.sqrt(power), s=shape)
    return noise[:image_size, :image_size] * sigma / np.sqrt(variance)


class Stopwatch:
    """Wall time per named stage, accumulated: lap(name) charges the time since the last lap to name."""

    def __init__(self):
        self.seconds, self.last = {}, time.perf_counter()

    def lap(self, name):
        now = time.perf_counter()
        self.seconds[name] = self.seconds.get(name, 0.0) + now - self.last
        self.last = now

    def line(self):
        return f"{sum(self.seconds.values()):.1f} s: " + ", ".join(f"{k} {v:.1f}" for k, v in self.seconds.items())


def synthesise_from_correlation(rho, image_size, sigma, rng):
    """
    Stationary Gaussian noise with a measured correlation coefficient, by filtering white noise.

    The power spectrum is the Fourier transform of rho, tapered to zero at its largest lag by a radial cos^2 so
    its truncation rings little; the few negative values left are clipped. The field is scaled by the variance
    the filter implies, as synthesise_noise does.

    Parameters
    ----------
    rho : ndarray, shape (2 L + 1, 2 L + 1)
        Correlation coefficient, zero lag at the centre.
    image_size : int
    sigma : float
        Standard deviation of the noise process.
    rng : numpy.random.Generator

    Returns
    -------
    ndarray, shape (image_size, image_size)
    """
    lag = rho.shape[0] // 2
    side = image_size + 2 * lag
    dy, dx = np.mgrid[-lag:lag + 1, -lag:lag + 1]
    taper = np.cos(0.5 * np.pi * np.minimum(np.hypot(dx, dy) / (lag + 1), 1.0)) ** 2
    covariance = np.zeros((side, side))
    covariance[dy % side, dx % side] = rho * taper                  # zero lag at the origin, negative lags wrapped
    power = np.clip(np.fft.rfft2(covariance).real, 0.0, None)
    variance = np.fft.irfft2(power, s=covariance.shape)[0, 0]
    noise = np.fft.irfft2(np.fft.rfft2(rng.standard_normal(covariance.shape)) * np.sqrt(power), s=covariance.shape)
    return noise[:image_size, :image_size] * sigma / np.sqrt(variance)


def reference_noise_check(noise, reference):
    """
    Closure test of synthesised noise: its central autocorrelation fitted against the reference image's.

    Parameters
    ----------
    noise : ndarray, shape (n, n)
        The synthesised noise field, before sources are added.
    reference : dict
        From read_references.

    Returns
    -------
    dict
        fwhm_pixels : ndarray, shape (2,)
            Fitted correlation FWHM of the synthesised noise, major and minor.
        pa_deg : float
            Its position angle, degrees East of North.
        ratio : ndarray, shape (2,)
            fwhm_pixels over the reference image's correlation FWHM; 1 when
            the synthesis reproduces it.
        rho : ndarray, shape (2 L + 1, 2 L + 1)
            The synthesised noise's correlation coefficient.
    """
    field = central_field(noise, NOISE_CHECK_SIZE)
    rho = noise_autocorrelation(field, reference['rho'].shape[0] // 2)
    fwhm, pa = fit_central_lobe(rho, reference['beam'])
    return {'fwhm_pixels': fwhm, 'pa_deg': pa, 'ratio': fwhm / reference['correlation_fwhm_pixels'], 'rho': rho}


def noise_scale_map(rng, image_size, amplitude, fwhm_pixels):
    """
    Smooth map of the noise level, s = exp(amplitude f), scaled so mean(s^2) = 1.

    f is white noise convolved (periodically, by FFT) with a circular Gaussian
    of FWHM fwhm_pixels / sqrt(2), so its autocorrelation has FWHM
    fwhm_pixels, then normalised to zero mean and unit variance. The scaling
    keeps the image rms equal to that of the noise it multiplies.

    Parameters
    ----------
    rng : numpy.random.Generator
    image_size : int
        Pixels per side.
    amplitude : float
        Standard deviation of ln s about its mean.
    fwhm_pixels : float
        Correlation FWHM of f, pixels.

    Returns
    -------
    ndarray, shape (image_size, image_size)
    """
    sigma = fwhm_pixels * FWHM_TO_SIGMA / np.sqrt(2.0)
    ky, kx = np.fft.fftfreq(image_size)[:, np.newaxis], np.fft.rfftfreq(image_size)[np.newaxis, :]
    # Fourier transform of a unit-area Gaussian kernel of that sigma
    transfer = np.exp(-2.0 * np.pi ** 2 * sigma ** 2 * (kx ** 2 + ky ** 2))
    field = np.fft.irfft2(np.fft.rfft2(rng.standard_normal((image_size, image_size))) * transfer,
                          s=(image_size, image_size))
    scale = np.exp(amplitude * (field - field.mean()) / field.std())
    return scale / np.sqrt(np.mean(scale ** 2))


def render_sources(x, y, amplitudes, beam, image_size):
    """Image of beam-shaped point sources at pixel positions (x, y)."""
    table = QTable({'amplitude': amplitudes, 'x_mean': x, 'y_mean': y,
                    'x_stddev': np.full(len(x), beam['bmaj_sigma']),
                    'y_stddev': np.full(len(x), beam['bmin_sigma']),
                    'theta': np.full(len(x), np.radians(beam['bpa_deg'] + 90))})
    return make_model_image((image_size, image_size), Gaussian2D(), table, x_name='x_mean', y_name='y_mean')


# ============================================================================
# EXTENDED SOURCES
# ============================================================================

def draw_extended_sources(rng, n_sources, image_size, bmaj_pixels):
    """
    Intrinsic components of extended sources, each a chain of overlapping elliptical Gaussians.

    A chain of EXTENDED_COMPONENTS Gaussians starts in a random direction that
    turns by EXTENDED_BEND per step. Each component's major axis follows the
    chain direction within EXTENDED_PA_SCATTER, and neighbours are separated
    by EXTENDED_STEP times the sum of their major FWHMs, so they overlap.
    Each chain is placed at random, wholly inside EDGE_BUFFER of the edge.

    Parameters
    ----------
    rng : numpy.random.Generator
    n_sources : int
        Number of extended sources.
    image_size : int
        Pixels per side.
    bmaj_pixels : float
        BMAJ the component sizes are scaled to (the median over epochs), pixels.

    Returns
    -------
    dict
        Per component, arrays of shape (n_components,): source_id, x, y
        (0-based pixels, before any epoch translation), fwhm_major,
        fwhm_minor (intrinsic, pixels), pa_deg (East of North) and snr (peak
        SNR in an image at the median beam).
    """
    keys = ('source_id', 'x', 'y', 'fwhm_major', 'fwhm_minor', 'pa_deg', 'snr')
    columns = {key: [] for key in keys}
    for i in range(n_sources):
        n = int(rng.integers(EXTENDED_COMPONENTS[0], EXTENDED_COMPONENTS[1] + 1))
        major = rng.uniform(*EXTENDED_SIZE, n) * bmaj_pixels
        minor = rng.uniform(EXTENDED_SIZE[0] * bmaj_pixels, major)
        direction = rng.uniform(-180.0, 180.0) + np.concatenate([[0.0], np.cumsum(rng.normal(0.0, EXTENDED_BEND,
                                                                                              n - 1))])
        # Each step runs along the direction of the component it reaches; pixel x increases to the West
        step = rng.uniform(*EXTENDED_STEP, n - 1) * (major[:-1] + major[1:])
        angle = np.radians(direction[1:])
        x = np.concatenate([[0.0], np.cumsum(-step * np.sin(angle))])
        y = np.concatenate([[0.0], np.cumsum(step * np.cos(angle))])

        # Centred on the component mean, then placed so every component's half-maximum ellipse stays inside
        x, y = x - x.mean(), y - y.mean()
        reach = np.max(np.hypot(x, y) + major)
        low, high = EDGE_BUFFER + reach, image_size - EDGE_BUFFER - reach
        if low >= high:
            raise ValueError(f"Extended source {i} reaches {reach:.0f} px from its centre, too far for a "
                             f"{image_size} px image; use a larger -s or fewer components")
        x0, y0 = rng.uniform(low, high, 2)

        pa = ((direction + rng.normal(0.0, EXTENDED_PA_SCATTER, n) + 90.0) % 180.0) - 90.0
        snr = np.exp(rng.uniform(np.log(EXTENDED_SNR[0]), np.log(EXTENDED_SNR[1]), n))
        for key, value in zip(keys, (np.full(n, i), x + x0, y + y0, major, minor, pa, snr)):
            columns[key].append(value)
    if not n_sources:
        return {key: np.array([]) for key in keys}
    return {key: np.concatenate(value) for key, value in columns.items()}


def extended_image(components, beam, median_beam, rms, shift, image_size):
    """
    Image of the extended source components in one epoch, convolved with its beam.

    Each component's intrinsic covariance plus the beam's gives its image
    shape. Its integrated flux density is fixed by its peak SNR at the
    median beam, so its peak in Jy/beam scales as sqrt(det C_beam / det C)
    from epoch to epoch.

    Parameters
    ----------
    components : dict
        From draw_extended_sources.
    beam, median_beam : dict
        This epoch's beam and the median beam, from make_beam.
    rms : float
        Noise of an image at the median beam, which sets the flux densities.
    shift : tuple of 2 float
        Pixel shift (dx, dy) of the epoch translation.
    image_size : int

    Returns
    -------
    ndarray, shape (image_size, image_size)
    """
    if not len(components['x']):
        return np.zeros((image_size, image_size))
    beam_cov = pixel_covariance(beam['bmaj_pixels'], beam['bmin_pixels'], beam['bpa_deg'])
    median_cov = pixel_covariance(median_beam['bmaj_pixels'], median_beam['bmin_pixels'], median_beam['bpa_deg'])
    rows = []
    for major, minor, pa, snr in zip(components['fwhm_major'], components['fwhm_minor'], components['pa_deg'],
                                     components['snr']):
        intrinsic = pixel_covariance(major, minor, pa)
        cov = intrinsic + beam_cov
        # Peak at the median beam is snr rms; the integrated flux density, peak times area over beam area, is kept
        peak = snr * rms * np.sqrt(np.linalg.det(intrinsic + median_cov) * np.linalg.det(beam_cov)
                                   / (np.linalg.det(median_cov) * np.linalg.det(cov)))
        values, vectors = np.linalg.eigh(cov)
        rows.append((peak, np.sqrt(values[1]), np.sqrt(values[0]), np.arctan2(vectors[1, 1], vectors[0, 1])))
    peak, x_stddev, y_stddev, theta = (np.array(v) for v in zip(*rows))
    table = QTable({'amplitude': peak, 'x_mean': components['x'] + shift[0], 'y_mean': components['y'] + shift[1],
                    'x_stddev': x_stddev, 'y_stddev': y_stddev, 'theta': theta})
    return make_model_image((image_size, image_size), Gaussian2D(), table, x_name='x_mean', y_name='y_mean')


def write_extended_sources(output_dir, components, centre, image_size, pixel_scale):
    """Extended source components to true_extended_sources.csv and their half-maximum ellipses to a DS9 file."""
    ra, dec = pixels_to_radec(components['x'], components['y'], centre, image_size, pixel_scale)
    with open(output_dir / 'true_extended_sources.csv', 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['source_id', 'component', 'ra_deg', 'dec_deg', 'x_pixels', 'y_pixels',
                         'fwhm_major_pixels', 'fwhm_minor_pixels', 'pa_deg', 'peak_snr_median_beam'])
        ids = components['source_id'].astype(int)
        for k in range(len(ids)):
            component = int(np.sum(ids[:k] == ids[k]))
            writer.writerow([ids[k], component] + [f"{v:.17g}" for v in (
                ra[k], dec[k], components['x'][k], components['y'][k], components['fwhm_major'][k],
                components['fwhm_minor'][k], components['pa_deg'][k], components['snr'][k])])

    style = 'dashlist=8 3 font="helvetica 10 normal roman" select=1 highlite=1 dash=0 fixed=0 edit=1 move=1'
    with open(output_dir / 'true_extended_sources_pixels.reg', 'w') as f:
        f.write(f"# Region file format: DS9 version 4.1\nglobal color=cyan width=2 {style}\nimage\n")
        # DS9 ellipse: semi-axes, then the major axis angle counter-clockwise from +x, which is PA + 90
        for k in range(len(components['x'])):
            f.write(f"ellipse({components['x'][k] + 1:.6f},{components['y'][k] + 1:.6f},"
                    f"{components['fwhm_major'][k] / 2:.6f},{components['fwhm_minor'][k] / 2:.6f},"
                    f"{components['pa_deg'][k] + 90.0:.4f}) # text={{E{int(components['source_id'][k])}}}\n")
    msg(f"Extended sources saved to {output_dir / 'true_extended_sources.csv'} (with DS9 regions)")


# ============================================================================
# REFERENCE IMAGES
# ============================================================================

def parse_region(text):
    """
    Reference region from --reference-region: a centre and a box side length in pixels.

    The centre is either sky coordinates, right ascension and declination
    colon separated (hh:mm:ss.s dd:mm:ss.s, as utils.parse_phase_center
    reads them), or 0-based pixel x and y. The three values are separated by
    spaces or commas, e.g. "17:27:43.3 -16:12:04 400" or "2048 1800 400".

    Parameters
    ----------
    text : str

    Returns
    -------
    dict
        text, sky (SkyCoord or None), pixel ((x, y) float or None) and size (int).
    """
    tokens = text.replace(',', ' ').split()
    if len(tokens) != 3:
        raise ValueError(f"'{text}' has {len(tokens)} values; give a centre (RA Dec as hh:mm:ss dd:mm:ss, or "
                         f"pixel x y) and a box size in pixels")
    size = int(tokens[2])
    if size < 16:
        raise ValueError(f"Reference region box of {size} px is too small to measure an autocorrelation")
    if ':' in tokens[0] or ':' in tokens[1]:
        return {'text': text, 'sky': parse_phase_center(f'{tokens[0]} {tokens[1]}'), 'pixel': None, 'size': size}
    return {'text': text, 'sky': None, 'pixel': (float(tokens[0]), float(tokens[1])), 'size': size}


def reference_field(image, header, region, path):
    """
    The square region of a reference image whose noise is measured.

    Parameters
    ----------
    image : ndarray, shape (n, n)
    header : astropy.io.fits.Header
        The image's header, for its WCS when the region is given on the sky.
    region : dict
        From parse_region.
    path : str
        The image, named in errors.

    Returns
    -------
    field : ndarray, shape (size, size)
    centre : tuple of 2 int
        Region centre (x, y), 0-based pixels.
    """
    n, size = image.shape[0], region['size']
    if region['sky'] is not None:
        # astropy notes header fixes such as MJD-OBS set from DATE-OBS; they do not affect the celestial axes
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', FITSFixedWarning)
            wcs = WCS(header).celestial
        x, y = wcs.world_to_pixel(region['sky'])
        centre = (int(round(float(x))), int(round(float(y))))
    else:
        centre = tuple(int(round(v)) for v in region['pixel'])
    x0, y0 = centre[0] - size // 2, centre[1] - size // 2
    if x0 < 0 or y0 < 0 or x0 + size > n or y0 + size > n:
        raise ValueError(f"Reference region of {size} px centred on (x, y) = {centre} extends beyond the {n} x {n} "
                         f"px image {path}")
    return image[y0:y0 + size, x0:x0 + size], centre


def measure_region(path, header, beam, region, max_lag_beams):
    """
    Noise of a reference image's region: source mask, then the rms, autocorrelation and residual of the rest.

    The robust sigma is 1.4826 MAD of the region's finite pixels; pixels
    beyond SOURCE_LEVEL times it are counted and masked as sources and the
    mask grown by one BMAJ; the rms is that of the remaining pixels, whose
    autocorrelation is measured out to max_lag_beams BMAJ, capped at a
    quarter of the region's side.

    Parameters
    ----------
    path : str
        FITS image.
    header : astropy.io.fits.Header
        Its header.
    beam : dict
        Its beam, from make_beam.
    region : dict
        From parse_region.
    max_lag_beams : float
        Largest lag, in units of BMAJ.

    Returns
    -------
    dict
        field (size, size), centre ((x, y), 0-based pixels), finite and
        used (bool (size, size), finite pixels and those left after masking),
        median, sigma (robust) and rms (of the used pixels, image units),
        n_excess (pixels beyond SOURCE_LEVEL sigma), peak (largest
        |pixel - median| / sigma), rho (2 L + 1, 2 L + 1) and residual
        (size, size, for synthesise_noise).
    """
    try:
        from .stacking import get_image
    except ImportError:
        from stacking import get_image

    field, centre = reference_field(get_image(path).astype(np.float64), header, region, path)
    finite = np.isfinite(field)
    if not finite.any():
        raise ValueError(f"The reference region centred on (x, y) = {centre} of {path} is entirely blanked")
    median = np.median(field[finite])
    sigma = MAD_TO_SIGMA * np.median(np.abs(field[finite] - median))
    # Sources masked, with a margin of one beam, so they enter neither the rms nor the autocorrelation
    radius = int(np.ceil(beam['bmaj_pixels']))
    disk = np.hypot(*np.mgrid[-radius:radius + 1, -radius:radius + 1]) <= radius
    excess = finite & (np.abs(field - median) > SOURCE_LEVEL * sigma)
    sources = binary_dilation(excess, structure=disk)
    used = finite & ~sources
    max_lag = min(int(np.ceil(max_lag_beams * beam['bmaj_pixels'])), field.shape[0] // 4)
    rho = noise_autocorrelation(np.where(finite, field, 0.0), max_lag, used)
    residual = np.where(used, field - field[used].mean(), 0.0).astype(np.float32)
    return {'field': field, 'centre': centre, 'finite': finite, 'used': used, 'median': median,
            'sigma': float(sigma), 'rms': float(np.std(field[used])), 'n_excess': int(excess.sum()),
            'peak': float(np.max(np.abs(field[finite] - median)) / sigma), 'rho': rho, 'residual': residual}


def measure_radius(path, max_lag_beams, radius_deg=None):
    """
    Noise of a reference image as the source finder measures it: finder.measure_noise, emission masked, within
    radius_deg of the centre (None: the primary beam's half-power radius), on the image cut to that circle plus
    one rms box of margin.

    Returns
    -------
    dict
        rms (median of the rms map within the radius, image units), masked (fraction of the pixels within the
        radius masked as emission or blank), rho ((2 L + 1, 2 L + 1), L = max_lag_beams BMAJ, capped at the
        correlation's own reach) and radius_deg.
    """
    image, beam, pixel_scale, frequency_hz, _ = read_image(path)
    # Only the circle is measured: cut the image to it, centred on the image centre, with one rms box of margin
    # so the rms map at its edge sees the same pixels as in the whole image
    radius = (primary_beam_radius(frequency_hz) if radius_deg is None else radius_deg) * 3600.0 / pixel_scale
    beam_area = np.pi * beam[0] * beam[1] / (4.0 * np.log(2.0))
    half = int(np.ceil(radius + np.sqrt(FINDER_DEFAULTS['box_beams'] * beam_area)))
    ny, nx = image.shape
    half = min(half, ny // 2, nx // 2)
    image = image[ny // 2 - half:ny // 2 + half, nx // 2 - half:nx // 2 + half]
    noise = measure_noise(image, beam, pixel_scale, frequency_hz, radius_deg=radius_deg)
    centre = noise['acf'].shape[0] // 2
    lag = min(int(np.ceil(max_lag_beams * beam[0])), centre)
    return {'rms': float(np.median(noise['sigma'][noise['inside']])),
            'masked': float(1.0 - noise['used'].sum() / noise['inside'].sum()),
            'rho': noise['acf'][centre - lag:centre + lag + 1, centre - lag:centre + lag + 1],
            'radius_deg': noise['radius_deg']}


def reference_noise_figure_data(reference, check, region, pixel_scale, max_lag_beams):
    """
    Numbers for plot.reference_noise_epoch_figure: one reference image's autocorrelations and, with a noise box,
    its map.

    The box is measured again here, so no image is held between epochs.

    Parameters
    ----------
    reference : dict
        From read_references.
    check : dict
        From reference_noise_check, for the synthesised noise.
    region : dict or None
        From parse_region; None when the noise was measured within a radius (no map).
    pixel_scale : float
        Arcsec per pixel.
    max_lag_beams : float
        Largest lag, in units of BMAJ.

    Returns
    -------
    dict
        significance (size, size), (pixel - median) / sigma, NaN where blanked, or None without a box;
        masked (size, size) bool, pixels masked as sources; region_ra,
        region_dec (size,) pixel offsets from the region centre in arcsec and
        region_extent for imshow (right ascension increasing to the left);
        beam_arcsec (BMAJ, BMIN, BPA); rms_ujy, the rms of the region's
        unmasked pixels in microJy per beam; rho, rho_synthesised and beam_rho
        (2 L + 1, 2 L + 1); d_ra, d_dec (2 L + 1, 2 L + 1) lag offsets in
        arcsec; lag_extent; cuts from beam_axis_cuts with 'reference' and
        'synthesised'; name, the image's file name.
    """
    beam = reference['beam']
    half = 0.5 * pixel_scale
    max_lag = reference['rho'].shape[0] // 2
    lags = np.arange(-max_lag, max_lag + 1)
    dx, dy = np.meshgrid(lags, lags)
    reach = max_lag * pixel_scale + half
    cov = pixel_covariance(beam['bmaj_pixels'], beam['bmin_pixels'], beam['bpa_deg'])
    data = {
        'significance': None,
        'beam_arcsec': (beam['bmaj_pixels'] * pixel_scale, beam['bmin_pixels'] * pixel_scale, beam['bpa_deg']),
        # Reference images are in Jy per beam
        'rms_ujy': reference['sigma'] * 1e6,
        'rho': reference['rho'], 'rho_synthesised': check['rho'], 'beam_rho': gaussian_map(dx, dy, cov),
        'd_ra': -dx * pixel_scale, 'd_dec': dy * pixel_scale, 'lag_extent': [reach, -reach, -reach, reach],
        'cuts': beam_axis_cuts({'reference': reference['rho'], 'synthesised': check['rho']}, beam, pixel_scale),
        'name': Path(reference['path']).stem,
    }
    if region is None:
        return data

    # A noise box: its map, measured again here so no image is held between epochs
    measured = measure_region(reference['path'], fits.getheader(reference['path']), beam, region, max_lag_beams)
    n = measured['field'].shape[0]
    offsets = (np.arange(n) - 0.5 * (n - 1)) * pixel_scale
    data.update({
        'significance': np.where(measured['finite'], (measured['field'] - measured['median']) / measured['sigma'],
                                 np.nan),
        'masked': measured['finite'] & ~measured['used'],
        # Pixel x increases to the West, so right ascension offsets run opposite to it
        'region_ra': -offsets, 'region_dec': offsets,
        'region_extent': [offsets[-1] + half, offsets[0] - half, offsets[0] - half, offsets[-1] + half],
    })
    return data


def reference_paths(entries):
    """
    FITS images named by --reference: files as given, and the *.fits files of any directory.

    Stacked deep images (*_stacked.fits, as stacking.py writes them) are
    skipped wherever they appear, given directly, by a wildcard or in a
    directory, since they are not epochs; each one skipped is logged.

    Parameters
    ----------
    entries : list of str
        Files and directories.

    Returns
    -------
    list of str
        Image paths, sorted.
    """
    paths = []
    for entry in map(Path, entries):
        if entry.is_dir():
            found = sorted(entry.glob('*.fits'))
            if not found:
                raise FileNotFoundError(f"No FITS images found in {entry}")
            msg(f"Found {len(found)} FITS images in {entry}")
            paths.extend(found)
        elif entry.is_file():
            paths.append(entry)
        else:
            raise FileNotFoundError(f"Reference image or directory {entry} does not exist")

    paths = sorted(set(str(p) for p in paths))
    stacked = [p for p in paths if p.endswith('_stacked.fits')]
    for path in stacked:
        msg(f"Skipping stacked image {Path(path).name}: it is not an epoch")
    paths = [p for p in paths if p not in stacked]
    if not paths:
        raise FileNotFoundError("No reference images left after skipping stacked images")
    return paths


def measure_reference(path, region, max_lag_beams, radius_deg, log):
    """
    One reference image: its header checks, beam and properties, and its noise (measure_radius, or measure_region
    in a box), with its autocorrelation's central lobe fitted. Lines go to log. Returns read_references' record.
    """
    measuring = time.perf_counter()
    header = fits.getheader(path)
    size, pixel_scale = header['NAXIS1'], abs(header['CDELT1']) * 3600.0
    if header['NAXIS2'] != size or not np.isclose(abs(header['CDELT2']) * 3600.0, pixel_scale, rtol=1e-6):
        raise ValueError(f"{path} is {header['NAXIS1']} x {header['NAXIS2']} px of "
                         f"{abs(header['CDELT1']) * 3600:.4f} x {abs(header['CDELT2']) * 3600:.4f} arcsec; "
                         f"reference images must be square with square pixels")
    beam = make_beam(header['BMAJ'] * 3600.0 / pixel_scale, header['BMIN'] * 3600.0 / pixel_scale,
                     float(header['BPA']))

    if region is None:
        measured = measure_radius(path, max_lag_beams, radius_deg)
        measured.update({'centre': None, 'residual': None})
        log(f"{Path(path).name}: rms {measured['rms'] * 1e6:.1f} uJy/beam within {measured['radius_deg']:.3f} deg, "
            f"{measured['masked'] * 100:.1f}% masked as emission, {time.perf_counter() - measuring:.1f} s")
    else:
        measured = measure_region(path, header, beam, region, max_lag_beams)
        measured['masked'] = float(1.0 - measured['used'].mean())
        log(f"{Path(path).name}: rms {measured['rms'] * 1e6:.1f} uJy/beam in the box, "
            f"{time.perf_counter() - measuring:.1f} s")
    fwhm, _ = fit_central_lobe(measured['rho'], beam)
    lag = measured['rho'].shape[0] // 2
    if lag < np.ceil(max_lag_beams * beam['bmaj_pixels']):
        log(f"{Path(path).name}: autocorrelation lags capped at {lag} px ({lag / beam['bmaj_pixels']:.1f} BMAJ)"
            + (f", a quarter of the {region['size']} px noise region" if region else ""))
    if region is not None and measured['n_excess']:
        log(f"WARNING: {Path(path).name} has {measured['n_excess']} px beyond {SOURCE_LEVEL:g} sigma in the noise "
            f"region centred on (x, y) = {measured['centre']} (largest {measured['peak']:.1f} sigma)")
        log("they are masked with a margin of one BMAJ, but a source-free region is better")

    # Right ascension wrapped to [0, 360): some headers store it as a negative angle
    return {'path': path, 'image_size': size, 'pixel_scale': pixel_scale,
            'centre': (float(header['CRVAL1']) % 360.0, float(header['CRVAL2'])),
            'frequency_hz': float(header['CRVAL3']), 'date_obs': Time(header['DATE-OBS']).isot,
            'beam': beam, 'region_centre': measured['centre'], 'sigma': measured['rms'],
            'radius_deg': measured.get('radius_deg'), 'masked': measured['masked'],
            'rho': measured['rho'], 'residual': measured['residual'],
            'correlation_fwhm_pixels': fwhm}


def _reference_task(path, region, max_lag_beams, radius_deg):
    """measure_reference in a worker: its record, its log lines and the worker's peak memory (GB, Linux kB)."""
    lines = []
    record = measure_reference(path, region, max_lag_beams, radius_deg, lines.append)
    return record, lines, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2


def read_references(paths, region, max_lag_beams, radius_deg=None, debug=False):
    """
    Geometry, beam and noise of each real image that reference mode reproduces, in time order.

    Only the most common frequency band is kept (stacking.select_single_band,
    which logs the bands found), and every image kept and left out is listed.
    Every kept image must be square with one size, one pixel scale and one
    phase centre. The images are measured in spawned workers: the first alone,
    for its peak memory, then as many at once as cores and usable memory
    (MEMORY_FRACTION) / (MEMORY_HEADROOM x that peak) allow. The noise of each
    is measured within radius_deg of its
    centre as the source finder measures it (measure_radius), or, given a
    region (parse_region), in that box with measure_region, where a warning
    names every image with pixels beyond SOURCE_LEVEL sigma, which are masked
    but mean the box is not free of sources. Its autocorrelation is fitted.

    Parameters
    ----------
    paths : list of str
        FITS images and directories of them (reference_paths).
    region : dict or None
        From parse_region; None measures within radius_deg instead.
    max_lag_beams : float
        Largest lag of the autocorrelation, in units of BMAJ.
    radius_deg : float or None
        Without a region: the radius, None for the primary beam's half-power radius.
    debug : bool
        Keep only the first image kept (--debug).

    Returns
    -------
    list of dict
        path, image_size, pixel_scale (arcsec), centre (RA, Dec in deg),
        frequency_hz, date_obs (ISO), beam (from make_beam, in pixels),
        region_centre ((x, y), 0-based pixels, None within a radius), radius_deg
        (None with a box), sigma (rms, image units), masked (fraction of the
        region masked), rho ((2 L + 1, 2 L + 1) correlation coefficient),
        residual (a box's, for synthesise_noise; None within a radius) and
        correlation_fwhm_pixels ((2,) fitted FWHM, major and minor).
    """
    try:
        from .stacking import select_single_band
    except ImportError:
        from stacking import select_single_band

    paths = reference_paths(paths)
    kept = select_single_band(paths)
    msg(f"Reference mode uses only the most common frequency band: {len(kept)} of {len(paths)} images kept")
    if debug:
        kept = kept[:1]
        msg(f"--debug: only {Path(kept[0]).name}")
    for path in paths:
        frequency = fits.getheader(path).get('CRVAL3', 0.0) / 1e9
        msg(f"  {'kept    ' if path in kept else 'left out'} {Path(path).name} ({frequency:.3f} GHz)")

    references, start = [], time.perf_counter()
    resources = get_system_resources(MEMORY_FRACTION)
    cores = resources['optimal_processes_cpu']
    os.environ['OMP_NUM_THREADS'] = '1'   # inherited by spawned workers before they import numpy

    def run(paths_now, n_workers):
        peak = 0.0
        with ProcessPoolExecutor(n_workers, mp_context=multiprocessing.get_context('spawn')) as pool:
            futures = [pool.submit(_reference_task, path, region, max_lag_beams, radius_deg) for path in paths_now]
            for future in as_completed(futures):
                record, lines, peak_gb = future.result()
                for line in lines:
                    msg(line)
                references.append(record)
                peak = max(peak, peak_gb)
        return peak

    # The first image alone, to measure its peak memory; then the rest as many at once as cores and usable memory
    # / (MEMORY_HEADROOM x that peak) allow
    peak = run(kept[:1], 1)
    if len(kept) > 1:
        n_workers = max(1, min(cores, int(resources['usable_memory_gb'] / (MEMORY_HEADROOM * peak)), len(kept) - 1))
        msg(f"Remaining {len(kept) - 1} reference images on {n_workers} process(es): "
            f"{resources['usable_memory_gb']:.1f} GB usable, {peak:.2f} GB per image")
        run(kept[1:], n_workers)
    references.sort(key=lambda r: Time(r['date_obs']).mjd)
    msg(f"Reference noise measured in {time.perf_counter() - start:.1f} s ({len(references)} images)")

    first = references[0]
    for r in references[1:]:
        if r['image_size'] != first['image_size'] or not np.isclose(r['pixel_scale'], first['pixel_scale'],
                                                                    rtol=1e-6):
            raise ValueError(f"{r['path']} is {r['image_size']} px of {r['pixel_scale']:.4f} arcsec but "
                             f"{first['path']} is {first['image_size']} px of {first['pixel_scale']:.4f} arcsec; "
                             f"reference images must share size and pixel scale")
        offset = SkyCoord(*r['centre'], unit='deg').separation(SkyCoord(*first['centre'], unit='deg')).arcsec
        if offset > first['pixel_scale']:
            raise ValueError(f"{r['path']} is centred {offset:.2f} arcsec from {first['path']}; reference images "
                             f"must share one phase centre")
    msg(f"Reference images: {len(references)} at {np.median([r['frequency_hz'] for r in references]) / 1e9:.3f} GHz "
        f"from {references[0]['date_obs']} to {references[-1]['date_obs']}, {first['image_size']} x "
        f"{first['image_size']} px of {first['pixel_scale']:.3f}\", phase centre RA {first['centre'][0]:.5f}, "
        f"Dec {first['centre'][1]:.5f} deg")
    if region is None:
        msg(f"Noise measured as the source finder does: emission masked, within {first['radius_deg']:.3f} deg of the "
            f"image centre" + (" (the primary beam's half-power radius)" if radius_deg is None else ""))
    else:
        msg(f"Noise measured in a {region['size']} px box centred on "
            f"{' '.join(region['text'].replace(',', ' ').split()[:2])} (x, y = {first['region_centre']} in the first "
            f"image)")
    return references


# ============================================================================
# TRUTH FILES
# ============================================================================

def save_truth(output_dir, params, epochs):
    """
    Injected parameters and per-epoch truth to expected_values.json and per_epoch_offsets.csv.

    The epoch translations are RA and Dec in arcsec, in epoch order;
    later pipeline steps drop rows for any epoch they drop.
    """
    truth = {'simulation_parameters': params, 'pointing_center': params['pointing_center'], 'epoch_data': epochs}
    with open(output_dir / SIMULATION_TRUTH_FILE, 'w') as f:
        json.dump(truth, f, indent=2, default=float)
    with open(output_dir / 'per_epoch_offsets.csv', 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['epoch_index', 'global_ra_offset_arcsec', 'global_dec_offset_arcsec', 'flux_scale'])
        for e in epochs:
            writer.writerow([e['epoch_index'], e['global_x_offset_arcsec'], e['global_y_offset_arcsec'],
                             e['flux_scale']])
    msg(f"Truth saved to {output_dir / SIMULATION_TRUTH_FILE} and {output_dir / 'per_epoch_offsets.csv'}")


# ============================================================================
# SIMULATION
# ============================================================================

def run_simulation(args):
    """Simulate every epoch of one field and write the images and truth files."""
    # Independent streams, so a draw made by one mode alone never shifts the field, beams or rms of another
    rngs = dict(zip(RANDOM_STREAMS, (np.random.default_rng(s)
                                     for s in np.random.SeedSequence(args.seed).spawn(len(RANDOM_STREAMS)))))
    settings = MODES[args.mode]
    output_dir = Path(args.output_dir or settings['output_dir'])
    output_dir.mkdir(exist_ok=True)
    # Catalogue mode injects every error as flat mode does, on the same unit-rms SNR scale.
    catalogue = args.mode == 'catalogue'
    flat = args.mode in ('flat', 'catalogue')
    reference = args.mode == 'reference'
    A = args.a_parameter if flat else 0.0
    title(f"AstKAT simulation, {args.mode} mode")

    # Reference mode takes the number of epochs and the pixel scale from the images; every mode takes the size
    # from -s, so a given seed puts the true sources at the same pixels.
    references = (read_references(args.reference, args.reference_region, args.max_lag, args.noise_radius,
                                  args.debug) if reference else None)
    n_images = len(references) if reference else args.n_images
    n_total = n_images + args.n_bad_freq_epochs
    image_size = args.image_size
    pixel_scale = references[0]['pixel_scale'] if reference else PIXEL_SCALE
    if reference:
        # The closure check needs four times the lag range
        needed = max(4 * (r['rho'].shape[0] // 2) + 1 for r in references)
        if image_size < needed:
            raise ValueError(f"-s {image_size} is too small for the reference noise autocorrelation, measured out to "
                             f"{(needed - 1) // 4} px; use -s {needed} or more")
    msg(f"{n_images} epochs (+{args.n_bad_freq_epochs} at a wrong frequency), {args.n_sources} sources, "
        f"{image_size} x {image_size} pixels of {pixel_scale:.3f}\"" +
        ("; dates, frequencies and beams of the reference images" if reference
         else f", one epoch every {args.cadence_days} days"))
    msg(f"Injected errors: A = {A} beam sigma at SNR 1"
        + (f", beta = {args.beta}, SNR_b = {args.snr_break}, gamma = {args.snr_gamma}" if flat else "")
        + f", B = {args.b_parameter}" + ("\" per axis" if args.b_absolute else " beam sigma")
        + ("" if flat else "; the SNR-dependent error comes from the source finder's fitting"))
    if flat:
        msg(f"Peak noise k = {args.peak_noise} rms; "
            f"outlier fraction {args.outlier_fraction} at {args.outlier_scale}x the width"
            + (f"; detection at peak >= {CATALOGUE_DETECTION_SNR:g} rms" if catalogue else ""))

    msg(f"Flux scale: each epoch's image times 1 + g_e, g_e normal with sigma f_sys = {args.flux_sys}; "
        f"each source's peak times 1 + f_frac N(0, 1), f_frac = {args.flux_frac}")

    # The intrinsic field, shared by every mode for a given seed: centre, true positions, source SNRs, the
    # epoch translations and the epoch flux scales. Reference mode draws the centre too, then uses the images'.
    truth_rng = rngs['truth']
    centre = random_pointing(truth_rng)
    if reference:
        centre = references[0]['centre']
    x_true, y_true = (truth_rng.uniform(EDGE_BUFFER, image_size - EDGE_BUFFER, args.n_sources) for _ in range(2))
    snr = truncated_powerlaw(truth_rng, SNR_POWERLAW, MIN_SNR, MAX_SNR, args.n_sources)
    translations = truth_rng.normal(0.0, EPOCH_OFFSET_SIGMA, (n_total, 2))
    if args.disable_epoch_offsets:
        translations[:] = 0.0
    # A flux-scale (gain) error multiplies the whole image, noise included, so SNRs are unchanged.
    flux_scale = args.flux_sys * truth_rng.normal(size=n_total)
    if flat:
        field_rms = 1.0
    elif reference:
        field_rms = float(np.median([r['sigma'] for r in references]))
    else:
        field_rms = args.rms if args.rms is not None else rngs['field_rms'].uniform(MIN_RMS, MAX_RMS)
    fluxes = snr * field_rms
    beams = ([r['beam'] for r in references] if reference
             else epoch_beam_list(rngs['beams'], n_total, args.same_beam, args.circularise_beams))
    write_true_positions(output_dir, (x_true, y_true), fluxes, centre, image_size, pixel_scale)
    msg(f"Field centre RA {centre[0]:.4f}, Dec {centre[1]:.4f} deg; SNR {snr.min():.1f} to {snr.max():.1f}"
        + ("" if flat else f"; field RMS {field_rms:.4g}" + (" (median of the reference images)" if reference else "")))

    # Extended sources, noise and reference modes only: fixed on the sky, with sizes set by the median beam
    n_extended = 0 if flat or args.extended_fraction == 0 else max(1, round(args.extended_fraction * args.n_sources))
    median_beam = make_beam(float(np.median([b['bmaj_pixels'] for b in beams[:n_images]])),
                            float(np.median([b['bmin_pixels'] for b in beams[:n_images]])), 0.0)
    extended = draw_extended_sources(rngs['extended'], n_extended, image_size, median_beam['bmaj_pixels'])
    if n_extended:
        write_extended_sources(output_dir, extended, centre, image_size, pixel_scale)
        msg(f"{n_extended} extended sources, {len(extended['x'])} components of intrinsic FWHM "
            f"{EXTENDED_SIZE[0]:g} to {EXTENDED_SIZE[1]:g} x the median BMAJ ({median_beam['bmaj_pixels']:.1f} px), "
            f"peak SNR {EXTENDED_SNR[0]:g} to {EXTENDED_SNR[1]:g} at the median beam")

    # Noise level map, noise and reference modes only: fixed on the sky, so drawn once
    noise_scale = 1.0
    if not flat and args.noise_variation > 0:
        fwhm = args.noise_variation_fwhm * image_size
        start = time.perf_counter()
        noise_scale = noise_scale_map(rngs['noise_scale'], image_size, args.noise_variation, fwhm)
        scale_file = output_dir / 'truth' / 'noise_scale.fits'
        scale_file.parent.mkdir(exist_ok=True)
        fits.PrimaryHDU(data=noise_scale.astype(np.float32)).writeto(scale_file, overwrite=True)
        msg(f"Noise level varies as exp({args.noise_variation:g} f), f of correlation FWHM {fwhm:.0f} px: "
            f"{noise_scale.min():.3f} to {noise_scale.max():.3f} times the epoch rms, saved to "
            f"{scale_file} ({time.perf_counter() - start:.1f} s)")

    rng = rngs['epochs']
    epochs, rows, paths, noise_checks, reference_ratios = [], [], [], [], []
    for e in range(n_total):
        clock = Stopwatch()
        beam = beams[e]
        ref = references[e] if reference else None
        noise_check = None
        if reference:
            frequency, date_obs = ref['frequency_hz'], ref['date_obs']
        else:
            frequency = FREQ_HZ * (BAD_FREQ_FACTOR if e >= n_images else 1.0)
            date_obs = epoch_date(e, args.cadence_days)

        # The epoch's RMS varies, so each source's SNR does too: drawn in noise mode, measured in reference mode.
        if flat:
            rms = None
        elif reference:
            rms = ref['sigma']
        else:
            rms = max(abs(rng.normal(field_rms, args.rms_variation * field_rms)), 1e-6 * field_rms)
        epoch_snr = snr if flat else fluxes / rms

        # Source scatter in beam units, then the epoch translation shared by every source. Flat and catalogue
        # modes also draw outliers, the same scatter outlier_scale times wider, and each epoch's peak.
        shape = (args.beta, args.snr_break, args.snr_gamma) if flat else (1.0, 1.0, 0.0)
        sigma_major, sigma_minor = error_sigma(epoch_snr, A, *shape, beam, args.b_parameter, args.b_absolute,
                                               pixel_scale)
        # Every mode: each source's own fractional error, not shared with the epoch's other sources.
        peak = fluxes * (1.0 + args.flux_frac * rng.normal(size=args.n_sources))
        if flat:
            wide = np.where(rng.random(args.n_sources) < args.outlier_fraction, args.outlier_scale, 1.0)
            sigma_major, sigma_minor = sigma_major * wide, sigma_minor * wide
            peak = peak + args.peak_noise * field_rms * rng.normal(size=args.n_sources)
        dx, dy = beam_offsets(rng, beam, sigma_major, sigma_minor)
        east, north = translations[e]
        x = x_true + dx - east / pixel_scale
        y = y_true + dy + north / pixel_scale

        clock.lap('draws')
        image = render_sources(x, y, peak, beam, image_size)
        clock.lap('point sources')
        if n_extended:
            image += extended_image(extended, beam, median_beam, field_rms, (-east / pixel_scale, north / pixel_scale),
                                    image_size)
            clock.lap('extended sources')
        if flat:
            image += rng.normal(FLAT_BACKGROUND, FLAT_BACKGROUND_SIGMA, image.shape)
        elif reference:
            # Noise with the reference image's autocorrelation and rms, checked against it before sources are added
            noise = (synthesise_from_correlation(ref['rho'], image_size, rms, rng) if ref['residual'] is None
                     else synthesise_noise(ref['residual'], image_size, rms, rng))
            clock.lap('noise')
            noise_check = reference_noise_check(noise, ref)
            image += noise * noise_scale
            clock.lap('noise check')
            reference_noise_epoch_figure(reference_noise_figure_data(ref, noise_check, args.reference_region,
                                                                     pixel_scale, args.max_lag))
            clock.lap('figure')
            reference_ratios.append((ref['correlation_fwhm_pixels'] / np.array([beam['bmaj_pixels'],
                                                                                 beam['bmin_pixels']]),
                                     noise_check['ratio']))
        else:
            noise = correlated_noise(rng, image_size, beam, rms, not args.no_spatial_correlation)
            image += noise * noise_scale
            # The noise autocorrelation against the beam, checked before sources are added
            if not args.no_spatial_correlation:
                noise_check = noise_correlation_check(noise, beam, pixel_scale, args.max_lag,
                                                      keep_maps=not noise_checks)
                noise_checks.append(noise_check)
        gain = 1.0 + flux_scale[e]
        image *= gain
        # The epoch's rms scales with the gain; flat images record it in NOISE, which extraction.py reads.
        rms = (field_rms if flat else rms) * gain
        header = fits_header(beam, centre, image_size, pixel_scale, date_obs, frequency, args.mode, rms)
        path = output_dir / f"{settings['prefix']}{e:04d}.fits"
        clock.lap('noise, scale and header' if not reference else 'scale and header')
        fits.PrimaryHDU(data=image[np.newaxis, np.newaxis].astype(np.float32), header=header).writeto(
            path, overwrite=True)
        clock.lap('write')
        paths.append(path)
        if catalogue:
            rows.append(catalogue_epoch(x, y, peak * gain, field_rms * gain, beam, centre, image_size,
                                        pixel_scale, frequency))

        epochs.append({'epoch_index': e, 'frequency_hz': frequency, 'rms_noise': rms,
                       'global_x_offset_arcsec': east, 'global_y_offset_arcsec': north,
                       'flux_scale': float(flux_scale[e]),
                       'median_snr': float(np.median(epoch_snr)), 'beam_parameters': beam, 'date_obs': date_obs,
                       **({'noise_correlation_fwhm_pixels': [float(v) for v in noise_check['fwhm_pixels']],
                           'noise_correlation_pa_deg': float(noise_check['pa_deg'])} if noise_check else {}),
                       **({'reference_image': ref['path'], 'reference_region_centre_pixels': ref['region_centre'],
                           'reference_noise_radius_deg': ref['radius_deg'],
                           'reference_correlation_fwhm_pixels': [float(v) for v in ref['correlation_fwhm_pixels']],
                           'reference_masked_fraction': ref['masked']} if reference else {})})
        # One block per epoch, up to three lines and a blank line after: image, noise or peaks, source image
        msg(f"Epoch {e:04d}: beam {beam['bmaj_pixels']:.1f} x {beam['bmin_pixels']:.1f} px at "
            f"{beam['bpa_deg']:.0f} deg, translation ({east:+.3f}, {north:+.3f})\", flux scale {gain:.3f}"
            + (f", RMS {rms:.4g}" if rms is not None else "")
            + (" (wrong frequency)" if e >= n_images else ""))
        if noise_check:
            msg(f"    Noise correlation / {'reference' if reference else 'beam'} FWHM {noise_check['ratio'][0]:.2f} "
                f"major, {noise_check['ratio'][1]:.2f} minor"
                + (f"; {ref['masked'] * 100:.1f}% of the noise region masked as emission" if reference else ""))
        if flat:
            # The realised peak scatter in rms before the flux scale; k when f_frac = 0.
            msg(f"    Peak scatter {np.std(peak - fluxes) / field_rms:.3f} rms"
                + (f", {np.mean(peak >= CATALOGUE_DETECTION_SNR * field_rms) * 100:.1f}% detected" if catalogue
                   else ""))
        if reference:
            msg(f"    Reference image {Path(ref['path']).name}")
        msg(f"    Time {clock.line()}")
        msg("")

    save_truth(output_dir, {
        'mode': args.mode, 'n_images': n_images, 'n_sources': args.n_sources, 'image_size': image_size,
        'pixel_scale_arcsec': pixel_scale, 'cadence_days': None if reference else args.cadence_days,
        'seed': args.seed, 'reference_images': [r['path'] for r in references] if reference else None,
        'reference_region': args.reference_region['text'] if reference and args.reference_region else None,
        'reference_noise_radius_deg': (references[0]['radius_deg'] if reference and not args.reference_region
                                       else None),
        'noise_max_lag_bmaj': args.max_lag if args.mode in ('noise', 'reference') else None,
        'noise_variation': None if flat else args.noise_variation,
        'noise_variation_fwhm_pixels': None if flat else args.noise_variation_fwhm * image_size,
        'a_parameter': A if flat else None, 'beta': args.beta if flat else None,
        'snr_break': args.snr_break if flat else None,
        'snr_gamma': args.snr_gamma if flat else None,
        'b_parameter': args.b_parameter, 'b_units': 'arcsec' if args.b_absolute else 'beam',
        # Both error terms follow each beam axis only in flat and catalogue modes with fractional B; in noise and
        # reference modes the SNR term comes from PyBDSF, and an absolute B is isotropic, so no alpha is injected.
        'alpha': 1.0 if flat and not args.b_absolute else None,
        'epoch_offset_sigma_arcsec': 0.0 if args.disable_epoch_offsets else EPOCH_OFFSET_SIGMA,
        'field_rms': field_rms, 'rms_variation_frac': args.rms_variation if args.mode == 'noise' else None,
        'powerlaw_alpha': SNR_POWERLAW, 'min_snr': MIN_SNR, 'max_snr': MAX_SNR,
        'n_bad_freq_epochs': args.n_bad_freq_epochs,
        'bad_freq_epoch_indices': list(range(n_images, n_total)), 'pointing_center': centre,
        'flux_systematic': args.flux_sys, 'flux_fractional': args.flux_frac,
        'n_extended': n_extended, 'extended_fraction': None if flat else args.extended_fraction,
        **({'extended_components': list(EXTENDED_COMPONENTS), 'extended_size_bmaj': list(EXTENDED_SIZE),
            'extended_step': list(EXTENDED_STEP), 'extended_snr': list(EXTENDED_SNR),
            'extended_median_bmaj_pixels': median_beam['bmaj_pixels']} if n_extended else {}),
        **({'peak_noise': args.peak_noise, 'outlier_fraction': args.outlier_fraction,
            'outlier_scale': args.outlier_scale} if flat else {}),
        **({'detection_snr': CATALOGUE_DETECTION_SNR} if catalogue else {}),
    }, epochs)
    if catalogue:
        write_catalogue(output_dir, np.stack(rows, axis=1), paths)
    if noise_checks:
        ratio = np.array([c['ratio'] for c in noise_checks])
        msg(f"Noise correlation / beam FWHM over {len(noise_checks)} epochs: major {np.median(ratio[:, 0]):.3f}, "
            f"minor {np.median(ratio[:, 1]):.3f} (median; 1 for the beam)")
        simulation_noise_figure(dict(noise_checks[0], epochs=np.arange(len(noise_checks)), ratio=ratio))
    if reference_ratios:
        to_beam, closure = (np.array(r) for r in zip(*reference_ratios))
        msg(f"Reference noise correlation / beam FWHM: major {np.median(to_beam[:, 0]):.3f}, minor "
            f"{np.median(to_beam[:, 1]):.3f}; synthesised / reference: major {np.median(closure[:, 0]):.3f}, minor "
            f"{np.median(closure[:, 1]):.3f} (medians over {len(to_beam)} epochs)")
        reference_noise_summary_figure({'epochs': np.arange(len(to_beam)), 'to_beam': to_beam, 'closure': closure})
    title(f"AstKAT simulation complete: {n_total} images in {output_dir}")


# ============================================================================
# CATALOGUE MODE
# ============================================================================

def catalogue_epoch(x, y, peak, rms, beam, centre, image_size, pixel_scale, frequency):
    """
    One epoch of the matched catalogue, shape (n_sources, n_columns), NaN where a source is not detected.

    A source is detected where its drawn peak is at least CATALOGUE_DETECTION_SNR
    times the rms. Every detection is a single point-like Gaussian: the size
    and flux ratios are 1 and the S_Code is S.
    """
    ra, dec = pixels_to_radec(x, y, centre, image_size, pixel_scale)
    offset = SkyCoord(ra * u.deg, dec * u.deg).separation(SkyCoord(centre[0] * u.deg, centre[1] * u.deg)).deg
    scale = pixel_scale / 3600.0
    values = {'ra_deg': ra, 'dec_deg': dec, 'peak_flux_Jy': peak, 'rms_Jy': rms, 'snr': peak / rms,
              'phase_offset_deg': offset, 'bmaj_deg': beam['bmaj_pixels'] * scale,
              'bmin_deg': beam['bmin_pixels'] * scale, 'bpa_deg': ((beam['bpa_deg'] + 90) % 180) - 90,
              'freq_Hz': frequency, 'flux_ratio': 1.0, 'maj_ratio': 1.0, 'min_ratio': 1.0,
              's_code': S_CODES.index('S'), 'size_chi2': np.nan}
    table = np.column_stack([np.broadcast_to(np.asarray(values[name], float), peak.shape)
                             for name in CATALOG_COLUMNS])
    table[peak < CATALOGUE_DETECTION_SNR * rms] = np.nan
    return table


def write_catalogue(output_dir, catalog, images):
    """
    Write the matched catalogue and observation_properties.json for fit.py.

    The catalogue has matching.py's format, epochs in time order; the
    properties come from the images through extraction.image_properties, so
    both match what the pipeline would write. initialise.py copies them into
    the project.
    """
    np.savez(output_dir / CATALOGUE_FILE, data=catalog, columns=list(CATALOG_COLUMNS), shape=catalog.shape,
             description="AstKAT simulated matched catalogue (n_sources, n_epochs, n_columns), drawn from the "
                         "joint model; snr is each detection's peak over its rms")
    properties = [image_properties(path) for path in images]
    with open(output_dir / OBSERVATION_FILE, 'w') as f:
        json.dump({key: [p[key] for p in properties] for key in properties[0]}, f, indent=4)
    detected = np.isfinite(catalog[:, :, CATALOG_COLUMNS.index('ra_deg')])
    msg(f"Catalogue: {int(detected.sum())} detections of {catalog.shape[0]} sources over {catalog.shape[1]} "
        f"epochs ({detected.mean() * 100:.1f}% of pairs); saved to {output_dir / CATALOGUE_FILE} and "
        f"{output_dir / OBSERVATION_FILE}")


# ============================================================================
# TARGET TRAJECTORY
# ============================================================================

def target_trajectory(n_steps, v0, decel, rng):
    """
    A straight track in a random direction with a linearly falling speed.

    The speed at step t is v0 max(1 - decel t, 0) arcsec per step, so the
    target stops near step 1 / decel; it starts at the origin.

    Returns
    -------
    offset : ndarray, shape (n_steps, 2)
        RA and Dec distance travelled, arcsec.
    speed : ndarray, shape (n_steps,)
    direction_deg : float
        Position angle of the track, East of North.
    """
    theta = rng.uniform(0.0, 2.0 * np.pi)
    speed = np.clip(v0 * (1.0 - decel * np.arange(n_steps)), 0.0, None)
    distance = np.concatenate([[0.0], np.cumsum(speed[:-1])])
    return np.outer(distance, [np.sin(theta), np.cos(theta)]), speed, float(np.degrees(theta))


def run_target_simulation(args):
    """
    Simulate a moving target in an existing project's epochs, as a catalogue for target.py.

    Uses the project's fit and offsets.py outputs, so run from the project
    directory after both. One posterior draw sets everything injected: each
    epoch's translation and the noise model, with each epoch's own beam.
    Each measurement is the true position plus its epoch's translation plus
    noise, and carries differential aberration when the project corrects for
    it, so target.py should recover the true track within its errors.
    """
    import yaml
    try:
        from .utils import (parse_phase_center, observatory_location, apply_aberration_to_positions,
                            is_simulated, aberration_correction_enabled)
        from .fit import load_results, tangent_plane_arcsec, tangent_plane_to_radec
        from .offsets import CONFIG_FILE, thinned_draws, _sample_2d
        from .target import load_translations, noise_covariance
    except ImportError:
        from utils import (parse_phase_center, observatory_location, apply_aberration_to_positions,
                           is_simulated, aberration_correction_enabled)
        from fit import load_results, tangent_plane_arcsec, tangent_plane_to_radec
        from offsets import CONFIG_FILE, thinned_draws, _sample_2d
        from target import load_translations, noise_covariance

    rng = np.random.default_rng(args.seed)
    output_dir = Path(args.output_dir or MODES['target']['output_dir'])
    output_dir.mkdir(exist_ok=True)
    title("AstKAT simulation, target mode")
    with open(CONFIG_FILE, 'r') as f:
        config = yaml.safe_load(f)
    results = load_results(with_trace=True)
    trans = load_translations()

    # The first n epochs with a translation, each with its own time and beam.
    epochs = np.nonzero(np.isfinite(trans['median'][:, 0]))[0][:args.n_images]
    times = Time([str(trans['obs_isot'][e]) for e in epochs], format='isot', scale='utc')
    with open(Path('results') / 'observation_properties.json', 'r') as f:
        props = json.load(f)
    bmaj, bmin, bpa = (np.asarray(props[k], dtype=float)[epochs] for k in ('bmaj_deg', 'bmin_deg', 'bpa_deg'))
    bmaj, bmin = bmaj * 3600.0, bmin * 3600.0

    # offsets.py thins the posterior the same way, so draw k of its translations
    # belongs to draw k of the noise parameters.
    draws = thinned_draws(results['idata'], int(config['MCMC'].get('posterior_predictive_draws', 1000)))
    if len(draws['mu']) != len(trans['draws']):
        raise ValueError("MCMC.posterior_predictive_draws has changed since offsets.py ran; re-run offsets.py")
    k = int(rng.integers(len(trans['draws'])))
    one_draw = {name: values[k:k + 1] for name, values in draws.items()}
    tau = trans['draws'][k][epochs]

    phase_centre = parse_phase_center(config['BOOKKEEPING']['phase_ctr'])
    start = parse_phase_center(args.start) if args.start else phase_centre
    offset, speed, direction = target_trajectory(len(epochs), args.v0, args.decel, rng)
    true_xy = tangent_plane_arcsec(np.array([start.ra.deg]), np.array([start.dec.deg]), phase_centre) + offset

    flux = np.clip(args.target_flux * (1.0 + args.target_flux_scatter * rng.standard_normal(len(epochs))),
                   1e-6 * args.target_flux, None)
    rms = np.full(len(epochs), args.target_rms)
    # The fitted noise itself, without any conservative inflation, so target.py's inflated errors are tested.
    noise_cov = noise_covariance(flux / rms, bmaj, bmin, bpa, dict(results['model'], error_inflation=1.0), one_draw)
    measured_xy = true_xy + tau + _sample_2d(noise_cov, rng)

    ra, dec = tangent_plane_to_radec(measured_xy, phase_centre)
    aberrated = not is_simulated(config) and aberration_correction_enabled(config)
    if aberrated:
        ra, dec = apply_aberration_to_positions(ra, dec, phase_centre, times, observatory_location(config))
    true_ra, true_dec = tangent_plane_to_radec(true_xy, phase_centre)

    catalogue = output_dir / 'target_trajectory.txt'
    with open(catalogue, 'w') as f:
        f.write("flux rms ra dec bmaj bmin bpa time\n")
        for i in range(len(epochs)):
            f.write(f"{flux[i]:.10g} {rms[i]:.10g} {ra[i]:.12f} {dec[i]:.12f} {bmaj[i]:.6f} {bmin[i]:.6f} "
                    f"{bpa[i]:.4f} {times[i].isot}\n")
    truth = output_dir / 'target_trajectory_truth.csv'
    with open(truth, 'w') as f:
        f.write("step,catalog_epoch,time_isot,true_ra_deg,true_dec_deg,true_ra_offset_arcsec,true_dec_offset_arcsec,"
                "speed_arcsec_per_step,tau_ra_arcsec,tau_dec_arcsec\n")
        for i, e in enumerate(epochs):
            f.write(f"{i},{e},{times[i].isot},{true_ra[i]:.12f},{true_dec[i]:.12f},{true_xy[i, 0]:.6f},"
                    f"{true_xy[i, 1]:.6f},{speed[i]:.6f},{tau[i, 0]:.6f},{tau[i, 1]:.6f}\n")

    msg(f"{len(epochs)} epochs from {times[0].isot} to {times[-1].isot}; posterior draw {k}")
    msg(f"Track at PA {direction:.1f} deg, {np.hypot(*offset[-1]):.3f} arcsec in total; "
        f"SNR {np.median(flux / rms):.0f} (median); aberration {'injected' if aberrated else 'not injected'}")
    msg(f"Catalogue saved to {catalogue}, truth to {truth}")
    msg(f"Test recovery with: python target.py {catalogue}")


def parse_args():
    """Command-line options for simulate.py."""
    parser = argparse.ArgumentParser(description="Simulate AstKAT epoch images with known astrometric errors")
    parser.add_argument('--mode', choices=sorted(MODES), default='noise',
                        help='noise: realistic noisy images; flat: errors injected directly; catalogue: '
                             'the model\'s own data written as the matched catalogue; reference: noise mode '
                             'reproducing real images (--reference); target: a moving target for target.py '
                             '(default: noise)')
    parser.add_argument('--reference', nargs='+', metavar='IMAGE_OR_DIR', default=None,
                        help='reference mode: real FITS images, or directories whose *.fits files are used '
                             '(*_stacked.fits always skipped), one simulated epoch each; their pixel scale, '
                             'phase centre, frequency, date, beam, rms and noise autocorrelation replace -i, -r, '
                             '--rms-variation, --cadence-days and the drawn beams; the size is still -s')
    parser.add_argument('--reference-region', default=None, metavar='"CENTRE SIZE"',
                        help='reference mode: a source-free box to measure the noise of every image in, instead of '
                             'the default (as the source finder: emission masked, within --noise-radius); one '
                             'quoted string, a centre as RA Dec colon separated or as 0-based pixel x y, and a side '
                             'length in pixels, e.g. "17:27:43.3 -16:12:04 400" or "2048 1800 400"')
    parser.add_argument('--debug', action='store_true',
                        help='reference mode: only the first reference image (one epoch), to check settings and '
                             'timing quickly')
    parser.add_argument('--noise-radius', type=float, default=None, metavar='DEG',
                        help='reference mode without --reference-region: the radius of the image centre the noise '
                             'is measured within, in degrees (default: the primary beam\'s half-power radius at the '
                             'image frequency, as the source finder uses)')
    parser.add_argument('--max-lag', type=float, default=NOISE_CHECK_MAX_LAG,
                        help='noise and reference modes: largest lag of the measured noise autocorrelation, in '
                             'BMAJ, capped at a quarter of the noise field\'s side (default '
                             f'{NOISE_CHECK_MAX_LAG:g})')
    parser.add_argument('-o', '--output-dir', default=None,
                        help='output directory (default: sim_images, sim_images_flat, sim_catalogue, '
                             'sim_reference or sim_target)')
    parser.add_argument('-s', '--image-size', type=int, default=IMAGE_SIZE,
                        help=f'pixels per side, in every mode (default {IMAGE_SIZE})')
    parser.add_argument('-i', '--n-images', type=int, default=N_IMAGES,
                        help=f"number of epochs (target mode: at most the project's epochs) (default {N_IMAGES})")
    parser.add_argument('-n', '--n-sources', type=int, default=N_SOURCES,
                        help=f'number of sources (default {N_SOURCES})')
    parser.add_argument('-e', '--extended-fraction', type=float, default=EXTENDED_FRACTION,
                        help='noise and reference modes: extended sources as a fraction of -n, at least one '
                             f'unless 0; each a chain of {EXTENDED_COMPONENTS[0]}-{EXTENDED_COMPONENTS[1]} '
                             f'overlapping Gaussians of intrinsic FWHM {EXTENDED_SIZE[0]:g}-{EXTENDED_SIZE[1]:g} '
                             f'x BMAJ (default {EXTENDED_FRACTION:g})')
    parser.add_argument('-a', '--a-parameter', type=float, default=1.0,
                        help='flat and catalogue modes: injected A, the SNR term at SNR 1 (default 1.0)')
    parser.add_argument('--beta', type=float, default=1.0,
                        help='flat and catalogue modes: injected SNR exponent, A SNR^-beta (default 1)')
    parser.add_argument('--snr-break', type=float, default=10.0,
                        help='flat and catalogue modes: injected break SNR_b of the SNR term (default 10)')
    parser.add_argument('--snr-gamma', type=float, default=0.0,
                        help='flat and catalogue modes: injected gamma; slope -beta - gamma below SNR_b '
                             '(default 0, no break)')
    parser.add_argument('-b', '--b-parameter', type=float, default=0.01,
                        help='injected floor B as a fraction of the beam sigma per axis, or in arcsec with '
                             '--b-absolute (default 0.01)')
    parser.add_argument('--b-absolute', action='store_true',
                        help='B in arcsec, the same on both axes and in every epoch, as an absolute-B fit assumes')
    parser.add_argument('-r', '--rms', type=float, default=None,
                        help=f'noise mode: field RMS (default: random in {MIN_RMS:g}-{MAX_RMS:g})')
    parser.add_argument('--rms-variation', type=float, default=RMS_VARIATION,
                        help=f'noise mode: fractional epoch-to-epoch RMS scatter (default {RMS_VARIATION})')
    parser.add_argument('--no-spatial-correlation', action='store_true', help='noise mode: white noise')
    parser.add_argument('--noise-variation', type=float, default=NOISE_VARIATION,
                        help='noise and reference modes: the noise level varies across the field as exp(a f), '
                             f'f a smooth unit-variance field; a, 0 for none (default {NOISE_VARIATION:g})')
    parser.add_argument('--noise-variation-fwhm', type=float, default=NOISE_VARIATION_FWHM,
                        help='correlation FWHM of f as a fraction of the image side '
                             f'(default {NOISE_VARIATION_FWHM:g})')
    parser.add_argument('--circularise-beams', action='store_true',
                        help='circular beams (BMIN = BMAJ); PyBDSF then fits peaks ~5%% low (see MIN_BEAM_RATIO)')
    parser.add_argument('--same-beam', action='store_true', help='the same beam in every epoch')
    parser.add_argument('--disable-epoch-offsets', action='store_true', help='no epoch translations')
    parser.add_argument('-nf', '--n-bad-freq-epochs', type=int, default=0,
                        help=f'extra epochs at {BAD_FREQ_FACTOR:g}x the frequency, to test frequency cuts '
                             '(default 0)')
    parser.add_argument('--cadence-days', type=float, default=CADENCE_DAYS,
                        help=f'days between epochs (default {CADENCE_DAYS:g})')
    parser.add_argument('--flux-sys', type=float, default=0.05,
                        help='sigma of the per-epoch flux scale error g_e; each image is multiplied by 1 + g_e '
                             '(default 0.05)')
    parser.add_argument('--flux-frac', type=float, default=0.02,
                        help="fractional error on each source's peak in each epoch, not shared between sources "
                             '(default 0.02)')
    seed = parser.add_mutually_exclusive_group()
    seed.add_argument('--seed', type=int, default=DEFAULT_SEED, help=f'random seed (default {DEFAULT_SEED})')
    seed.add_argument('-R', '--random-seed', action='store_true',
                      help='draw a fresh random seed; it is printed and saved with the truth')
    cat = parser.add_argument_group('flat and catalogue modes')
    cat.add_argument('-k', '--peak-noise', type=float, default=1.3,
                     help='noise on a peak over the rms (default 1.3, as PyBDSF measures)')
    cat.add_argument('--outlier-fraction', type=float, default=0.002,
                     help='fraction of positions drawn outlier-scale times wider (default 0.002)')
    cat.add_argument('--outlier-scale', type=float, default=6.0,
                     help='width of the outliers over the inlier width (default 6)')
    target = parser.add_argument_group('target mode')
    target.add_argument('--start', default=None, help="starting position, e.g. '17:27:43.3 -16:12:04' "
                                                      "(default: the phase centre)")
    target.add_argument('--v0', type=float, default=3.0, help='starting speed, arcsec per epoch (default 3)')
    target.add_argument('--decel', type=float, default=0.04,
                        help='fractional fall in speed per epoch; the target stops near epoch 1 / decel '
                             '(default 0.04)')
    target.add_argument('--target-flux', type=float, default=0.35,
                        help='mean flux density; with the default rms this gives SNR 7 (default 0.35)')
    target.add_argument('--target-flux-scatter', type=float, default=0.2,
                        help='fractional flux scatter per epoch (default 0.2)')
    target.add_argument('--target-rms', type=float, default=0.05,
                        help='rms, same units as the flux (default 0.05)')
    args = parser.parse_args()
    if args.random_seed:
        # A new seed each run; recorded in place of --seed so the run can be repeated.
        args.seed = secrets.randbits(32)
    msg(f"Random seed {args.seed}" + (" (drawn with -R; repeat with --seed)" if args.random_seed else ""))
    if args.n_bad_freq_epochs < 0:
        parser.error('--n-bad-freq-epochs must be >= 0')
    if args.extended_fraction < 0:
        parser.error('--extended-fraction must be >= 0')
    if args.noise_variation < 0 or args.noise_variation_fwhm <= 0:
        parser.error('--noise-variation must be >= 0 and --noise-variation-fwhm positive')
    if (args.mode == 'reference') != (args.reference is not None):
        parser.error('--reference is required by, and only used in, reference mode')
    if args.mode != 'reference' and (args.reference_region is not None or args.noise_radius is not None
                                     or args.debug):
        parser.error('--reference-region, --noise-radius and --debug are only used in reference mode')
    if args.reference_region is not None and args.noise_radius is not None:
        parser.error('give --reference-region (a box) or --noise-radius (a radius), not both')
    if args.max_lag <= 0:
        parser.error('--max-lag must be positive')
    if args.reference_region is not None:
        try:
            args.reference_region = parse_region(args.reference_region)
        except ValueError as e:
            parser.error(f'--reference-region: {e}')
    if args.mode == 'reference' and args.n_bad_freq_epochs:
        parser.error('reference mode keeps one frequency band, so --n-bad-freq-epochs does not apply')
    return args


def main():
    arguments = parse_args()
    if arguments.mode == 'target':
        run_target_simulation(arguments)
    else:
        run_simulation(arguments)
        if arguments.mode in ('noise', 'reference'):
            # These modes inject no outliers, but astkat init turns the outlier mixture on.
            msg(f"{arguments.mode.capitalize()} mode injects no outliers: after astkat init, set "
                f"MCMC.enable_outlier_mixture: false in astkat_files/astkat.yaml")


if __name__ == '__main__':
    main()
