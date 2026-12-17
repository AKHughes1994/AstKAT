"""
AstKAT Gaussian fitter: elliptical Gaussians fitted to an image, with errors that hold for correlated noise.

Used by finder.py, and standalone, for example to fit a target at a known position:

    from astkat.gaussfit import NoiseModel, fit_at, noise_correlation
    noise = NoiseModel(noise_correlation(image / rms, usable, radius))   # or NoiseModel(None): independent pixels
    result = fit_at(image, rms, noise, ([1203.4], [877.9]), beam=(bmaj_px, bmin_px, bpa_deg))
    result = fit_at(image, rms, noise, SkyCoord(...), beam, wcs=wcs, plot='target')   # sky position, a figure
    result = fit_group(image, rms, noise, (xs, ys), beam, shape=shapes)[0]             # a complex source

Each fit is Levenberg-Marquardt over a square window of 2 half_width BMAJ a side, from given starting positions
(and optionally peaks and shapes; the beam otherwise). Given island labels, region chooses the pixels fitted:
    'box'     every pixel of the window, other islands' at zero weight. The default.
    'island'  only the source's own island, as PyBDSF. The island edge is set by the noise, so at low SNR the
              pixels fitted depend on it.

Weighting
    'wls'   pixels weighted independently (as PyBDSF). The default.
    'gls'   residuals whitened by the noise correlation R, its eigenvalues floored at gls_floor of the largest.
            Optimal for noise alone, but it leans on the modes where the residual noise is weakest, mostly outside
            the uv coverage, where a restored source is CLEAN's extrapolation rather than data. On real MeerKAT
            images it scattered more between epochs than WLS (diagnostics/code/diagnose_real.py).
Errors are sandwich errors under R, (J^T Q J)^-1 J^T Q R Q J (J^T Q J)^-1 with Q = W^T W the weighting, correct
for correlated noise under any weighting (Condon 1997's correction, exactly). With no R they reduce to the usual
(J^T J)^-1, which is too small for correlated noise.

Pixel coordinates are 0-based with x West and y North (the FITS image axes); position angles are East of North.
"""

import numpy as np


FWHM_TO_SIGMA = 1.0 / (2.0 * np.sqrt(2.0 * np.log(2.0)))
ACF_LAG = 256                    # noise correlation kept to this lag, pixels
ACF_TILE = 512                   # ... summed over tiles of this side, so memory does not grow with the image
MAX_ITERATIONS = 30              # Levenberg-Marquardt iterations at most
CONVERGED = 1e-6                 # a fit stops once a step lowers its chi2 by less than this ...
MAX_DAMPING = 1e8                # ... or its damping passes this (no step lowers it)
FIXED_SHAPE = np.array([True, True, True, False, False, False])   # fit's free mask: peak and position only


# ============================================================================
# BEAM AND SHAPES
# ============================================================================

def beam_covariance(bmaj, bmin, bpa_deg):
    """Pixel covariance of a Gaussian with FWHM axes bmaj, bmin (pixels) at bpa_deg East of North."""
    t = np.radians(bpa_deg + 90.0)
    major, minor = np.array([np.cos(t), np.sin(t)]), np.array([-np.sin(t), np.cos(t)])
    return (bmaj * FWHM_TO_SIGMA) ** 2 * np.outer(major, major) + (bmin * FWHM_TO_SIGMA) ** 2 * np.outer(minor, minor)


def shape_of(c):
    """FWHM major, minor (pixels) and position angle (deg East of North, [-90, 90)) of covariances (N, 2, 2)."""
    values, vectors = np.linalg.eigh(c)
    major = vectors[:, :, 1]
    pa = (np.degrees(np.arctan2(-major[:, 0], major[:, 1])) + 90.0) % 180.0 - 90.0
    return (np.sqrt(np.clip(values[:, 1], 0.0, None)) / FWHM_TO_SIGMA,
            np.sqrt(np.clip(values[:, 0], 0.0, None)) / FWHM_TO_SIGMA, pa)


def size_chi2(c_obs, cov_precision, beam_cov, size_floor):
    """
    chi2 (3 degrees of freedom) of the fitted shape C_obs = P^-1 against the beam, C_obs - C_beam = 0.

    dC = -C dP C carries the error of P to C. A systematic floor makes each beam axis width uncertain by
    size_floor: along a beam axis u of variance sigma^2 it adds (2 size_floor sigma^2)^2 to the variance of u u^T.
    """
    d = c_obs - beam_cov
    d_vec = np.stack([d[:, 0, 0], d[:, 0, 1], d[:, 1, 1]], -1)
    basis = np.array([[[1.0, 0.0], [0.0, 0.0]], [[0.0, 1.0], [1.0, 0.0]], [[0.0, 0.0], [0.0, 1.0]]])
    dc = -np.einsum('nij,kjl,nlm->nkim', c_obs, basis, c_obs)
    g = np.stack([dc[:, :, 0, 0], dc[:, :, 0, 1], dc[:, :, 1, 1]], -1).transpose(0, 2, 1)
    cov_c = np.einsum('nik,nkl,njl->nij', g, cov_precision, g)
    variances, axes = np.linalg.eigh(beam_cov)
    for var, u in zip(variances, axes.T):
        v = np.array([u[0] ** 2, u[0] * u[1], u[1] ** 2])
        cov_c = cov_c + (2.0 * size_floor * var) ** 2 * np.outer(v, v)
    return np.einsum('ni,nij,nj->n', d_vec, np.linalg.pinv(cov_c), d_vec)


# ============================================================================
# NOISE MODEL
# ============================================================================

def noise_correlation(field, usable, radius=np.inf):
    """
    Autocorrelation of normalised noise (image / rms) over the usable pixels within radius of the image centre.

    The plain (biased) estimate, so it is positive semi-definite as the whitening needs. Each tile of ACF_TILE
    pixels is correlated with the pixels up to ACF_LAG around it, so every pair is counted once and memory does
    not grow with the image.

    Returns
    -------
    ndarray, shape (2 ACF_LAG + 1, 2 ACF_LAG + 1)
        1 at zero lag, the centre.
    """
    ny, nx = field.shape
    size = ACF_TILE + 2 * ACF_LAG
    radius = min(radius, np.hypot(ny, nx))

    def region(y0, x0, n):
        # The field in the n x n square from (y0, x0), zero where unusable, beyond radius or off the image
        out = np.zeros((n, n))
        ya, yb, xa, xb = max(y0, 0), min(y0 + n, ny), max(x0, 0), min(x0 + n, nx)
        if ya < yb and xa < xb:
            y, x = np.ogrid[ya:yb, xa:xb]
            inside = usable[ya:yb, xa:xb] & (np.hypot(x - nx / 2, y - ny / 2) <= radius)
            out[ya - y0:yb - y0, xa - x0:xb - x0] = np.where(inside, field[ya:yb, xa:xb], 0.0)
        return out

    spectrum = 0.0
    y_lo, x_lo = max(int(ny / 2 - radius), 0), max(int(nx / 2 - radius), 0)
    y_hi, x_hi = int(min(ny / 2 + radius + 2, ny)), int(min(nx / 2 + radius + 2, nx))
    for y0 in range(y_lo, y_hi, ACF_TILE):
        for x0 in range(x_lo, x_hi, ACF_TILE):
            tile = region(y0, x0, ACF_TILE)
            if not tile.any():
                continue
            embedded = np.zeros((size, size))
            embedded[ACF_LAG:ACF_LAG + ACF_TILE, ACF_LAG:ACF_LAG + ACF_TILE] = tile
            around = region(y0 - ACF_LAG, x0 - ACF_LAG, size)
            spectrum = spectrum + np.conj(np.fft.rfft2(embedded)) * np.fft.rfft2(around)
    centre = size // 2
    acf = np.fft.fftshift(np.fft.irfft2(spectrum, s=(size, size)))[centre - ACF_LAG:centre + ACF_LAG + 1,
                                                                   centre - ACF_LAG:centre + ACF_LAG + 1]
    return acf / acf[ACF_LAG, ACF_LAG]


class NoiseModel:
    """
    The noise correlation and the weighting, with each window shape's matrices built once.

    Parameters
    ----------
    acf : ndarray or None
        From noise_correlation; None treats the pixels as independent (R the identity).
    method : str
        'wls' or 'gls'.
    gls_floor : float
        GLS: eigenvalue floor of R, as a fraction of its largest.
    """

    def __init__(self, acf, method='wls', gls_floor=1e-4):
        if method not in ('wls', 'gls'):
            raise ValueError(f"fit must be 'wls' or 'gls', got {method!r}")
        if method == 'gls' and acf is None:
            raise ValueError("GLS needs the noise correlation")
        self.acf, self.method, self.gls_floor, self.cache = acf, method, gls_floor, {}

    def matrices(self, dx, dy):
        """The whitening W (the identity for WLS) and R of a window's pixels, R_ij = acf(x_j - x_i)."""
        key = (dx.min(), dx.max(), dy.min(), dy.max())
        if key not in self.cache:
            if self.acf is None:
                r = np.eye(len(dx))
            else:
                r = self.acf[ACF_LAG + dy[None, :] - dy[:, None], ACF_LAG + dx[None, :] - dx[:, None]]
                r = 0.5 * (r + r.T)
            if self.method == 'gls':
                values, vectors = np.linalg.eigh(r)
                w = (vectors / np.sqrt(np.maximum(values, self.gls_floor * values.max()))).T
            else:
                w = np.eye(len(dx))
            self.cache[key] = w, r
        return self.cache[key]


# ============================================================================
# THE FIT
# ============================================================================

def gaussians(p, dx, dy):
    """
    Sum of elliptical Gaussians S exp(-1/2 d^T P d) and its derivatives, for N problems of k components each.

    Parameters
    ----------
    p : ndarray, shape (N, k, 6)
        S, x0, y0 and the precision P = [[a, b], [b, c]] of each component.
    dx, dy : ndarray, shape (n,)
        Window pixel offsets.

    Returns
    -------
    model : ndarray, shape (N, n)
    jacobian : ndarray, shape (N, n, 6 k)
    """
    s, x0, y0, a, b, c = (p[:, :, i, None] for i in range(6))
    u, v = dx - x0, dy - y0
    g = np.exp(-0.5 * (a * u ** 2 + 2.0 * b * u * v + c * v ** 2))
    m = s * g
    jac = np.stack([g, m * (a * u + b * v), m * (b * u + c * v), -0.5 * m * u ** 2, -m * u * v, -0.5 * m * v ** 2],
                   axis=-1)                                   # (N, k, n, 6)
    return m.sum(axis=1), jac.transpose(0, 2, 1, 3).reshape(len(p), len(dx), -1)


def solve(lhs, rhs):
    """
    Batched lhs x = rhs. A problem whose lhs is singular (a parameter with no effect on its window, as the
    position of a Gaussian whose peak has reached zero) takes the least-squares step instead of stopping the batch.
    """
    try:
        return np.linalg.solve(lhs, rhs[:, :, None])[:, :, 0]
    except np.linalg.LinAlgError:
        return (np.linalg.pinv(lhs) @ rhs[:, :, None])[:, :, 0]


def fit(data, noise, start, whiten, correlation, dx, dy, free=None):
    """
    Batched Levenberg-Marquardt fit of N windows, each a sum of k Gaussians, with sandwich errors.

    Residuals are divided by the rms and whitened by whiten. A pixel with infinite rms has zero weight. A step is
    tried only if it leaves every P positive definite and every centre inside the window, and kept only if it
    lowers chi2; otherwise the damping rises. A window stops once a kept step gains less than CONVERGED or its
    damping passes MAX_DAMPING.

    Parameters
    ----------
    data, noise : ndarray, shape (N, n)
    start : ndarray, shape (N, k, 6)
    whiten, correlation : ndarray, shape (n, n)
        W, and the noise correlation R for the sandwich.
    dx, dy : ndarray, shape (n,)
    free : ndarray of bool, shape (6,), or None
        Which of (S, x0, y0, a, b, c) vary, the same for every Gaussian; the rest stay at start. None frees all
        six; FIXED_SHAPE fits peak and position only.

    Returns
    -------
    p : ndarray, shape (N, k, 6)
    covariance : ndarray, shape (N, 6 k, 6 k)
        Sandwich covariance under R; zero for fixed parameters.
    chi2_fit : ndarray, shape (N,)
        Weighted chi2 at the solution.
    """
    n_problems, k = start.shape[:2]
    lo, hi = (dx.min(), dy.min()), (dx.max(), dy.max())
    varied = np.tile(np.ones(6, dtype=bool) if free is None else np.asarray(free, dtype=bool), k)   # (6 k,)

    def whitened(p, rows):
        model, jac = gaussians(p, dx, dy)
        r = ((data[rows] - model) / noise[rows]) @ whiten.T
        return r, np.einsum('mn,Nnq->Nmq', whiten, jac[:, :, varied] / noise[rows][:, :, None])

    def valid(p):
        return (np.all(np.isfinite(p), axis=(1, 2)) & np.all(p[:, :, 3] > 0, axis=1)
                & np.all(p[:, :, 3] * p[:, :, 5] > p[:, :, 4] ** 2, axis=1)
                & np.all((p[:, :, 1] >= lo[0]) & (p[:, :, 1] <= hi[0]), axis=1)
                & np.all((p[:, :, 2] >= lo[1]) & (p[:, :, 2] <= hi[1]), axis=1))

    p = start.copy()
    r, j = whitened(p, np.arange(n_problems))
    chi2_fit = np.sum(r ** 2, axis=1)
    damping = np.full(n_problems, 1e-3)
    active = np.ones(n_problems, dtype=bool)
    for _ in range(MAX_ITERATIONS):
        idx = np.flatnonzero(active)
        if not len(idx):
            break
        jtj = j[idx].transpose(0, 2, 1) @ j[idx]
        jtr = np.einsum('Nmq,Nm->Nq', j[idx], r[idx])
        lhs = jtj + damping[idx, None, None] * np.einsum('Nqq->Nq', jtj)[:, :, None] * np.eye(varied.sum())
        step = np.zeros((len(idx), 6 * k))
        step[:, varied] = solve(lhs, jtr)
        trial = p[idx] + step.reshape(-1, k, 6)
        ok = valid(trial)
        better, gain = np.zeros(len(idx), dtype=bool), np.zeros(len(idx))
        if ok.any():
            tried = idx[ok]
            r_trial, j_trial = whitened(trial[ok], tried)
            chi2_trial = np.sum(r_trial ** 2, axis=1)
            improved = chi2_trial < chi2_fit[tried]
            better[ok], gain[ok] = improved, np.where(improved, chi2_fit[tried] - chi2_trial, 0.0)
            take = tried[improved]
            p[take], r[take], j[take], chi2_fit[take] = (trial[ok][improved], r_trial[improved], j_trial[improved],
                                                         chi2_trial[improved])
        damping[idx] = np.where(better, damping[idx] / 3.0, damping[idx] * 3.0)
        active[idx] = ~((better & (gain < CONVERGED)) | (damping[idx] > MAX_DAMPING))

    # Sandwich. The estimate solves J_s^T Q M e = 0, with J_s the rms-scaled Jacobian, Q = W^T W and M zeroing the
    # unweighted pixels, so its covariance is bread (J_s^T Q M R M Q J_s) bread with bread = (J_s^T Q J_s)^-1
    bread = np.linalg.pinv(j.transpose(0, 2, 1) @ j)
    scaled = gaussians(p, dx, dy)[1][:, :, varied] / noise[:, :, None]
    weighted = np.einsum('mn,Nnq->Nmq', whiten.T @ whiten, scaled) * np.isfinite(noise)[:, :, None]
    covariance = np.zeros((n_problems, 6 * k, 6 * k))
    covariance[:, varied[:, None] & varied[None, :]] = (bread @ (weighted.transpose(0, 2, 1) @ (correlation @ weighted))
                                                        @ bread).reshape(n_problems, -1)
    return p, covariance, chi2_fit


# ============================================================================
# FITTING AN IMAGE
# ============================================================================

def window(shape, xs, ys, half):
    """
    The box spanning every given pixel's fit window, clipped to the image.

    Returns
    -------
    wy, wx : ndarray of int
        The box's pixel rows and columns.
    dx, dy : ndarray of int, shape (n,)
        Offsets from its corner, flattened.
    x_lo, y_lo : int
        Its corner.
    """
    x_lo, x_hi = max(min(xs) - half, 0), min(max(xs) + half, shape[1] - 1)
    y_lo, y_hi = max(min(ys) - half, 0), min(max(ys) + half, shape[0] - 1)
    wy, wx = np.mgrid[y_lo:y_hi + 1, x_lo:x_hi + 1]
    return wy, wx, (wx - x_lo).ravel(), (wy - y_lo).ravel(), x_lo, y_lo


def pixel_positions(position, shape, wcs=None, margin=0):
    """
    Pixel positions (0-based) from pixels or the sky, each checked to lie at least margin pixels inside the image.

    Parameters
    ----------
    position : tuple of array_like, or astropy SkyCoord
        (x, y) in pixels, or sky positions (then wcs is needed).
    shape : tuple
        Image shape (ny, nx).
    wcs : astropy WCS or None
    margin : int

    Returns
    -------
    x, y : ndarray of float

    Raises
    ------
    ValueError
        If any position lies outside the image (or within margin of its edge).
    """
    if hasattr(position, 'frame'):                               # an astropy SkyCoord
        if wcs is None:
            raise ValueError("sky positions need the image's WCS")
        x, y = wcs.celestial.world_to_pixel(position)
    else:
        x, y = position
    x, y = np.atleast_1d(np.asarray(x, float)), np.atleast_1d(np.asarray(y, float))
    outside = ~(np.isfinite(x) & np.isfinite(y) & (np.round(x) >= margin) & (np.round(x) <= shape[1] - 1 - margin)
                & (np.round(y) >= margin) & (np.round(y) <= shape[0] - 1 - margin))
    if outside.any():
        listed = ", ".join(f"{i} ({x[i]:.1f}, {y[i]:.1f})" for i in np.flatnonzero(outside)[:10])
        raise ValueError(f"{outside.sum()} position(s) outside the image of {shape[1]} x {shape[0]} pixels "
                         f"(or within {margin} pixels of its edge): {listed}")
    return x, y


def describe(p, covariance, x_lo, y_lo, beam_cov, size_floor, fixed_shape=False):
    """
    Catalogue columns of fitted components: p (N, 6) and covariance (N, 6, 6) in a window with corner x_lo, y_lo.
    With the shape fixed, chi2_size is NaN (the shape was not measured).
    """
    c_obs = np.linalg.inv(np.stack([np.stack([p[:, 3], p[:, 4]], -1), np.stack([p[:, 4], p[:, 5]], -1)], -2))
    fwhm_major, fwhm_minor, pa = shape_of(c_obs)
    chi2_size = (np.full(len(p), np.nan) if fixed_shape
                 else size_chi2(c_obs, covariance[:, 3:, 3:], beam_cov, size_floor))
    return {'x': p[:, 1] + x_lo, 'y': p[:, 2] + y_lo, 'sx': np.sqrt(covariance[:, 1, 1]),
            'sy': np.sqrt(covariance[:, 2, 2]), 'peak': p[:, 0], 'fwhm_major': fwhm_major, 'fwhm_minor': fwhm_minor,
            'pa': pa, 'chi2_size': chi2_size, 'c_obs': c_obs, 'cov_precision': covariance[:, 3:, 3:]}


def fit_weights(sigma, wy, wx, labels, own, region):
    """
    The rms over each window, infinite (zero weight) on the pixels left out.

    region 'box' leaves out pixels of islands other than own; 'island' keeps only own's pixels. labels None keeps
    every pixel.
    """
    noise = sigma[wy, wx] if np.ndim(sigma) else np.full(wy.shape, float(sigma))
    if labels is None:
        return noise
    if region not in ('box', 'island'):
        raise ValueError(f"region must be 'box' or 'island', got {region!r}")
    isl, own = labels[wy, wx], np.asarray(own)
    own = own[:, None] if own.ndim else own                       # one island per window row in a batch
    excluded = (isl != own) if region == 'island' else ((isl != 0) & (isl != own))
    return np.where(excluded, np.inf, noise)


def start_parameters(image, x, y, x_lo, y_lo, beam, peak, shape):
    """
    Starting (S, x0, y0, a, b, c) of each Gaussian, x0, y0 relative to its window's corner (x_lo, y_lo).

    peak defaults to the image at the nearest pixel, shape (bmaj, bmin in pixels, pa in degrees East of North,
    one tuple for all or one row each) to the beam.
    """
    if peak is None:
        peak = image[np.round(y).astype(int), np.round(x).astype(int)]
    shape = np.broadcast_to(np.asarray(beam if shape is None else shape, float), (len(x), 3))
    precision = np.linalg.inv(np.stack([beam_covariance(*row) for row in shape]))
    return np.column_stack([np.broadcast_to(peak, len(x)), x - x_lo, y - y_lo,
                            precision[:, 0, 0], precision[:, 0, 1], precision[:, 1, 1]])


def figure_arrays(image, p, x_lo, y_lo, weighted):
    """
    Data, model, pixels used and the fit window's mask over the fit window padded by its own half-side (clipped to
    the image), and that region's corner: what fit_cutout_figure draws.

    p (k, 6) is relative to the fit window's corner (x_lo, y_lo); weighted (ny, nx) marks the pixels the fit used.
    """
    ny, nx = weighted.shape
    pad_x, pad_y = nx // 2, ny // 2
    x0, x1 = max(x_lo - pad_x, 0), min(x_lo + nx + pad_x, image.shape[1])
    y0, y1 = max(y_lo - pad_y, 0), min(y_lo + ny + pad_y, image.shape[0])
    wy, wx = np.mgrid[y0:y1, x0:x1]
    model = gaussians(p[None], (wx - x_lo).ravel(), (wy - y_lo).ravel())[0][0].reshape(wy.shape)
    inside = np.zeros(wy.shape, dtype=bool)
    inside[y_lo - y0:y_lo - y0 + ny, x_lo - x0:x_lo - x0 + nx] = True
    used = np.zeros(wy.shape, dtype=bool)
    used[inside] = weighted.ravel()
    return image[y0:y1, x0:x1], model, used, inside, x0, y0


def finish(out, wcs, plot, panels, figures):
    """Sky positions when there is a WCS, and the cutout figures when asked for (figures: (stem, data, ...) each)."""
    if wcs is not None:
        out['ra'], out['dec'] = wcs.celestial.pixel_to_world_values(out['x'], out['y'])
    if plot:
        try:
            from .plot import fit_cutout_figure
        except ImportError:
            from plot import fit_cutout_figure
        for stem, *arrays in figures:
            fit_cutout_figure(stem, *arrays, panels=panels, wcs=wcs)
    return out


def fit_at(image, sigma, noise_model, position, beam, peak=None, shape=None, fix_shape=False, half_width=1.0,
           size_floor=0.01, labels=None, own=None, region='box', wcs=None, plot=None,
           panels=('data', 'model', 'residual')):
    """
    One Gaussian fitted at each given position, all in one batch, each in its own window.

    Parameters
    ----------
    image : ndarray, shape (ny, nx)
    sigma : float or ndarray, shape (ny, nx)
        rms, a value or a map.
    noise_model : NoiseModel
    position : tuple of array_like, or astropy SkyCoord
        Starting positions: (x, y) in pixels, or sky positions with wcs. Each window centres on the nearest pixel
        and must lie inside the image.
    beam : tuple
        (bmaj, bmin) in pixels and bpa in degrees East of North: the window size, the size test's reference and the
        default starting shape.
    peak, shape : array_like or None
        Starting peaks, and starting shapes (bmaj, bmin in pixels, pa in degrees; one for all or one row each).
        None starts from the image at the nearest pixel and from the beam.
    fix_shape : bool
        Fit peak and position only, the shape held at its start (the beam, or shape); chi2_size is then NaN.
    half_width : float
        Window half-side, in BMAJ.
    size_floor : float
        See size_chi2.
    labels, own : ndarray of int or None
        Island labels (0 outside islands) and each position's own island, for region.
    region : str
        'box': every pixel of the window, other islands' at zero weight (the default). 'island': only own's
        pixels, as PyBDSF.
    wcs : astropy WCS or None
        Needed for sky positions; adds ra, dec (deg) to the output and labels the figures in arcsec.
    plot : str or None
        Off by default. A stem, under plots/, for one cutout figure per position: {plot}_{index}. Each shows the
        fit window (dashed) padded by its own half-side.
    panels : tuple of str
        Any of 'data' (with the fitted FWHM ellipse), 'model' and 'residual', in order.

    Returns
    -------
    dict of ndarray
        x, y, sx, sy (pixels), peak, fwhm_major, fwhm_minor (pixels), pa (deg), chi2_size, chi2_fit (weighted
        chi2 per weighted pixel), and ra, dec with wcs; c_obs (N, 2, 2) and cov_precision (N, 3, 3), the fitted
        covariance and the error of its inverse, to repeat the size test against another beam with size_chi2.
    """
    beam_cov = beam_covariance(*beam)
    half = int(np.ceil(half_width * beam[0]))
    x, y = pixel_positions(position, image.shape, wcs, margin=half)
    cx, cy = np.round(x).astype(int), np.round(y).astype(int)
    dy, dx = (a.ravel() for a in np.mgrid[-half:half + 1, -half:half + 1])
    rows, cols = cy[:, None] + dy, cx[:, None] + dx
    noise = fit_weights(sigma, rows, cols, labels, own, region)
    start = start_parameters(image, x, y, cx, cy, beam, peak, shape)
    whiten, correlation = noise_model.matrices(dx, dy)
    data = image[rows, cols]
    free = FIXED_SHAPE if fix_shape else None
    p, covariance, chi2_fit = fit(data, noise, start[:, None, :], whiten, correlation, dx, dy, free)
    out = describe(p[:, 0], covariance, cx, cy, beam_cov, size_floor, fix_shape)
    out['chi2_fit'] = chi2_fit / np.isfinite(noise).sum(axis=1)
    side = 2 * half + 1
    figures = []
    if plot:
        # p is relative to each window's centre pixel; figure_arrays wants it relative to the window's corner
        corner = p[:, 0].copy()
        corner[:, 1:3] += half
        figures = [(f"{plot}_{i}", *figure_arrays(image, corner[[i]], cx[i] - half, cy[i] - half,
                                                  np.isfinite(noise[i]).reshape(side, side)),
                    {k: out[k][[i]] for k in ('x', 'y', 'fwhm_major', 'fwhm_minor', 'pa')}, beam)
                   for i in range(len(x))]
    return finish(out, wcs, plot, panels, figures)


def fit_group(image, sigma, noise_model, position, beam, peak=None, shape=None, fix_shape=False, half_width=1.0,
              size_floor=0.01, labels=None, own=None, region='box', span=None, wcs=None, plot=None,
              panels=('data', 'model', 'residual')):
    """
    Several Gaussians fitted jointly, for a blend or a complex source: one starting position per Gaussian (with
    optional peaks and shapes, one row each), in one window spanning all their windows.

    As fit_at, with own a single island label, plot one figure ({plot}) of the whole window, and span an optional
    (xs, ys) of further pixels the window must cover (to compare one Gaussian against two over the same pixels).

    Returns
    -------
    columns : dict of ndarray
        As fit_at, one entry per Gaussian; chi2_fit per weighted pixel of the window.
    chi2 : float
        Weighted chi2 of the window.
    n_pixels : int
        Weighted pixels.
    """
    beam_cov = beam_covariance(*beam)
    half = int(np.ceil(half_width * beam[0]))
    xs, ys = pixel_positions(position, image.shape, wcs)
    corners = (np.round(np.r_[xs, span[0]] if span else xs).astype(int),
               np.round(np.r_[ys, span[1]] if span else ys).astype(int))
    wy, wx, dx, dy, x_lo, y_lo = window(image.shape, *corners, half)
    noise = fit_weights(sigma, wy, wx, labels, own, region).ravel()
    start = start_parameters(image, xs, ys, x_lo, y_lo, beam, peak, shape)
    whiten, correlation = noise_model.matrices(dx, dy)
    p, covariance, chi2_fit = fit(image[wy, wx].ravel()[None], noise[None], start[None], whiten, correlation, dx, dy,
                                  FIXED_SHAPE if fix_shape else None)
    blocks = np.stack([covariance[0, 6 * i:6 * i + 6, 6 * i:6 * i + 6] for i in range(len(xs))])
    n_pixels = int(np.isfinite(noise).sum())
    out = describe(p[0], blocks, x_lo, y_lo, beam_cov, size_floor, fix_shape)
    out['chi2_fit'] = np.full(len(xs), chi2_fit[0] / n_pixels)
    figures = []
    if plot:
        figures = [(plot, *figure_arrays(image, p[0], x_lo, y_lo, np.isfinite(noise).reshape(wy.shape)),
                    {k: out[k] for k in ('x', 'y', 'fwhm_major', 'fwhm_minor', 'pa')}, beam)]
    return finish(out, wcs, plot, panels, figures), float(chi2_fit[0]), n_pixels
