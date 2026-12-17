# AstKAT

Astrometric calibration for multi-epoch radio images.

AstKAT finds the sources common to a set of epoch images and fits all of their positions at once. It measures how far each epoch is shifted and how large the position errors really are. You then use the per-epoch shifts to correct the positions of a target, such as a moving jet knot, and get honest uncertainties on them.

## The model

Every detection $i$, of source $j$ in epoch $e$, is fitted at once as

$$\mathbf{x}_i = \boldsymbol{\mu}_j + \boldsymbol{\tau}_e + \mathbf{n}_i ,$$

where $\boldsymbol{\mu}_j$ is the source's true position and $\boldsymbol{\tau}_e$ the epoch's translation (the translations sum to zero, so the frame is set by the sources). Along each axis of the epoch's restoring beam, of variance $v$, the noise $\mathbf{n}_i$ has variance

$$\sigma^2 = \left[\left(\frac{A}{\mathrm{SNR}_i}\right)^2 + B^2\right] v', \qquad v' = v^{\alpha}\,(v_{\min} v_{\max})^{(1-\alpha)/2} ,$$

so the error falls as $1/\mathrm{SNR}$ to a systematic floor $B$, both in units of the beam, and $\alpha$ sets how far the noise follows the beam's shape (1 beam-shaped, 0 round).

**Position classification.** Each detection is an inlier or an outlier $\lambda$ times wider, a fraction $f$ of them outliers. With $\mathbf{r}_i = \mathbf{x}_i - \boldsymbol{\mu}_j - \boldsymbol{\tau}_e$ and $\Sigma_i$ the covariance above,

$$\mathcal{L}_i = (1-f)\,\mathcal{N}(\mathbf{r}_i;\,\Sigma_i) + f\,\mathcal{N}(\mathbf{r}_i;\,\lambda^2\Sigma_i), \qquad P^{\mathrm{out}}_i = \frac{f\,\mathcal{N}(\mathbf{r}_i;\,\lambda^2\Sigma_i)}{\mathcal{L}_i} ,$$

$P^{\mathrm{out}}_i$ averaged over the posterior.

**Flux density classification.** $\mathrm{SNR}_i = S_j(1+g_e)/\mathrm{rms}_i$ comes from each source's fitted true peak $S_j$ and each epoch's flux scale $g_e$. With $S' = S_j(1+g_e)$, $\sigma_p^2 = (k\,\mathrm{rms}_i)^2 + (f_{\mathrm{frac}} S')^2$ and $\Phi$ the normal CDF, each source in each epoch is one of

| Outcome | Likelihood |
|---|---|
| Measured, peak $p_i \geq T\,\mathrm{rms}_i$ | $\mathcal{N}(p_i;\,S',\,\sigma_p)$ |
| Detected, $p_i < T\,\mathrm{rms}_i$ | $\Phi\!\left(\frac{T\,\mathrm{rms}_i - S'}{\sigma_p}\right) - \Phi\!\left(\frac{t\,\mathrm{rms}_i - S'}{\sigma_p}\right)$ |
| Not detected | $\Phi\!\left(\frac{t\,\mathrm{rms}_e - S'}{\sigma_p}\right)$ |

so faint detections and non-detections are censored rather than biasing $S_j$ high. $T$ is `MCMC.flux_censor_snr`, $t$ is `MCMC.detection_censor_snr`, and the two censored outcomes also happen with a small probability for any other reason (`MCMC.detection_floor`).

Differential aberration is removed first. Positions, translations, flux densities and every noise parameter are sampled together by MCMC, and the translations $\boldsymbol{\tau}_e$, with their uncertainties, correct a target's positions.

## Install

Requires Python 3.10 or later.

```bash
pip install "astkat[extraction] @ git+https://github.com/AKHughes1994/AstKAT.git"
```

Or clone the repository and run `pip install ".[extraction]"` inside it. Clone it if you want the [example script](#try-it-on-simulated-data), as pip doesn't install `examples/`.

`[extraction]` adds [PyBDSF](https://pybdsf.readthedocs.io), an alternative to AstKAT's own source finder (the default), which needs nothing extra. It compiles Fortran and C code, so it needs `gfortran` and Boost first:

```bash
sudo apt install gfortran libboost-python-dev libboost-numpy-dev   # Debian / Ubuntu
```

If PyBDSF won't build, `conda install -c conda-forge bdsf` usually works. Without `[extraction]` every step runs with AstKAT's own finder; choose PyBDSF with `astkat init -e pybdsf`, or `EXTRACTION.method: pybdsf`.

## Quickstart

Put your epoch images (FITS, one per epoch) in a folder. Then, from a new, empty project directory:

```bash
astkat init -i /path/to/images -n myfield   # set up the project and stack a deep image
astkat extract                              # find sources in every epoch (PyBDSF or AstKAT's finder)
astkat filter                               # keep point sources
astkat match                                # cross-match sources between epochs
astkat fit                                  # joint fit (several minutes)
astkat offsets                              # shift of every epoch, with uncertainties
astkat target my_target.txt                 # correct a target's positions
```

Run every step from the project directory. Each step reads what the previous one wrote there.

| Step | What it does |
|---|---|
| `init` | Creates the project folders and `astkat_files/astkat.yaml`, and stacks the epochs into a deep image. That image is the reference list of sources. |
| `extract` | Finds the sources in every epoch and in the deep image, with PyBDSF or AstKAT's own finder (`EXTRACTION.method`). Both write the same catalogue. |
| `filter` | Keeps sources that look like point sources. |
| `match` | Matches each epoch's sources to the reference list, then keeps sources that are seen often enough, point-like and not variable. |
| `fit` | Fits every position at once: the true source positions, a shift for each epoch, and how the position errors depend on SNR. |
| `offsets` | Works out the shift of every epoch, with its uncertainty. |
| `target` | Applies those shifts to your target's positions, with full uncertainties. |

Useful options (`astkat <command> -h` lists them all):
- `astkat init -d deep.fits` uses a deep image you already have instead of stacking.
- `astkat init --no-stack` builds no deep image and uses one epoch as the reference instead.
- `astkat fit -y` replaces an existing fit without asking.
- `astkat fit -n` keeps the existing fit and only redraws its figures.
- `astkat stack` rebuilds the deep image of an existing project.

### Target file

`astkat target` takes a text table of your target's measurements, one row per epoch, separated by spaces, tabs or commas:

```
flux rms ra dec bmaj bmin bpa time
0.35 0.05 190.325439973721 38.116708592094 8.622653 6.326764 -5.7641 1994-09-20T03:00:00.000
0.35 0.05 190.324719135707 38.116964333025 10.457242 8.292177 -65.4843 1994-09-21T03:00:00.000
```

| Column | Meaning |
|---|---|
| `flux` | Peak flux density, in the same units as `rms` |
| `rms` | Image noise at the target |
| `ra`, `dec` | Measured position, in decimal degrees or sexagesimal (`17h27m43.3s -16d12m19.3s`) |
| `bmaj`, `bmin`, `bpa` | *Optional.* The beam for that measurement: major and minor axes in arcsec (or set `--beam-unit arcmin` or `deg`), position angle in degrees. Leave them out and each row uses its epoch's beam. |
| `time` | Observation time, ISO-8601 or MJD. It must be within 12 hours of an epoch in the project; change that with `--match-tolerance-hours`. |

- The header row is optional. Without one, the columns must come in the order above, with either all 8 or just `flux rms ra dec time`.
- Common header names also work, such as `peak_flux`, `local_rms`, `maj`/`min`/`pa` or `mjd`.
- *Optional* systematic columns add your own position error to a row; see [Systematic errors](#systematic-errors).

### Systematic errors

Give a row its own systematic position error, such as the scatter from a confusion Monte Carlo, and `astkat target` adds it to the fitted noise model. The columns are in arcsec (`sys_cov` in arcsec²). They need a header row, and `NaN` counts as zero.

| Columns given | Option | Each row's measurement error |
|---|---|---|
| none | – | Fitted noise model: SNR term and floor B |
| `sys_ra`, `sys_dec` (and optional `sys_cov`, default 0) | – | Noise model + systematic |
| `sys_ra`, `sys_dec` | `--floor-only` | Floor B + systematic; rows without a systematic keep the full noise model |
| `sys_ra_lo`, `sys_ra_hi`, `sys_dec_lo`, `sys_dec_hi` | – | Noise model + systematic, with the mean of each lo/hi pair in the covariance; also writes lower and upper errors |
| all four sides and `sys_ra`, `sys_dec` | – | As above, but the covariance uses `sys_ra`, `sys_dec` |
| any of the above | `--no-systematic` | Systematic columns ignored, same as none |

- Use the default when the systematic holds only the extra error, for example confusion measured without thermal noise. Use `--floor-only` when it already holds the thermal noise, for example a Monte Carlo that injects sources into the real image. Otherwise the noise is counted twice.
- `--floor-only` works with the asymmetric columns too. Without systematic columns, or together with `--no-systematic`, it is an error.
- Asymmetric sides need all four columns. The covariance stays symmetric. The results gain `RA_err_lo/hi`, `Dec_err_lo/hi` (towards lower and higher RA or Dec) and `Radial_offset_err_lo/hi` (towards and away from the reference). Each side is added in quadrature to the rest of the error. The reference itself stays symmetric.

## Outputs

| Folder | Contents |
|---|---|
| `results/` | `fit_summary.txt`; `offsets_translations_allepochs.csv` (the shift of each epoch); `target_<name>.csv` (corrected target positions) and its covariance; `matched_catalog_<project>.npz` (the matched sources) |
| `plots/` | Diagnostic figures (PNG and PDF) for the fit, the offsets and the target |
| `extract_files/` | Source catalogue for each epoch and the deep image (PyBDSF's columns, from either finder) |
| `astkat_files/` | `astkat.yaml` (the project settings) and intermediate catalogues |
| `logs/` | A log of each step |

## Settings

`astkat init` writes `astkat_files/astkat.yaml`, and a comment in it explains every setting. The ones most often changed are below. The defaults assume MeerKAT; for another telescope, change `MCMC.observatory_location`.

**Stacking** (`init`, `stack`)
- `BOOKKEEPING.stack_min_epochs`: stacking starts from a core of this many epochs whose beams are most alike. All epochs are stacked if there are fewer.
- `BOOKKEEPING.stack_beam_growth`: further epochs are added while they widen the stack's common beam by at most this fraction of its area (default 0.15). Raise it for a deeper but less sharp image.

**Source finding** (`extract`)
- `EXTRACTION.method`: `astkat`, AstKAT's own finder (default), or `pybdsf`. Their settings are in `FINDER` and `PYBDSF`. Projects made before `EXTRACTION` existed keep PyBDSF.
- `EXTRACTION.snr_threshold`: the detection threshold, in sigma, for either finder.
- `EXTRACTION.drop_failed`: false (default) stops `extract` after the other images if the finder fails on any, listing them; true drops their epochs from the project instead.
- `FINDER.fit`: `wls` (default) weights pixels independently, as PyBDSF; `gls` uses the measured noise correlation, but on real images its positions follow CLEAN's model and scatter more. Errors account for the correlated noise either way.

**Matching** (`match`)
- `THRESHOLDS.match_threshold`: the matching region, an ellipse shaped like the beam with semi-axes this many times BMAJ and BMIN. The default, 0.75, is 1.5 times the beam.
- `THRESHOLDS.ambiguous_fraction`: a source that's ambiguous or blended with a neighbour (marked `S_Code A`) in more than this share of its epochs is dropped, as it's probably two sources that can't be told apart.
- `THRESHOLDS.epoch_min`: the number of epochs a source must appear in to be used.

**Fit** (`fit`)
- `MCMC.snr_term`: how the position error depends on SNR. The default, `fixed`, is the textbook error, which falls as A / SNR. Two more flexible forms are there for when the data need them:
  - `power`, A SNR^−β, fits the slope β.
  - `broken` follows 1 / SNR above a fitted break SNR and lets the slope change below it.

  A full description of the noise model and the SNR terms is coming soon in a separate document.
- `MCMC.flux_censor_snr` and `MCMC.detection_censor_snr`: peaks at or above `flux_censor_snr` (in rms) are fitted as measured. Fainter detections are only known to lie between the two thresholds, and non-detections below `detection_censor_snr`. That keeps faint sources from biasing the fitted fluxes high.
- `MCMC.correct_differential_aberration`: on by default for real data, and always off for simulated data.

## Try it on simulated data

`astkat simulate` makes epoch images with known errors, so you can check that AstKAT recovers them. Choose what it makes with `--mode`:

| Mode | Makes | Tests |
|---|---|---|
| `noise` (default) | Realistic images with beam-correlated noise. The position errors come from the source finder's own fitting. | The whole pipeline on realistic data |
| `flat` | Noise-free images with every error injected directly: SNR term, floor, outliers and flux errors | Extraction, matching and the fit, against known values |
| `catalogue` | The matched catalogue directly, skipping extraction and matching | The fit on its own |
| `reference` | Like `noise`, but one epoch per real image you give it. Each epoch takes its image's pixel scale, phase centre, frequency, date and beam, plus noise with that image's own rms and correlation, measured as the source finder measures them. | The whole pipeline on noise like your own data |
| `target` | A moving target in an existing project's epochs, written for `astkat target`. Run it after `astkat offsets`, from the project directory. | Target correction |

```bash
astkat simulate --mode flat -i 100 -o images   # 100 epochs into images/
astkat simulate --mode reference --reference /path/to/images
astkat simulate -h                             # every option: injected errors, seeds, target motion, ...
```

In `reference` mode:
- `--reference` takes FITS files or folders (deep `*_stacked.fits` images are skipped). Only the most common frequency band is used.
- Each image's noise is measured as the source finder does it: emission masked, within the primary beam's half-power radius, or `--noise-radius` degrees.
- `--reference-region` measures it in a box instead: a centre (RA Dec, colon-separated, or 0-based pixel x y) and a side length in pixels, e.g. `"17:27:43.3 -16:12:04 400"`. Pick a box with no sources in it. Each side must be at least 4 × `--max-lag` beam widths.
- The image size still comes from `-s`, so true pixel positions match the other modes.
- `plots/simulate_reference_noise/` shows each image's noise box and its noise correlation, real against simulated. `plots/simulate_reference_noise` compares their widths for every epoch.

`noise` and `reference` modes inject no outliers. After `astkat init`, set `MCMC.enable_outlier_mixture: false` in `astkat_files/astkat.yaml`.

[`examples/run_simulation.sh`](examples/run_simulation.sh) runs the whole pipeline end to end and also recovers a simulated moving target. The settings at its top choose the mode and the injected errors. Run it from an empty directory:

```bash
mkdir sim && cd sim && bash /path/to/AstKAT/examples/run_simulation.sh
```

To stop partway, add `exit 0` after the step you want to end on. The script deletes earlier results when it starts, so to carry on afterwards, run the remaining `astkat` commands by hand from the same folder.

### Comparing fitted and injected values

On simulated data, AstKAT finds the simulator's truth files and compares them with what it fitted, with nothing extra to run. The injected values appear in these plots, as dashed lines or grey open squares:

| Plot (`plots/`) | Fitted against injected |
|---|---|
| `fit_corner`, `fit_chains` | Noise-model parameters (A, B, outlier fraction, flux errors, ...) |
| `fit_flux_scales` | Flux scale of each epoch |
| `offsets_truth` | Shift of each epoch, with χ = (fitted − injected) / σ |
| `offsets_truth_sources` | Source positions and peak flux densities, against injected SNR |
| `offsets_completeness` | Fraction of sources detected against SNR, with the detection model the fit assumes |
| `target_<name>` | Corrected target track against the true track |

The same comparison appears as numbers:
- the `truth` column in `results/fit_summary.txt`;
- `results/offsets_summary.txt`;
- `results/target_<name>_summary.txt`.
