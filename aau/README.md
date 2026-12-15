# ATLAS–Aliqa Uma (AAU) stream-membership pipeline

> The general guides are in [`../docs/`](../docs/). [pipeline.md](../docs/pipeline.md) covers the notebooks,
> [stream-module-pattern.md](../docs/stream-module-pattern.md) the `aau_*.py` modules, and
> [scripts-reference.md](../docs/scripts-reference.md) the shared code. This file covers the AAU-specific
> choices and results.

This folder runs the GD-1 stream-membership workflow on AAU. It fits two data
sets with the same model code, so the comparison shows what the newer framework
adds:

| | `gaia20p5` ("2025-style") | `full` |
|---|---|---|
| Stars | In Gaia DR3 with G < 20.5 and proper motions (DES photometry used for the CMD cut) | All DES DR2 stars to g₀ < 23.5; Gaia PMs where they exist |
| Photometry in the model | None (hard isochrone cut only) | Background CMD flow p(g₀, r₀ \| φ₁), stream `IsochroneCMD` (Kroupa LF), magnitude-limit selection function |
| Notebook | `4a-svi_gaia_G20p5.ipynb` | `4b-svi_full_DES.ipynb` |

Both runs use the same frame, region, knots, off-track lattice and four-stage
fitting sequence. That sequence is the current stream-membership model: a
per-star joint mixture likelihood, analytic convolution of each star's PM/RV
errors (no per-star latents, one ELBO particle), and GP-correlated off-track node weights. Notebooks 4a and 4b are the same file with a different `DATASET`.

## Run folders (2026-12-06)

The pipeline code (`aau_*.py`) is shared; each Gaia release has its own run folder with the
notebooks (0-6) and everything they write:

```
aau/dr4_run_fiducial/   notebooks/  data/  svi_results/  figures/   Gaia DR4 (gaiadr4.gaia_source, gaiadr4.qso_candidates, gaiadr4.gaia_crf4)
aau/dr3_run_fiducial/   notebooks/  data/  svi_results/  figures/   Gaia DR3 (gaiadr3.gaia_source, gaiadr3.qso_candidates, gaiadr4.gaia_crf4 by position)
aau/shared_raw/            DES DR2 chunks and S5 tables, linked into each run's data/raw
```

Open the notebooks from `<run>/notebooks`. Their first cell sets `AAU_WORK_DIR` to the run folder
before importing `aau_config`, which then takes `GAIA_RELEASE` from the folder name ("dr3..." -> DR3,
otherwise DR4; `AAU_GAIA_RELEASE` overrides). Scripts that import `aau_config` without setting
`AAU_WORK_DIR` use `dr4_run_fiducial`.

## Folder layout

```
stream-models/
  scripts/                  shared stream-modeling helpers (initialize_stream, svi_helpers, ...), imported as-is
  data/                     external catalogs (GD-1 members for the comparison figure; not in git)
  aau/
    aau_config.py           everything AAU-specific: paths, frame, cuts, knots, steps
    aau_data.py             Gaia + DES queries, crossmatch, stream-frame PMs
    aau_select.py           the two data sets (replaces the CATS steps)
    aau_isochrone.py        DECam isochrone + distance-modulus polynomial
    aau_models.py           model construction on top of initialize_stream (with fixes, see below)
    aau_plots.py            thin wrapper around the shared scripts/svi_plots.py
    static/aau_track_li21.json   Li+21 frame and track (from galstreams)
    dr4_run_fiducial/ dr3_run_fiducial/       one pipeline run per Gaia release: notebooks/0 ... 6, data/, svi_results/, figures/
    shared_raw/             DES and S5 downloads shared by both runs
    tests/make_mock_aau.py  mock data for a no-network test run
```

`aau/` has to sit next to `scripts/`, because it imports `../scripts`.

## Setup

Use the same environment as GD-1: thalweg (formerly stream-membership), jax, numpyro, flowjax,
gala, and cmasher (cats is not needed). Add:

```bash
pip install astroquery astro-datalab      # step 0
pip install isochrones                     # step 1 (MIST); ugali also works as a fallback
```

Logins are read from your own config, and no passwords are written in the
notebooks:
- **Gaia:** optional. Credentials go in `~/.gaia/archive.login` (one line for the user, one for the password).
- **DES (Astro Data Lab):** run `datalab login` once, or set `DATALAB_USER` and `DATALAB_PASSWORD`.

## Steps

Run the notebooks from `aau/<run>/notebooks/` in order.

| # | Notebook | What it does | Output |
|---|---|---|---|
| 0 | `0-download_data` | Gaia queries (2° chunks, async, no parallax cut, same columns as GD-1 plus `pmra_pmdec_corr`). DES DR2 queries through Data Lab (1° chunks, `extended_class_coadd <= 1`, `mag_auto_g < 24.2`). Includes a schema check and a one-chunk test first. | `data/raw/{gaia,des}/*.fits` |
| 1 | `1-generate_isochrone` | Dotter isochrone in DES g, r through ugali (`ISOCHRONE_MODEL = "dotter"`; "mist" is the alternative) at `ISO_FEH`, `ISO_AGE_GYR` ([Fe/H] = −2.2, 12.5 Gyr), trimmed to the monotonic MS→SGB→RGB branch. Also fits a degree-2 distance-modulus polynomial to the Li+21 distances. Needs internet the first time (MIST grids). | `data/aau_isochrone_decam.json` |
| 2 | `2-combine_and_select` | Cleans DES (PSF mags, MAG_AUTO fallback, SFD dereddening with R_g = 3.186, R_r = 2.140) and crossmatches Gaia within 1″. Then removes DES stars matched to a Gaia source whose parallax is more than 2σ above 0.25 mas, i.e. ϖ − 2σ_ϖ > 0.25 (`GAIA_PARALLAX_MAX`, `GAIA_PARALLAX_NSIG`; unmatched stars and 2-parameter sources are kept). Computes stream-frame PMs with propagated errors, then builds both data sets. Plots the footprint coverage and diagnostics. | `data/aau-gaia-des-combined.fits`, `data/aau_dataset_{gaia20p5,full}.pkl` |
| 3 | `3-pretrain_bkg_cmd_flow` | Trains the background CMD flow on the `full` bkg_data, using the same flow as GD-1 (MAF + RQ splines, L8_W50_D2). | `data/flow/aau_bkg_cmd_flow{.eqx,_meta.json}` |
| 4a | `4a-svi_gaia_G20p5` | Stages 1–4 on the Gaia G<20.5 set. | `svi_results/gaia20p5/` |
| 4b | `4b-svi_full_DES` | Stages 1–4 on the full DES set, with the CMD terms. | `svi_results/full/` |
| 5 | `5-compare_datasets` | Compares the two runs: summary table, members vs magnitude, linear density, fitted tracks and widths, sky maps, and membership for stars in both sets. | `figures/compare_*.png` |

The stages in 4a and 4b follow the GD-1 `svi_runs` notebook:

1. **Background** on `bkg_data`, which is run_data outside ±0.6° of the Li+21 track.
2. **Stream + contamination** on `stream_data`, which is inside the corridor and within `sqrt(0.5² + (2σ)²)` mas/yr of the Li+21 PM track. The contamination component (`scripts/contamination.py`, shared with GD-1) models the background stars that pass this selection: uniform in φ₂ inside the corridor, uniform in each PM inside the star's own selection window (`ErrorWindowUniform` in `aau_models.py`, because the PM cut depends on the star's error), uniform in RV inside the ±`RV_MAX_DEV` window, a φ₁ density started from the Stage 1 background, and the background CMD flow for the full data set. Its weight has a Dirichlet(`CONTAM_PRIOR`) prior and starts at a sideband estimate (`aau_select.sideband_contamination`, which accounts for the region edges and the object masks). Only Stage 2 uses it; Stages 3/4 take the stream parameters. `USE_CONTAMINATION = False` turns it off, and the result files carry a `_contam…` tag.
3. **Background + stream** on `run_data`. By default everything is frozen except `mixture-probs`; `STAGE3_FREE_ALL = True` in `aau_config.py` frees every parameter (started from Stages 1/2, saved under an `_allfree` name).
4. **+ off-track**, with Stage 3 frozen except the `stream:phi2:*` sites. It uses a diamond lattice with `OFFTRACK_DX` spacing, keeps only nodes within `OFFTRACK_MAX_TRACK_DPHI2 = 3°` of the Li+21 track, and puts a GP prior on the node log-weights and on the node kinematics (`OFFTRACK_OPTS`, same as the GD-1 notebook). `OFFTRACK_N_SIGMA` and `OFFTRACK_TRACK_SCALE_MAX_FACTOR` set how far the node kinematics can move from the stream track and how wide they can get, in units of the Stage 2/3 stream dispersion. Set `weight_prior` to `"softmax"` or `"dirichlet"` for the older priors; the Stage 4 file name records the prior, its length scale and the band.

**Notebook 6 (`6-post_svi_analysis`)** analyzes a finished 4a or 4b run (`DATASET` at the top) without refitting. `aau_results.load_run` rebuilds the models and loads the cached fits listed in `summary_<DATASET>.pkl`. The notebook then uses the shared `scripts/svi_analysis.py` (also used by GD-1) for the linear density, the kinematic tracks with uncertainty bands, the intrinsic widths and velocity dispersions (km/s, split at the ATLAS/Aliqa Uma kink), membership checks and a density power spectrum. Tables and splines are written to `svi_results/<DATASET>/analysis/`.

Every stage caches its fit under a `_conv` name in
`svi_results/<DATASET>/`. Delete a file to refit that stage.

## Test run on mock data (no network)

This runs every notebook except 0 on mock data with a few SVI steps per stage.
It only checks that the code runs. Nothing is written into `aau/` itself.

```bash
cd stream-models/aau
export AAU_WORK_DIR=/tmp/aau_mock AAU_SMOKE_TEST=1
python tests/make_mock_aau.py
cd notebooks
for nb in 1-generate_isochrone 2-combine_and_select 3-pretrain_bkg_cmd_flow \
          4a-svi_gaia_G20p5 4b-svi_full_DES 5-compare_datasets; do
  jupyter nbconvert --to notebook --execute $nb.ipynb --output-dir $AAU_WORK_DIR/executed
done
```

I ran exactly this in the sandbox, and all six notebooks run end to end.
Unset both variables for the real run.

> **Note (since the 2026-12-06 run-folder change):** the notebooks set `AAU_WORK_DIR` from their own
> location (`<run>/notebooks/..`), so they ignore an exported value, and they import the `aau_*` modules
> from the folder above the run. So make the mock run a folder inside `aau/` (e.g. `aau/dr4_run_mock`, which
> `.gitignore` already ignores): set `AAU_WORK_DIR` to it for `make_mock_aau.py`, copy the notebooks into
> its `notebooks/`, and run them from there.

I also ran the mock with the default step counts (`AAU_SMOKE_TEST=0`). Each
data set took about 15–25 minutes on 4 CPU cores. The mock has a known answer,
since stream stars have `des_id >= 150000`:

| Mock run | Mock stream stars in run_data | Members (p > 0.5) | Of which real | Completeness |
|---|---|---|---|---|
| `gaia20p5` | 406 | 440 | 387 | 95% |
| `full` | 3374 | 3202 | 2713 | 80% (71% at g₀ > 21.5, no PMs) |

The full model finds about 7× more real members, almost all of them fainter
than the Gaia limit. The flow quality matters. With a flow trained for only 2
epochs, the off-track component took 38% of all stars, and 9,000 "members"
came out. So check the notebook 3 diagnostics before running 4b.

## Choices to check (all in `aau_config.py`)

- **Frame.** Li+21 convention: pole (254.259°, −47.933°), with φ₁ increasing from
  Aliqa Uma (φ₁ ≈ −20.5, 31 kpc) to the end of ATLAS (φ₁ ≈ +12.25, 19 kpc). The
  track values come from the galstreams `AAU-ATLAS-L21` and `AAU-AliqaUma-L21`
  tracks. galstreams stores them with the opposite pole, so `static/aau_track_li21.json`
  holds them transformed (φ₁ and μ₁ change sign; φ₂ and μ₂ keep the galstreams
  sign). Reversing φ₁ while keeping φ₂ is a reflection, so the code multiplies
  the gala frame's φ₂ and μ₂ by `PHI2_SIGN = −1`. Tables built before this flag
  are flipped on read by `aau_data.load_combined_table`. The two segments meet
  at φ₁ ≈ −11° with a ~0.75° jump in φ₂, and `track_value` switches segments at
  `KINK_PHI1 = −11.1`.
- **Region.** φ₁ ∈ [−23, 13] and φ₂ ∈ [−4, 3.5]. The φ₁ range is 36°, so it divides
  evenly by every knot spacing. It stops at φ₁ = 13 because DES has no stars past
  that. The download chunks are cut in the flipped (galstreams-pole) frame
  (`get_query_frame`), so their file names did not change when the frame was switched.
- **Isochrone.** [Fe/H] = −2.2 (Li+21 S5: ATLAS −2.22, Aliqa Uma −2.30) and
  12.5 Gyr, which is an assumption. The distance modulus is a degree-2 fit to the
  Li+21 distances (19 → 31 kpc), with residuals < 0.01 mag.
- **Cuts.**
  - On-sky corridor: ±0.6° (the Li+21 width is σ ≈ 0.25°).
  - PM box: the galstreams PM range ± 2 mas/yr.
  - CMD: `sqrt(0.075² + (2σ_gr)²)`, the same form as CATS `simpleSln`, plus a BHB box.
  - Depth: g₀ < 23.5 for the full set.
- **Knots.**
  - Background: [3, 3, 6, 6, 9]. Stream: [2, 3, 4, 4, 6]. These are about 3× finer than GD-1's because AAU is 36° long.
  - Stream φ₂ spline order: `STREAM_PHI2_SPLINE_K = 3`. Set it to 1 if the track has to bend sharply at the kink.
- **RVs.** Gaia DR3 RVs are used automatically. For S5, set `RV_FILE` and
  `RV_COLUMNS`. The RV coordinate is dropped from every component if fewer than 50
  run stars or 10 stream stars have RVs.
- **Selection function** (full set only). `MagLimSelectionFunction` with m_lim(φ₁, φ₂)
  set to the 98th percentile of g₀ in 3°×2.5° cells, capped at 23.5. Stage 2
  uses one built from `stream_data` (PM stars only, so brighter), and Stages 3/4
  use one built from `run_data`. Use `SELFN_MODE = "hard_cut"` to set m_lim = 23.5 everywhere.

## Things to expect

- **The Gaia sample has almost no main sequence.** The AAU turnoff is at
  g₀ ≈ 20.5–21.5, so the G < 20.5 set is mostly subgiants and giants, while DES
  reaches ~2 mag down the main sequence. Most of the gain in 4b should show up
  there, and in stars without PMs that the CMD term can still place.
- **The isochrone branch includes the RGB.** For this stream the RGB is where the
  Gaia stars are, so `restrict_to_monotonic_branch` keeps it, up to M_g = −3.
- **BHB stars pass the cut but are not on the isochrone.** In the full model,
  `IsochroneCMD` gives them low stream probability. That is fine for the
  comparison, but don't read BHB memberships from 4b.
- **DES coverage at the ATLAS end.** φ₁ ≳ 12° (RA ≈ 4–11°, Dec ≈ −24 to −16°) is at the
  DES footprint edge, just past the end of ATLAS, and the DES chunks past φ₁ = 13 are empty.
  Check the coverage panel in notebook 2, and lower the upper end of `PHI1_LIM` (keeping
  the length at 36°) if DES only partly covers 12–13.
- **The flow is conditioned on φ₁ only,** while DES depth also varies across φ₂.
  The φ₁-slice check in notebook 3 shows how much that matters.
- **The hard CMD cut and the CMD terms overlap.** The background flow is trained
  inside the cut. The stream `IsochroneCMD` is normalized over the full CMD, so it
  loses the small fraction of its mass that falls outside the cut. GD-1 has the
  same setup.
- **Run time.** With the errors convolved analytically there are no per-star
  latents, so each stage converges in far fewer steps than before. `NUM_STEPS`
  still has the old values; check the loss curves and lower them if they flatten early.

## What `aau_models.py` changes relative to the GD-1 helpers

These points also affect the GD-1 notebooks.

1. **Nested init dicts are ignored.** `run_SVI` passes `init_params` to
   `init_to_value` and `SVI.init`, which only match flat numpyro site names
   (`"stream:phi2:loc_vals"`). The nested `{coord: {param: value}}` dicts in the
   GD-1 Stage 1/2 cells therefore have no effect, and the fit starts from
   numpyro's default init. A test on the mock stream gave these results:

   | Init | Starting loss | `stream:phi2:loc_vals` |
   |---|---|---|
   | Nested | 6.4×10⁶ | random |
   | Packed with `model.pack_params(...)` | 5.8×10³ | equal to the intended values |

   The AAU notebooks pack everything.
2. **Stream RV knots are in km/s.** `make_stream_model_component` builds them as
   `jnp.arange(rv_min, rv_max, spacing)`, i.e. a grid in velocity rather than
   φ₁. `make_stream` rebuilds them on the φ₁ grid.
3. **The background gap width is GD-1's.** `make_bkg_model_component` uses
   `stream_inputs['GD-1']['width']/2` and centers the gap on binned stream_data.
   `make_bkg` sets it to the exact corridor that defines bkg_data.
4. **Stage 1 starts from log(0).** The GD-1 `svi_runs` cell fills the background
   loc/scale/weights with zeros, so `mixing_vals = log(0)`. It goes unnoticed
   because of point 1 and the cache. `bkg_init_params` fits per-knot mixtures instead.
5. **Off-track PM errors in the membership calculation (fixed upstream).**
   `plot_stream_cmd._make_lp_dict` used to skip the error convolution for the
   off-track `TruncatedNormalGMMConditional`. It now uses the same
   `log_prob_convolved` methods as the model, so the fit and the membership
   probabilities treat errors identically.
6. **Track interpolation falls back to Li+21.** `interpolate_stream_tracks` turns
   NaN when phi1 bins are empty, which happens with a few hundred AAU stream stars.
   `robust_interpolate_stream_tracks` falls back to Li+21 in empty bins and is
   patched in on import.

Separately, `notebooks/Photometric-Modeling-Pipeline/0-download_data.ipynb` has a
CasJobs password written in a cell. It is worth moving that to an environment
variable and changing the password if the repo is shared.
