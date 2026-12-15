# The pipeline, notebook by notebook

Every stream pipeline runs the same sequence of notebooks. This page uses AAU
(`aau/dr4_run_fiducial/notebooks/`) as the example. The other streams use the
same numbering, with their own `<stream>_*` modules. For AAU-specific values
(knots, cuts, priors) and the reasoning behind them, see
[../aau/README.md](../aau/README.md).

## Run folders and configuration

A *run folder* is one complete run of the pipeline:

```
aau/dr4_run_fiducial/
  run_settings.json    per-run overrides of aau_config (environment-variable names → values)
  notebooks/           0 … 7, executed in place
  data/                raw/ (links to ../shared_raw), the combined table, data sets, isochrone, flow
  svi_results/         <dataset>/ cached fits, members, summary; <dataset>/analysis/
  figures/             diagnostics; figures/paper/ for notebook 7
```

The first cell of every notebook sets `AAU_WORK_DIR` to its own run folder,
then imports `aau_config`. This determines the configuration of the run:

1. `aau_config.py` holds the defaults.
2. `run_settings.json` in the run folder overrides them. It is read at import
   time, and each key is an `AAU_*` environment-variable name. If one of those
   environment variables is already set, its value wins.
3. The name of the folder sets two more things:
   - a name starting with `dr3` selects Gaia DR3 (anything else selects DR4);
   - `lowrank` in the name selects the low-rank multivariate-normal guide.
4. A few flags at the top of the notebooks (`USE_CACHE`, `DATASET`, ...) apply
   to that notebook only.

To start a variant run, copy a run folder (notebooks and `run_settings.json`)
under a new name. Then change `run_settings.json` and run the notebooks in
order.

Run the notebooks with `jupyter nbconvert --to notebook --execute --inplace` or
interactively, from `<run>/notebooks/`.

## Two data sets

Steps 2–6 handle two data sets side by side:

| name | stars | photometric model |
|---|---|---|
| `gaia20p5` | Gaia stars with G < 20.5 and a proper motion | none; the hard CMD cut only (the Tavangar & Price-Whelan 2025 setup) |
| `full` | all survey (DES) stars to g₀ < 23.5; Gaia PMs where they exist, missing otherwise | background CMD flow, stream `IsochroneCMD`, magnitude-limit selection function |

Within each data set there are three samples:

- **`run_data`:** the whole region after the cuts. Stages 3 and 4 are fit to it.
- **`bkg_data`:** `run_data` outside the on-sky corridor around the literature
  track. Stage 1 is fit to it, and notebook 3 trains the flow on it.
- **`stream_data`:** the corridor, inside a proper-motion window around the
  track (and an RV window, if RVs are used). Stage 2 is fit to it.

## Step by step

### 0. Download data (`0-download_data.ipynb`)

- **Does:**
  - Queries the Gaia archive (`aau_data.query_gaia_chunks`, asynchronous jobs in
    2° φ₁ chunks, no parallax cut).
  - Queries the photometric survey through Astro Data Lab
    (`aau_data.query_des_chunks`, 1° chunks).
  - Downloads the Gaia CRF4 quasar list (`aau_data.query_crf4`).
  - Chunks that already exist are skipped, so a rerun only fetches what is missing.
- **Inputs:**
  - `aau_config`: region, frame, table and column names.
  - Archive logins: `~/.gaia/archive.login`, `datalab login`.
- **Outputs:**
  - `data/raw/gaia/*.fits` and `data/raw/des/*.fits`. The survey and S5 files
    live in `aau/shared_raw/` and are linked into each run.
  - `shared_raw/gaiadr4_crf4.fits`.

### 1. Isochrone (`1-generate_isochrone.ipynb`)

- **Does:**
  - Builds the stream's single-population track in the survey bands
    (`aau_isochrone.generate`: Dotter through ugali by default, or MIST) at the
    configured [Fe/H] and age.
  - Trims it to the monotonic MS → SGB → RGB branch
    (`restrict_to_monotonic_branch`).
  - Fits a polynomial in φ₁ to the literature distance-modulus track
    (`fit_distmod_coeffs`).
- **Inputs:** `ISO_FEH`, `ISO_AGE_GYR`, `ISOCHRONE_MODEL` and the track in
  `static/aau_track_li21.json`.
- **Outputs:** `data/aau_isochrone_decam.json`, in the layout that
  `initialize_stream.load_stream_isochrone` reads (absolute magnitudes, initial
  masses, distance-modulus coefficients).

### 2. Combine and select (`2-combine_and_select.ipynb`)

- **Does:**
  - Cleans the survey (`aau_data.clean_des`: PSF magnitudes with a MAG_AUTO
    fallback, SFD dereddening).
  - Cross-matches Gaia within 1″ (`crossmatch_gaia`).
  - Removes stars matched to a Gaia source with ϖ − 2σ_ϖ > 0.25 mas
    (`apply_parallax_cut`) and Gaia DR4 CRF4 quasars.
  - Computes stream-frame coordinates and proper motions with their errors
    (`add_stream_coords`).
  - Measures the colour/magnitude shift of the isochrone
    (`aau_select.resolve_cmd_shift`), so the hard CMD cut follows the data.
  - Builds both data sets (`aau_select.build_dataset`) and estimates the
    contamination of `stream_data` from sidebands
    (`sideband_contamination`).
- **Inputs:** the raw chunks, the isochrone json, `aau_config` cuts.
- **Outputs:**
  - `data/aau-gaia-des-combined.fits`.
  - `data/aau_dataset_{gaia20p5,full}.pkl`, each a dict with `run_data`,
    `bkg_data`, `stream_data` and metadata such as the CMD shift.
  - Diagnostic figures in `figures/`: coverage, the CMD shift, each data set.

### 3. Background CMD flow (`3-pretrain_bkg_cmd_flow.ipynb`)

- **Does:**
  - Trains conditional masked-autoregressive flows with rational-quadratic
    splines for p(g₀, r₀ | φ₁) on `bkg_data` of the `full` data set
    (`scripts/pretrain_bkg_cmd_flow.py`).
  - Trains several architectures (`FLOW_GRID`) on the same stars and ranks them
    by mean log-likelihood on a held-out test set.
  - Keeps the one with the fewest parameters among those within `TOL_SIGMA`
    standard errors of the best (`CHOICE` overrides this).
  - The flow is frozen during SVI.
- **Inputs:** `data/aau_dataset_full.pkl`.
- **Outputs:**
  - `data/flow/aau_bkg_cmd_flow.eqx` and `_meta.json`, with the normalisation
    statistics and architecture.
  - The per-candidate flows and `figures/bkg_cmd_flow_candidates.{csv,png}`.
- **Check before step 4:** check the Hess-diagram residuals and the φ₁-slice
  checks. A poorly trained flow lets the off-track component absorb background
  stars (see `aau/README.md`, *Test run on mock data*).

### 4a / 4b. SVI fits (`4a-svi_gaia_G20p5.ipynb`, `4b-svi_full_DES.ipynb`)

The two notebooks are the same file with a different `DATASET`. The model is
the thalweg per-star mixture likelihood, with the measurement errors
convolved analytically (no per-star latent variables). The fit runs in four
stages, and each stage starts from the previous ones:

1. **Background** on `bkg_data`. `am.make_bkg` is built on
   `initialize_stream.make_bkg_model_component`, and its φ₂ density has a gap
   over the corridor.
2. **Stream + contamination** on `stream_data`:
   - `am.make_stream` is built on `make_stream_model_component`. In `full` it
     includes the `IsochroneCMD` term and the selection function of the Gaia-PM
     sample (`scripts/gaia_completeness.py`).
   - The contamination component (`scripts/contamination.py`) absorbs the
     background stars that pass the PM window.
3. **Background + stream** on `run_data`. Only `mixture-probs` is free by
   default.
4. **+ off-track** on `run_data`:
   - The component is a lattice of nodes within a band around the track
     (`make_offtrack_model_component`).
   - The node weights and node kinematics have GP priors.
   - The Stage 3 parameters are frozen, except `stream:phi2:*`.

- **Inputs:**
  - The data set pickle and the isochrone.
  - The flow (`full` only).
  - `aau_config` knots, priors and step counts.
- **Outputs** (in `svi_results/<dataset>/`):
  - One cached fit per stage, `*_conv_<guide>.pkl` (`svi_helpers.save_svi_result`).
    The name records the knots, the contamination prior, the off-track prior and
    the band.
  - `members_<dataset>.fits`: `p_stream`, `p_offtrack` and `p_stage3_stream`
    for every `run_data` star.
  - `summary_<dataset>.pkl`: the file names, mixture weights, selection-function
    modes and track, which `aau_results.load_run` uses to rebuild the run.
  - Figures in `figures/<dataset>/`.
- **Caching:** with `USE_CACHE = True`, a stage loads its cached file instead of
  refitting. Delete a file to refit that stage.

### 5. Compare the data sets (`5-compare_datasets.ipynb`)

- **Does:** compares 4a and 4b:
  - member counts against magnitude,
  - linear density,
  - tracks and widths,
  - sky maps,
  - Σp against the p > 0.5 count (`scripts/weighted_membership.py`),
  - star-by-star membership for stars in both samples.
- **Inputs:** `members_{gaia20p5,full}.fits` and both summaries.
- **Outputs:** `figures/compare_*.png`.

### 6. Post-SVI analysis (`6-post_svi_analysis.ipynb`, `..._gaia20p5.ipynb`)

- **Does:**
  - Rebuilds a finished run (`aau_results.load_run(DATASET)`, no refitting).
  - Uses `scripts/svi_analysis.py` to compute:
    - the linear density of the stream and off-track components, with
      posterior 16–84% bands;
    - the kinematic tracks and intrinsic widths;
    - the velocity dispersions in km/s;
    - membership checks;
    - the density power spectrum.
- **Inputs:** `summary_<dataset>.pkl` and the cached stage fits.
- **Outputs:**
  - `svi_results/<dataset>/analysis/tracks.fits` and `tracks_splines.pkl`
    (`svi_analysis.save_tracks`).
  - Figures in `figures/<dataset>/`.

### 7. Paper analysis (`7-spur_analysis_and_paper_figures.ipynb`, DR4 run only)

- **Does:**
  - Points the scripts in `aau/paper_figures/` at this run through the
    `AAU_PAPER_*` environment variables (see `paper_style.py`).
  - Writes the spur and comparison member lists.
  - Caches the model products in a separate process
    (`cache_model_products.py`: posterior draws from the saved Stage 4 guide).
  - Makes every figure.
- **Inputs:**
  - This run's `members_full.fits`, `summary_full.pkl` and Stage 4 guide.
  - The DR3 run's data.
  - The dense off-track run, for the robustness figure.
  - `data/gd1_tbl_with_memb_prob.fits`, for the GD-1 comparison figure.
- **Outputs:** in `figures/paper/`:
  - `spur/` with `spur_members.fits`, `stream_members_same_phi1.fits` and
    `summary.txt`;
  - `cache/`;
  - each figure as a PDF plus a 200 dpi PNG.

## Running without network access

`aau/tests/make_mock_aau.py` writes mock raw files and a rough isochrone, so
notebooks 1–5 can be run end to end with `AAU_SMOKE_TEST=1` (a few SVI steps
per stage). The run only checks that the code works.

Since the 2026-12-06 run-folder change, the notebooks take `AAU_WORK_DIR` from
their own location and import the `aau_*` modules from the folder above the
run. To set up a mock run:

1. Create the mock run as a folder inside `aau/` (e.g. `aau/dr4_run_mock`,
   which `.gitignore` already ignores).
2. Point `AAU_WORK_DIR` at it and run `tests/make_mock_aau.py`.
3. Copy the notebooks into its `notebooks/` and run them from there.
