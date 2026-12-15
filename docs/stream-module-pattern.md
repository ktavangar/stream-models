# The per-stream module pattern

Each stream has a folder, `<stream>/`, next to `scripts/`. The folder holds:

- seven modules with fixed roles;
- one or more run folders, each with its notebooks;
- `static/` (the literature track and frame);
- optionally `paper_figures/` and `tests/`.

The notebooks import only these modules, and the modules hand everything
stream-specific to the generic code in `scripts/`. A new stream is therefore
mostly a new `<stream>_config.py`.

AAU (`aau/`) is the versioned example. The GD-1, Pal 5 and Vaigai pipelines
(not in git yet) follow the same pattern.

## Imports

```python
# first cell of every notebook in <stream>/<run>/notebooks/
RUN_DIR = Path.cwd().parent
os.environ["<STREAM>_WORK_DIR"] = str(RUN_DIR)       # before importing the config
sys.path.insert(0, str(RUN_DIR.parent))              # <stream>/ on the path
import <stream>_config as cfg
```

`<stream>_models.py` and `<stream>_plots.py` put `cfg.SCRIPTS_DIR`
(`../scripts`) on `sys.path` and import the shared modules as top-level modules
(`import initialize_stream as init_stream`, `import contamination as contam`, ...).
This is why `<stream>/` must stay next to `scripts/`.

## The contract

### `<stream>_config.py`: every choice, no logic

Every stream-specific number and path is defined here, so that the other
modules and the notebooks stay generic. A config needs these groups (AAU names
shown):

| group | names |
|---|---|
| Run folder and paths | `WORK_DIR` (from `<STREAM>_WORK_DIR`), `RUN_SETTINGS` (from `run_settings.json`), `DATA_DIR`, `RAW_DIR`, `SVI_RESULTS_DIR`, `FIG_DIR`, `STATIC_DIR`, `SCRIPTS_DIR`, `COMBINED_FILE`, `DATASET_FILES`, `ISOCHRONE_FILE`, `CMD_FLOW_PREFIX` |
| Release and guide | `GAIA_RELEASE` (from the folder name), `GAIA_SOURCE_TABLE`, `GAIA_QSO_TABLE`, `GUIDE`, `GUIDE_TAG`, `guide_function()` |
| Frame and track | `get_stream_frame()`, `get_query_frame()`, `PHI2_SIGN`, `TRACK` (loaded from `static/`), `track_value(phi1, key)` giving `phi2`, `pm1`, `pm2`, `distance_kpc` and `rv` |
| Region and masks | `PHI1_LIM`, `PHI2_LIM`, `QUERY_PHI1_LIM`, `QUERY_PHI1_STEP`, `QUERY_PHI2_LIM`, `MASK_OBJECTS`, `mask_circles_phi12()` |
| Survey and cuts | survey table, columns and extinction coefficients (`DES_*`), `XMATCH_RADIUS_ARCSEC`, `GAIA_GMAX`, `MAXMAG_FULL`, `GAIA_PARALLAX_*`, `QSO_*`, `ON_SKY_HALF_WIDTH`, `PM_BOX_BUFFER`, `PM_TOL`, `PM_NSIG`, `CMD_*` (cut width, BHB box, shift measurement), `RV_*`, `MIN_RV_RUN`, `MIN_RV_STREAM` |
| Isochrone | `ISOCHRONE_MODEL`, `ISO_FEH`, `ISO_AGE_GYR`, `ISO_ALPHA`, `DISTMOD_POLY_DEG` |
| Model | `BKG_KNOT_SPACINGS`, `STREAM_KNOT_SPACINGS`, `STREAM_PHI2_SPLINE_K`, `N_MIXTURE`, `TRACK_MIN_SIGMA`, `BKG_MASK_RENORMALIZE`, `USE_CONTAMINATION`, `CONTAM_PRIOR`, `CONTAM_SIDEBAND`, `SELFN_MODE`, `SELFN_STREAM_MODE`, `SELFN_*` |
| Off-track | `OFFTRACK_DX`, `OFFTRACK_OPTS` (prior type, GP length scales and amplitudes), `OFFTRACK_MAX_TRACK_DPHI2`, `OFFTRACK_N_SIGMA`, `OFFTRACK_TRACK_SCALE_MAX_FACTOR`, `OFFTRACK_EXCLUDE_NODES_FILE` |
| Fitting | `NUM_STEPS` (per stage), `STAGE3_FREE_ALL` |

Rules that the existing pipelines follow:

- **Overrides go through environment variables.** Every value that a run
  might change is read through `os.environ.get("<STREAM>_...", default)`, so
  that `run_settings.json` can set it.
- **Read the config at call time.** Module functions should read `cfg.X`
  inside the function, not as a default argument. Default arguments are
  evaluated once at import, which defeats `%autoreload` and per-run settings.
- **Knots at the edges.** Knot and node grids start and end at the φ₁ limits
  (`initialize_stream.edge_knots`). Choose `PHI1_LIM` so that its length is a
  multiple of every knot spacing.

### `<stream>_data.py`: download and assembly

- `query_gaia_chunks()` and the survey query (`query_des_chunks()` or
  equivalent): chunked, resumable downloads into `cfg.RAW_DIR`.
- `build_combined_table()`: clean the survey, cross-match Gaia, add
  stream-frame coordinates and proper motions with errors (`add_stream_coords`),
  apply the parallax and quasar cuts, and attach external RVs. Writes
  `cfg.COMBINED_FILE`.
- `load_combined_table()`: read the combined table in the current φ₂ sign
  convention.

### `<stream>_isochrone.py`: the stream CMD track

- `generate()`: returns (initial mass, absolute magnitudes in the two bands,
  source).
- `restrict_to_monotonic_branch()`, `fit_distmod_coeffs()`.
- `write_isochrone_json()`: writes `cfg.ISOCHRONE_FILE` in the layout that
  `initialize_stream.load_stream_isochrone` reads.

### `<stream>_select.py`: the data sets

- Masks: `region_mask`, `on_sky_mask`, `pm_box`, `pm_track_half_width`,
  `cmd_mask`, `bhb_mask`, `has_pm_mask`, `object_mask`.
- CMD shift: `resolve_cmd_shift` (measure, or use the configured shift), and
  `dataset_cmd_shift`. Every pipeline shifts the isochrone before the hard CMD
  cut.
- `build_dataset(which)` returns a dict with `run_data`, `bkg_data`,
  `stream_data` (astropy Tables) and metadata (CMD shift, contamination
  estimate). `save_dataset` and `load_dataset` write and read
  `cfg.DATASET_FILES[which]`.
- `sideband_contamination()`: the expected number of background stars in
  `stream_data`, which sets the starting weight of the contamination component.

### `<stream>_models.py`: model components and starting values

This module builds the components with `scripts/initialize_stream.py` and
`scripts/contamination.py`, with the configuration filled in.
`scripts/stream_models.py` holds stream-agnostic versions of most of these
functions, which take the configuration values as arguments. The existing
pipelines keep their own copies and import only `bkg_cmd_log_probs` from
`stream_models.py`. A new pipeline can either copy `<stream>_models.py` or call
`stream_models` directly. The module provides:

- **Data:** `table_to_arrays(tbl, use_rv)` gives the ragged `(data, err)`
  dicts that thalweg expects.
- **Bounds and RVs:** `get_coord_bounds(run_data, use_rv)` and
  `decide_use_rv(ds)`.
- **Components:** `make_bkg`, `make_stream`, `make_offtrack`,
  `make_contamination`.
- **Selection functions:** `make_selection_function` (survey depth, for
  Stages 3–4) and `make_stream_selection_function` (Gaia-PM completeness, for
  Stage 2).
- **Starting values:** `bkg_init_params`, `stream_init_params`,
  `contamination_init_params`, `initial_contamination_fraction`, and
  `cmd_shift_from_dataset`.

### `<stream>_plots.py`: plotting defaults

This module re-exports `scripts/svi_plots.py` with the stream's defaults
filled in (CMD magnitude range, labels).

### `<stream>_results.py`: reload a finished run

`load_run(dataset)` rebuilds the data arrays and the Stage 2–4 models exactly as
notebook 4 does, and loads the cached fits listed in
`summary_<dataset>.pkl`. Notebooks 6 and 7 and the paper-figure scripts use
it. They never refit.

## Adding a new stream

1. **Copy the most recent pipeline folder.** This carries over the latest fixes.
   Rename the modules and the `<STREAM>_*` environment variables, and delete the
   copied run outputs.
2. **Check survey coverage.** Find out which photometric survey covers the
   stream (DES, DELVE, Legacy Surveys DR10, PS1) before choosing one. Edit the
   survey block in the config and the query in `<stream>_data.py`.
3. **Set up the frame and track.** Get them from galstreams, and save them to
   `static/<stream>_track.json`. Check the sign conventions: a reversed φ₁ needs
   `PHI2_SIGN = -1`.
4. **Set the region.** Choose the region, the knot spacings (scaled to the
   stream length and width), the cuts and the isochrone inputs.
5. **Create a run folder** with `run_settings.json`, then run notebooks 0–6 in
   order. Check the notebook-2 coverage and CMD-shift figures and the
   notebook-3 flow diagnostics before you run notebook 4.
6. **Record the run.** Write down what you changed and why (for example in
   the run folder's README), so that a later run can be compared with this one.
