# `scripts/` reference

`scripts/` holds the stream-agnostic code that every pipeline imports, with
`scripts/` on `sys.path`. Each section below covers one module and its public
functions. For the arguments, see the numpy-style docstrings in the source.
For the thalweg classes these modules build on, see the thalweg API
documentation.

Most functions use the ragged data format:

- `data` is a dict of arrays. `phi1`, `phi2` and the magnitudes have one entry
  per star.
- Each kinematic coordinate (`pm1`, `pm2`, `radial_velocity`) holds only the
  stars that have it. Next to it are `<coord>_phi1`, `<coord>_phi2` and the
  full-length mask `<coord>_valid`.
- `err` holds the matching per-star errors.

Parameters are either *nested* (`{component: {coord: {param: value}}}`) or
*packed* (flat numpyro sites, `component:coord:param`). Starting values are
built nested and packed with `model.pack_params` before SVI.

## Model construction

### `initialize_stream.py`

Builds the three model components from data, bounds and knot spacings.

- **Components:**
  - `make_bkg_model_component`: the background. phi1 is an
    `IndependentGMM`; phi2 is a linear (or quadratic) gradient with a gap over
    the stream corridor; pm1, pm2 and rv are per-knot truncated-normal
    mixtures; the frozen CMD flow is optional.
  - `make_stream_model_component`: the stream. The track and width in phi2,
    pm1, pm2 and rv are `TruncatedNormalSpline`s, with an optional
    `IsochroneCMD` term (IMF-weighted luminosity function, bounded
    distance-modulus and colour offsets, optional selection function).
  - `make_offtrack_model_component`: the off-track component, a
    rectangular or diamond lattice of (phi1, phi2) nodes:
    - per-node kinematics are held within ±`n_sigma` stream dispersions of
      the fitted track;
    - the node weights have a Dirichlet, softmax or GP prior, and the
      kinematics an optional GP prior;
    - nodes can be restricted to a band around the track
      (`max_track_dphi2`) or removed individually (`exclude_locs`).

    It returns the component and the node positions.
- **Helpers:**
  - `edge_knots`: knot grids whose ends are at the φ₁ limits.
  - `load_stream_isochrone`: reads the isochrone json.
  - `make_mag_limit_selection_function`: a quantile-based
    `MagLimSelectionFunction`.
  - `make_stream_track` and `evaluate_stream_track_at_nodes`: the fitted
    track as functions of φ₁, and its values at the off-track nodes.
  - `interpolate_stream_tracks`: binned-mean starting tracks. Pipelines
    replace it with a robust version, see `stream_models`.
  - `get_bounds_and_grids`: bounds from a CATS pawprint (GD-1 path).
  - `CMD_COORD`: the key of the joint CMD coordinate.

### `stream_models.py`

A generic version of the per-stream `<stream>_models.py` modules: every
stream-specific value is an argument.

- **Data:**
  - `table_to_arrays`: astropy Table → ragged `(data, err)`. Masked or NaN
    values are allowed, and RVs are optional.
  - `count_valid` and `decide_use_rv`: whether there are enough RVs to model
    them.
  - `get_coord_bounds`: bounds and plot grids.
- **Track interpolation:**
  - `make_robust_track_interpolator` and
    `install_robust_track_interpolation`: binned medians with a
    literature-track fallback in empty bins. The second monkeypatches
    `initialize_stream.interpolate_stream_tracks`.
  - `track_spline`: a spline of one coordinate of the literature track.
- **Components:**
  - `make_bkg`: the background, with the gap exactly on the removed corridor.
  - `make_stream`: the stream, with RV knots on the φ₁ grid, or without RVs.
  - `make_offtrack`: the off-track lattice, tied to the fitted stream track.
  - `drop_coord`: removes a coordinate from a component.
- **CMD terms:**
  - `bkg_cmd_log_probs`: the frozen per-star flow densities.
  - `make_selection_function`: a hard-cut or empirical `m_lim(φ₁, φ₂)` grid.
- **Starting values:**
  - `bkg_init_params`: moments and a short EM, or optimizer fits.
  - `stream_init_params`, `offtrack_init_params`.
  - `median_params`: the guide median as nested parameters.

### `contamination.py`

The Stage 2 nuisance component. It models background stars that pass the
`stream_data` selection: uniform inside the φ₁-dependent selection windows,
with a φ₁ density on the background knots and the frozen background CMD flow.

- `WindowUniform`: the windowed uniform distribution. Its error convolution
  deliberately returns the plain density.
- `window_mask`: tests whether values lie inside a window.
- `make_contamination_component`: builds the component with the same
  coordinate order as the stream.
- `contamination_init_params`: starts the φ₁ density from the Stage 1
  background fit.

### `cmd_flow_density.py`

- `CalibratedFlowDensity`: wraps the background CMD flow, which was trained on
  standardized data. It evaluates and samples on raw magnitudes and φ₁, and
  includes the Jacobian of the standardization.
- `FrozenLogProb`: replaces it during SVI with the per-star log densities,
  computed once. This is exact, because neither the flow nor the data change
  during the fit.

### `gaia_completeness.py`

The Stage 2 selection function. `stream_data` requires a Gaia proper motion,
so S(g, φ₁) is measured as the fraction of photometric-survey stars (in the
region and the CMD cut) that have one.

- `gaia_completeness_selection_function`: measures it and returns a
  `TabulatedSelectionFunction`, which has the `log_S` interface of the thalweg
  selection functions.
- `plot_completeness`: compares the table with the data.

### `initialization_helpers.py`

Optimizer-based starting values for the background, and diagnostics that
separate a bad fit from a selection effect.

- **Fits:**
  - `fit_phi1_scales_weights`: the φ₁ `IndependentGMM` scales and weights,
    with fixed locations.
  - `fit_truncated_mixture`, `fit_truncated_mixture_fixed_loc`: per-knot
    truncated-normal mixtures.
- **Relabelling:**
  - `relabel_by_loc_continuity`: makes mixture labels consistent from knot to
    knot.
  - `invert_ordered_scales`: for the unused `ordered_scales=True`
    parameterization.
- **Plots:**
  - `plot_knot_mixture_fits`, `plot_phi1_marginal_fit`.
  - `check_phi1_selection_effects`: the φ₁ distribution of all stars against
    that of stars with a measured coordinate.
  - `plot_shape_only_residual`, `plot_shape_only_residual_mixture`:
    column-normalized residuals of p(coord | φ₁).

## Fitting

### `svi_helpers.py`

- `run_SVI`: Adam with a constant-then-cosine schedule, gradient clipping,
  optional per-parameter learning-rate multipliers, and an autoguide started
  at `init_params` (which must be packed).
- `save_svi_result`, `load_svi_result` and `try_load_cached`: cloudpickle
  caches of `(svi_results, guide)`. `try_load_cached` treats a corrupt file
  as missing.
- `get_svi_params`: nested parameters at the guide median.
- `load_CMD_flow` and `load_stream_isochrone`: load the flow and isochrone
  if they exist.
- `make_stream_frac_prior`: a soft log-odds prior on the stream fraction of a
  two-component mixture.
- `load_real_data`, `table_to_arrays`, `get_coord_bounds` and
  `create_svi_datasets`: the original GD-1 data path, from a CATS pickle.

### `pretrain_bkg_cmd_flow.py`

Trains the background CMD flow (notebook 3).

- `prepare_training_arrays`: standardizes the data, optionally by fixed
  ranges so the bright end stays inside the spline interval.
- `build_flow`: a masked-autoregressive flow with rational-quadratic splines.
- `train_flow`: maximum likelihood with early stopping.
- `save_flow` and `load_flow`: `.eqx` weights and a `_meta.json` holding the
  architecture and normalization.
- `make_diagnostic_plot`: data against flow samples.
- `load_background_table`, `clean_bkg_data`: load and clean the training
  table.

## Analysis and plots

### `plot_stream_cmd.py`

- `compute_membership_probs`: per-star responsibilities p(component | data)
  for every component of a fitted mixture, with the same error convolution as
  the fit.
- `plot_stream_cmd_fit`: a three-panel check of the stream `IsochroneCMD`
  term:
  - the CMD with ridge lines,
  - the distance-modulus track,
  - members against model samples.

### `svi_analysis.py`

Post-fit analysis without refitting (notebook 6).

- **Posterior samples:** `stage_fits_from_files` and `stream_param_samples`
  draw each site from the guide of the last stage in which it was free.
  `params_for_sample` turns one draw into nested parameters.
- **Linear density:** `linear_density` gives stars per degree for each
  component, with 16/50/84% bands.
- **Tracks:** `kinematic_tracks` gives the track and intrinsic width in each
  coordinate.
- **Distances and dispersions:**
  - `dm_offset_along`, `distance_from_distmod`: the distance from the
    isochrone's distance-modulus track.
  - `velocity_dispersion`: dispersions in km/s and the width in pc,
    propagating the distance samples.
- **Membership and coverage:** `data_coverage`, `members_dict`,
  `membership_summary`, `summarize_dispersions`.
- **Power spectrum:** `arc_length_kpc` and `density_power_spectrum`.
- **Export:** `tracks_table`, `track_splines` and `save_tracks` write
  `<prefix>.fits` and `<prefix>_splines.pkl`.
- **Plots:** `plot_linear_density`, `plot_summary`, `plot_widths`,
  `plot_velocity_dispersion`.

### `svi_plots.py`

Diagnostics used during the staged fits, through each pipeline's
`<stream>_plots.py`:

- `plot_loss`: the loss curve.
- `plot_dmr`: data, model and residual in every (φ₁, coord) projection.
- `plot_shape_residuals`: conditional-shape residuals.
- `plot_cmd_flow_check`: background CMD against flow samples.
- `plot_members`: likely members on the sky, in the kinematics and in the
  CMD. Returns the mask.
- `plot_component_densities`: each component's weighted density.
- `plot_offtrack_summary`: the paper-style off-track map.
- `stream_track_on_grid`: the fitted track on a grid.

### `weighted_membership.py`

Summed-probability (Σp) views, which count faint members that a p > 0.5 cut
drops:

- `on_track_vs_sideband`: the background-subtracted on-track excess per
  magnitude, against Σp and N(p > cut).
- `plot_sum_p_vs_mag`, `plot_p_vs_mag`, `plot_sum_p_sky`, `plot_sum_p_cmd`,
  `plot_sum_p_linear_density`.
- `plot_all`: makes all of them and optionally saves them.

### `offtrack_velocity_figure.py` (command-line script)

```
<STREAM>_WORK_DIR=... python scripts/offtrack_velocity_figure.py <stream> [gaia20p5|full] [--n 500] [--feature lo,hi[,phi2lo,phi2hi]]
```

Compares the posterior of the stream track kinematics with the off-track
component's weight-averaged node kinematics inside each off-track feature.
The features are given with `--feature`, or found from the off-track weights.
`physical` and `node_weights` map sampled sites to physical values.
