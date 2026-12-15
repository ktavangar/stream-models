"""Stream-agnostic model construction on top of ``initialize_stream``.

The generic version of the per-stream ``<stream>_models.py`` modules (e.g.
``aau/aau_models.py``): every stream-specific value (track, corridor width,
region, knots) is an argument, so a pipeline only has to pass its
configuration. The model is the current thalweg one (per-star mixture
likelihood, analytic error convolution, GP off-track weights).

What it adds to ``initialize_stream``:

* `table_to_arrays`: astropy Table to ragged ``(data, err)`` dicts. Missing
  values can be masked or NaN, and RVs can be left out.
* `install_robust_track_interpolation` replaces
  ``initialize_stream.interpolate_stream_tracks``, which bins stream_data in
  phi1 and fits a cubic spline that turns NaN when a bin is empty. Here empty
  (or thin) bins fall back to a known track, e.g. from galstreams.
* `make_bkg` puts the background phi2 gap exactly on the corridor that was
  cut out to make bkg_data.
* `make_stream` builds the stream RV knots on the phi1 grid.
* Coordinates are optional: RVs can be dropped from every component, and the
  CMD terms are only added when a flow or isochrone is given.
* Starting values are nested dicts; pack them with ``component.pack_params``
  before ``svi_helpers.run_SVI`` (``init_to_value`` only matches flat numpyro
  site names).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
from scipy.interpolate import InterpolatedUnivariateSpline as IUS
from thalweg import ModelComponent
from thalweg.distributions import MagLimSelectionFunction

import initialize_stream as init_stream
from initialization_helpers import (
    fit_phi1_scales_weights,
    fit_truncated_mixture,
    relabel_by_loc_continuity,
)

CMD_COORD = init_stream.CMD_COORD  # ("PS_g", "PS_r"): the key names stay, any (mag1, mag2) pair goes in
KIN_COORDS = ("pm1", "pm2", "radial_velocity")
TRACK_KEYS = ("phi2", "pm1", "pm2", "radial_velocity")

# Default table columns (GD-1 / AAU naming): coord -> (value column, error column)
DEFAULT_COLUMNS = {
    "pm1": ("pm_phi1_cosphi2_unrefl", "pm1_error"),
    "pm2": ("pm_phi2_unrefl", "pm2_error"),
    "radial_velocity": ("radial_velocity", "radial_velocity_error"),
}
DEFAULT_MAG_COLUMNS = ("g_0", "r_0")


def _as_float(col):
    """Column to a float numpy array, with NaN for masked entries."""
    a = np.ma.asarray(col)
    return np.ma.filled(a.astype("f8"), np.nan)


# -----------------------------------------------------------------------------
# Data
# -----------------------------------------------------------------------------
def table_to_arrays(tbl, use_rv=True, columns=None, mag_columns=DEFAULT_MAG_COLUMNS):
    """Convert an astropy Table to the ragged ``(data, err)`` format of thalweg.

    Each kinematic coordinate keeps only its valid stars (finite value, finite
    positive error), with ``<coord>_phi1``, ``<coord>_phi2`` and
    ``<coord>_valid`` alongside. The CMD keys keep the names in ``CMD_COORD``
    (``initialize_stream`` and ``plot_stream_cmd`` use them) and hold the
    ``mag_columns`` values.

    Parameters
    ----------
    tbl : astropy.table.Table
        Stars with ``phi1``, ``phi2``, the magnitude columns and the kinematic
        columns.
    use_rv : bool, optional
        Include radial velocities. Default True.
    columns : dict, optional
        ``{coord: (value column, error column)}`` for pm1, pm2 and
        radial_velocity. Default ``DEFAULT_COLUMNS``.
    mag_columns : tuple of str, optional
        The two magnitude columns. Default ``("g_0", "r_0")``.

    Returns
    -------
    data : dict
        Coordinate arrays (full-length phi1, phi2 and magnitudes; ragged
        kinematics).
    err : dict
        Errors of the kinematic coordinates.
    """
    columns = DEFAULT_COLUMNS if columns is None else columns
    phi1 = jnp.asarray(_as_float(tbl["phi1"]))
    phi2 = jnp.asarray(_as_float(tbl["phi2"]))
    data = {"phi1": phi1, "phi2": phi2}
    for key, col in zip(CMD_COORD, mag_columns, strict=True):
        data[key] = jnp.asarray(_as_float(tbl[col]))
    data[init_stream._phi1_key(CMD_COORD)] = phi1
    data[init_stream._phi2_key(CMD_COORD)] = phi2
    err = {}
    for coord in KIN_COORDS:
        if coord == "radial_velocity" and not use_rv:
            continue
        col, ecol = columns[coord]
        if col not in tbl.colnames:
            continue
        v = _as_float(tbl[col])
        e = _as_float(tbl[ecol])
        valid = np.isfinite(v) & np.isfinite(e) & (e > 0)
        data[coord] = jnp.asarray(v[valid])
        err[coord] = jnp.asarray(e[valid])
        data[init_stream._phi1_key(coord)] = phi1[valid]
        data[init_stream._phi2_key(coord)] = phi2[valid]
        data[init_stream._valid_mask_key(coord)] = jnp.asarray(valid)
    return data, err


def count_valid(tbl, col):
    """Count the finite values in a table column (0 if the column is missing).

    Parameters
    ----------
    tbl : astropy.table.Table
        The table.
    col : str
        Column name.

    Returns
    -------
    int
    """
    return int(np.isfinite(_as_float(tbl[col])).sum()) if col in tbl.colnames else 0


def decide_use_rv(ds, min_run=50, min_stream=10, rv_col="radial_velocity"):
    """Whether to model radial velocities, from the number of stars that have one.

    Parameters
    ----------
    ds : dict
        A data set with ``run_data`` and ``stream_data`` tables.
    min_run, min_stream : int, optional
        Minimum numbers of RVs in run_data and stream_data. Defaults 50 and 10.
    rv_col : str, optional
        RV column. Default ``"radial_velocity"``.

    Returns
    -------
    bool
        True if both minimums are met (printed with the counts).
    """
    n_run = count_valid(ds["run_data"], rv_col)
    n_str = count_valid(ds["stream_data"], rv_col)
    use = (n_run >= min_run) and (n_str >= min_stream)
    print(f"RVs: {n_run} in run_data, {n_str} in stream_data -> use_rv = {use}")
    return use


def get_coord_bounds(run_data, phi1_lim, phi2_lim, use_rv, n_grid=None):
    """Coordinate bounds and plot grids.

    phi1 and phi2 bounds are the fixed region limits; the pm (and rv) bounds are
    the run_data range, slightly padded.

    Parameters
    ----------
    run_data : dict or astropy.table.Table
        Run data with ``pm1``, ``pm2`` (and ``radial_velocity``).
    phi1_lim, phi2_lim : tuple of float
        Region limits.
    use_rv : bool
        Include radial_velocity.
    n_grid : dict, optional
        Grid points per coordinate (defaults 512 in phi1, 128 otherwise).

    Returns
    -------
    bounds : dict
        ``{coord: (lo, hi)}``.
    grids : dict
        ``{coord: linspace}``.
    """
    n_grid = {"phi1": 512, "phi2": 128, "pm1": 128, "pm2": 128, "radial_velocity": 128} | (n_grid or {})
    b = {"phi1": tuple(map(float, phi1_lim)), "phi2": tuple(map(float, phi2_lim))}
    for c in ("pm1", "pm2"):
        x = np.asarray(run_data[c])
        b[c] = (float(x.min()) - 1e-3, float(x.max()) + 1e-3)
    if use_rv:
        x = np.asarray(run_data["radial_velocity"])
        b["radial_velocity"] = (float(x.min()) - 1.0, float(x.max()) + 1.0)
    grids = {c: jnp.linspace(*b[c], n_grid[c]) for c in b}
    return b, grids


# -----------------------------------------------------------------------------
# Track interpolation (replaces initialize_stream.interpolate_stream_tracks)
# -----------------------------------------------------------------------------
def _robust_track(x, y, phi1_lim, fallback, bin_width=2.0, min_n=5):
    edges = np.arange(phi1_lim[0], phi1_lim[1] + bin_width, bin_width)
    centers = 0.5 * (edges[:-1] + edges[1:])
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    try:
        vals = np.asarray(fallback(centers), dtype=float)
    except KeyError:  # the fallback track has no such coordinate (e.g. no RVs)
        vals = np.full(len(centers), np.nanmedian(y) if np.isfinite(y).any() else 0.0)
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:], strict=True)):
        m = (x >= lo) & (x < hi) & np.isfinite(y)
        if m.sum() >= min_n:
            vals[i] = np.median(y[m])
    return IUS(centers, vals, k=1, ext=3)


def make_robust_track_interpolator(track_fn, bin_width=2.0, min_n=5):
    """Build a replacement for ``initialize_stream.interpolate_stream_tracks``.

    The replacement takes binned medians of stream_data (bins of ``bin_width``
    deg in phi1) and uses ``track_fn(phi1, key)`` in bins with fewer than
    ``min_n`` stars, then interpolates linearly. Keys: phi2, pm1, pm2,
    radial_velocity; a coordinate missing from the data (or from ``track_fn``)
    gets the fallback track (or zeros).

    Parameters
    ----------
    track_fn : callable
        ``track_fn(phi1, key)`` giving the fallback (e.g. literature) track.
    bin_width : float, optional
        Bin width, deg. Default 2.
    min_n : int, optional
        Minimum stars per bin. Default 5.

    Returns
    -------
    callable
        ``interpolate(stream_data, phi1_lim) -> {key: spline}``.
    """

    def interpolate(stream_data, phi1_lim):
        out = {}
        for coord in TRACK_KEYS:
            fb = lambda p, c=coord: track_fn(p, c)  # noqa: E731
            if coord not in stream_data:
                xs = np.linspace(phi1_lim[0], phi1_lim[1], 3)
                try:
                    out[coord] = IUS(xs, fb(xs), k=1, ext=3)
                except KeyError:
                    out[coord] = IUS(xs, np.zeros(3), k=1, ext=3)
                continue
            out[coord] = _robust_track(init_stream._coord_x(stream_data, coord), stream_data[coord],
                                       phi1_lim, fb, bin_width=bin_width, min_n=min_n)
        return out

    return interpolate


def install_robust_track_interpolation(track_fn, bin_width=2.0, min_n=5):
    """Replace ``initialize_stream.interpolate_stream_tracks`` with the robust version.

    ``make_bkg_model_component`` and ``make_stream_model_component`` call
    ``interpolate_stream_tracks`` internally, so this monkeypatches the module
    attribute.

    Parameters
    ----------
    track_fn : callable
        ``track_fn(phi1, key)`` fallback track.
    bin_width : float, optional
        Bin width, deg. Default 2.
    min_n : int, optional
        Minimum stars per bin. Default 5.

    Returns
    -------
    callable
        The installed interpolator (see `make_robust_track_interpolator`).
    """
    f = make_robust_track_interpolator(track_fn, bin_width=bin_width, min_n=min_n)
    init_stream.interpolate_stream_tracks = f
    return f


def track_spline(track_fn, key, phi1_lim, step=0.05):
    """Linear scipy spline of one track coordinate, e.g. the background gap centre.

    Parameters
    ----------
    track_fn : callable
        ``track_fn(phi1, key)``.
    key : str
        Track coordinate.
    phi1_lim : tuple of float
        phi1 range.
    step : float, optional
        Sampling step, deg. Default 0.05.

    Returns
    -------
    scipy.interpolate.InterpolatedUnivariateSpline
    """
    x = np.arange(phi1_lim[0], phi1_lim[1] + step, step)
    return IUS(x, track_fn(x, key), k=1, ext=3)


# -----------------------------------------------------------------------------
# Component surgery
# -----------------------------------------------------------------------------
def drop_coord(component, coord):
    """Copy of a ModelComponent without one coordinate.

    Parameters
    ----------
    component : thalweg.ModelComponent
        The component.
    coord : str or tuple
        Coordinate to remove.

    Returns
    -------
    thalweg.ModelComponent
    """
    cd = {k: v for k, v in component.coord_distributions.items() if k != coord}
    cp = {k: v for k, v in component.coord_parameters.items() if k != coord}
    cond = {k: v for k, v in (component.conditional_data or {}).items() if k != coord}
    return ModelComponent(name=component.name, coord_distributions=cd, coord_parameters=cp,
                          conditional_data=cond)


def _with_dummy_rv(data, coord_bounds):
    """Add a placeholder RV coordinate to the data and bounds.

    ``make_stream_model_component`` and ``make_offtrack_model_component`` always
    build an RV term; when RVs are not modelled, they get a placeholder here and
    the term is dropped afterwards.
    """
    d = dict(data)
    if "radial_velocity" not in d:
        d["radial_velocity"] = jnp.zeros(2)
        d[init_stream._phi1_key("radial_velocity")] = jnp.asarray(coord_bounds["phi1"])
        d[init_stream._phi2_key("radial_velocity")] = jnp.zeros(2)
    b = dict(coord_bounds)
    b.setdefault("radial_velocity", (-500.0, 500.0))
    return d, b


def make_bkg(data, stream_data, coord_bounds, use_rv, gap_center_spl, gap_half_width,
             knot_spacings, n_mixture=2, cmd_flow=None, cmd_norm_stats=None, gap_renormalize=True):
    """Background component with the phi2 gap on the cut-out corridor.

    Calls ``initialize_stream.make_bkg_model_component`` and then sets the gap
    centre and half width to the corridor that was removed from bkg_data.

    Parameters
    ----------
    data : dict
        Ragged background data.
    stream_data : dict
        Ragged stream data (needed by the builder).
    coord_bounds : dict
        Coordinate bounds.
    use_rv : bool
        Model radial velocities.
    gap_center_spl : callable
        phi1 -> phi2 of the corridor centre (e.g. `track_spline`).
    gap_half_width : float
        Half width of the corridor, deg.
    knot_spacings : sequence of float
        (phi1, phi2, pm1, pm2, rv) knot spacings.
    n_mixture : int, optional
        Kinematic mixture components. Default 2.
    cmd_flow, cmd_norm_stats : optional
        Background CMD flow and its statistics.
    gap_renormalize : bool, optional
        See ``make_bkg_model_component``; pass False for the background used on
        run_data. Default True.

    Returns
    -------
    thalweg.ModelComponent
    """
    coords = ["phi2", "pm1", "pm2"] + (["radial_velocity"] if use_rv else [])
    m = init_stream.make_bkg_model_component(
        coords=coords, knot_spacings=jnp.array(knot_spacings), n_mixture=n_mixture,
        coord_bounds=coord_bounds, data=data, stream_data=stream_data,
        cmd_flow=cmd_flow, cmd_norm_stats=cmd_norm_stats, gap_renormalize=gap_renormalize,
    )
    m.coord_parameters["phi2"]["gap_center_spl"] = gap_center_spl
    m.coord_parameters["phi2"]["gap_half_width"] = float(gap_half_width)
    return m


def make_stream(data, coord_bounds, use_rv, knot_spacings, stream_isochrone=None, selection_function=None,
                phi2_spline_k=3, rv_scale_prior=(5.0, 5.0), **kwargs):
    """Stream component with the RV knots on the phi1 grid, or without RVs.

    Parameters
    ----------
    data : dict
        Ragged stream data.
    coord_bounds : dict
        Coordinate bounds.
    use_rv : bool
        Model radial velocities.
    knot_spacings : sequence of float
        (phi1, phi2, pm1, pm2, rv) knot spacings.
    stream_isochrone : dict, optional
        Isochrone for the CMD term (``initialize_stream.load_stream_isochrone``).
    selection_function : object, optional
        Selection function for the CMD term.
    phi2_spline_k : int, optional
        Spline order of the phi2 track. Default 3.
    rv_scale_prior : tuple of float, optional
        (loc, scale) of the TruncatedNormal prior on the RV dispersion, km/s.
        Default (5, 5).
    **kwargs
        Passed to ``initialize_stream.make_stream_model_component``.

    Returns
    -------
    thalweg.ModelComponent
    """
    d, b = _with_dummy_rv(data, coord_bounds)
    m = init_stream.make_stream_model_component(
        knot_spacings=jnp.array(knot_spacings), coord_bounds=b, data=d,
        rv_min=-1.0, rv_max=1.0, stream_isochrone=stream_isochrone,
        selection_function=selection_function, **kwargs,
    )
    m.coord_parameters["phi2"]["spline_k"] = phi2_spline_k
    if not use_rv:
        return drop_coord(m, "radial_velocity")
    knots = init_stream.edge_knots(b["phi1"][0], b["phi1"][1], knot_spacings[4])  # ends at the phi1 limits
    K = knots.shape[0]
    rv = m.coord_parameters["radial_velocity"]
    rv["knots"] = knots
    rv["loc_vals"] = dist.Uniform(*b["radial_velocity"]).expand([K])
    rv["scale_vals"] = dist.TruncatedNormal(loc=rv_scale_prior[0], scale=rv_scale_prior[1], low=0.1,
                                            high=100).expand([K])
    rv["low"], rv["high"] = b["radial_velocity"]
    rv["clip_locs"] = b["radial_velocity"]
    return m


def make_offtrack(stream_model, stream_params, data, coord_bounds, use_rv, offtrack_dx, opts,
                  phi2_track_fn, track_min_sigma, n_sigma=3.0, max_track_dphi2=None,
                  track_scale_max_factor=3.0):
    """Off-track component on a lattice of nodes, tied to the fitted stream track.

    Each node's pm/RV centre is limited to the stream track +/- ``n_sigma``
    stream dispersions at the node's phi1, and its width to
    ``track_scale_max_factor`` dispersions (None = unbounded).

    Parameters
    ----------
    stream_model : thalweg.ModelComponent
        The stream component.
    stream_params : dict
        Its nested fitted parameters (Stage 2 or 3).
    data : dict
        Ragged run data.
    coord_bounds : dict
        Coordinate bounds.
    use_rv : bool
        Model radial velocities.
    offtrack_dx : sequence of float
        (phi1, phi2) node spacing.
    opts : dict
        Further keyword arguments of
        ``initialize_stream.make_offtrack_model_component`` (lattice, priors,
        GP settings).
    phi2_track_fn : callable
        phi1 -> phi2 of the track, for ``max_track_dphi2``.
    track_min_sigma : dict
        Per-coordinate floor on the stream dispersion.
    n_sigma : float, optional
        Window half width in dispersions. Default 3.
    max_track_dphi2 : float, optional
        Keep only nodes within this distance of the track, deg.
    track_scale_max_factor : float or None, optional
        Upper bound of the node widths in dispersions. Default 3.

    Returns
    -------
    component : thalweg.ModelComponent
    offtrack_phi12_locs : jax.Array, shape (K, 2)
        Node positions.
    track_init : dict
        Stream track at the nodes (``evaluate_stream_track_at_nodes``), for
        `offtrack_init_params`.
    """
    coords = ("pm1", "pm2", "radial_velocity") if use_rv else ("pm1", "pm2")
    stream_track = init_stream.make_stream_track(stream_model, stream_params, coords=coords)
    d, b = _with_dummy_rv(data, coord_bounds)
    off, locs = init_stream.make_offtrack_model_component(
        jnp.array(offtrack_dx), stream_model, b, data=d,
        stream_track=stream_track, track_min_sigma=track_min_sigma, n_sigma=n_sigma,
        phi2_track=phi2_track_fn, max_track_dphi2=max_track_dphi2,
        track_scale_max_factor=track_scale_max_factor, **opts,
    )
    if not use_rv:
        off = drop_coord(off, "radial_velocity")
    track_init = init_stream.evaluate_stream_track_at_nodes(stream_track, locs, track_min_sigma)
    return off, locs, track_init


# -----------------------------------------------------------------------------
# CMD terms
# -----------------------------------------------------------------------------
def bkg_cmd_log_probs(data, cmd_flow, cmd_norm_stats):
    """Per-star log density of the background CMD flow.

    What the background component precomputes for its ``FrozenLogProb`` term.

    Parameters
    ----------
    data : dict
        Ragged data with the ``CMD_COORD`` magnitudes.
    cmd_flow : flowjax distribution
        Trained flow.
    cmd_norm_stats : dict
        Its standardization statistics.

    Returns
    -------
    jax.Array
        Log density of each star.
    """
    from cmd_flow_density import CalibratedFlowDensity

    value = jnp.stack([data[CMD_COORD[0]], data[CMD_COORD[1]]], axis=-1)
    return CalibratedFlowDensity(flow=cmd_flow, norm_stats=cmd_norm_stats,
                                 x=init_stream._coord_x(data, CMD_COORD)).log_prob(value)


def make_selection_function(data, phi1_lim, phi2_lim, mode="empirical", maxmag=None,
                            phi1_bin=10.0, phi2_bin=None, quantile=0.98, width=0.15, min_stars=200,
                            mag_key=CMD_COORD[0]):
    """``MagLimSelectionFunction`` for the stream ``IsochroneCMD`` term.

    Parameters
    ----------
    data : dict
        Data with ``phi1``, ``phi2`` and ``mag_key``.
    phi1_lim, phi2_lim : tuple of float
        Region limits.
    mode : {"empirical", "hard_cut"}, optional
        ``"hard_cut"``: m_lim = ``maxmag`` everywhere. ``"empirical"``
        (default): m_lim(phi1, phi2) is the ``quantile`` of the observed
        magnitude in each cell, capped at ``maxmag``; cells with fewer than
        ``min_stars`` stars use the global value.
    maxmag : float, optional
        Magnitude cut of the sample.
    phi1_bin, phi2_bin : float, optional
        Cell sizes, deg. ``phi2_bin=None`` (default) uses one phi2 bin.
        Default phi1 bin 10.
    quantile : float, optional
        Default 0.98.
    width : float, optional
        Logistic width, mag. Default 0.15.
    min_stars : int, optional
        Default 200.
    mag_key : str, optional
        Magnitude key. Default ``CMD_COORD[0]``.

    Returns
    -------
    thalweg.distributions.MagLimSelectionFunction
    """
    phi1 = np.asarray(data["phi1"])
    phi2 = np.asarray(data["phi2"])
    mag = np.asarray(data[mag_key])
    maxmag = np.inf if maxmag is None else maxmag

    def _edges(lim, step):
        if step is None:
            return np.array([lim[0], lim[1]])
        e = np.arange(lim[0], lim[1] + 1e-6, step)
        return np.append(e, lim[1]) if e[-1] < lim[1] else e

    e1, e2 = _edges(phi1_lim, phi1_bin), _edges(phi2_lim, phi2_bin)
    c1, c2 = 0.5 * (e1[:-1] + e1[1:]), 0.5 * (e2[:-1] + e2[1:])
    glob = min(np.quantile(mag, quantile), maxmag) if mode == "empirical" else maxmag
    grid = np.full((len(c1), len(c2)), glob)
    if mode == "empirical":
        for i in range(len(c1)):
            for j in range(len(c2)):
                m = (phi1 >= e1[i]) & (phi1 < e1[i + 1]) & (phi2 >= e2[j]) & (phi2 < e2[j + 1])
                if m.sum() >= min_stars:
                    grid[i, j] = min(np.quantile(mag[m], quantile), maxmag)
    # MagLimSelectionFunction interpolates bilinearly, so it needs >= 2 nodes per axis
    if len(c1) < 2:
        c1, grid = np.array([phi1_lim[0], phi1_lim[1]]), np.repeat(grid, 2, axis=0)
    if len(c2) < 2:
        c2, grid = np.array([phi2_lim[0], phi2_lim[1]]), np.repeat(grid, 2, axis=1)
    print(f"selection function ({mode}): m_lim in [{grid.min():.2f}, {grid.max():.2f}] "
          f"on a {grid.shape} (phi1, phi2) grid, width={width}")
    return MagLimSelectionFunction(
        phi1_nodes=c1, phi2_nodes=c2, mlim_grid=grid, width=width,
        mag_min=float(mag.min()) - 1.0, mag_max=float(mag.max()) + 1.0,
    )


# -----------------------------------------------------------------------------
# Initial values
# -----------------------------------------------------------------------------
def _quick_phi1_init(phi1, knots):
    """phi1 GMM start without an optimizer.

    Each knot's weight is the fraction of stars nearest to it and each scale the
    local spread (half a spacing if a knot has too few stars).
    """
    x = np.asarray(phi1, dtype=float).ravel()
    kn = np.asarray(knots, dtype=float).ravel()
    spacing = float(np.diff(kn).mean())
    nearest = np.argmin(np.abs(x[:, None] - kn[None, :]), axis=1)
    w = np.clip(np.bincount(nearest, minlength=len(kn)).astype(float), 1, None)
    scales = np.full(len(kn), 0.5 * spacing)
    for k, c in enumerate(kn):
        m = np.abs(x - c) < 0.75 * spacing
        if m.sum() > 10:
            scales[k] = np.sqrt(np.mean((x[m] - c) ** 2))
    return jnp.asarray(np.clip(scales, 0.1 * spacing + 1e-3, None)), jnp.asarray(w / w.sum())


def _quick_mixture(y, n_mix, n_iter=50):
    """1D Gaussian mixture from a few EM iterations in numpy (truncation ignored).

    Starts from the quantiles of ``y``. Returns locs, scales and weights (each of
    length ``n_mix``).
    """
    y = np.asarray(y, dtype=float)
    y = y[np.isfinite(y)]
    if len(y) < 2 * n_mix:
        mu = np.nanmedian(y) if len(y) else 0.0
        sd = np.nanstd(y) if len(y) > 1 else 1.0
        return np.full(n_mix, mu), np.full(n_mix, max(sd, 1e-3)), np.full(n_mix, 1.0 / n_mix)
    loc = np.quantile(y, (np.arange(n_mix) + 0.5) / n_mix)
    scale = np.full(n_mix, np.std(y) / n_mix + 1e-6)
    w = np.full(n_mix, 1.0 / n_mix)
    floor = 1e-3 * (np.ptp(y) + 1e-6)
    for _ in range(n_iter):
        logp = -0.5 * ((y[:, None] - loc) / scale) ** 2 - np.log(scale) + np.log(w)
        logp -= logp.max(axis=1, keepdims=True)
        r = np.exp(logp)
        r /= r.sum(axis=1, keepdims=True)
        nk = r.sum(axis=0) + 1e-12
        w = nk / len(y)
        loc = (r * y[:, None]).sum(axis=0) / nk
        scale = np.sqrt((r * (y[:, None] - loc) ** 2).sum(axis=0) / nk) + floor
    return loc, scale, w


def bkg_init_params(bkg_model, bkg_data, n_mixture=2, min_n=100, method="quick", verbose=True):
    """Compute starting values for the background component.

    phi1 GMM weights and scales, phi2 tilt 0, and per-knot mixtures for
    pm1/pm2/rv fitted to the stars around each knot (the window grows until it
    holds ``min_n`` stars), relabelled so the components are continuous in phi1.

    Parameters
    ----------
    bkg_model : thalweg.ModelComponent
        The background component.
    bkg_data : dict
        Ragged background data.
    n_mixture : int, optional
        Mixture components per knot. Default 2.
    min_n : int, optional
        Minimum stars per knot window. Default 100.
    method : {"quick", "fit"}, optional
        ``"quick"`` (default): moments and a short numpy EM (seconds); SVI
        does the actual fitting. ``"fit"``: the optimizer-based fits of
        ``initialization_helpers`` (slow on large samples).
    verbose : bool, optional
        Print the mean starting values. Default True.

    Returns
    -------
    dict
        Nested starting values.

    Raises
    ------
    ValueError
        For an unknown ``method``.
    """
    if method not in ("quick", "fit"):
        msg = f"method must be 'quick' or 'fit', not {method!r}"
        raise ValueError(msg)
    init = {}
    p1 = bkg_model.coord_parameters["phi1"]
    knots = jnp.asarray(p1["locs"]).ravel()
    if method == "quick":
        scales, weights = _quick_phi1_init(bkg_data["phi1"], knots)
    else:
        scales, weights, _ = fit_phi1_scales_weights(
            bkg_data["phi1"], knots, float(np.ravel(p1["low"])[0]), float(np.ravel(p1["high"])[0])
        )
    init["phi1"] = {"mixing_distribution": weights, "scales": scales}
    n2 = bkg_model.coord_parameters["phi2"]["knots"].shape[-1]
    init["phi2"] = {"a_vals": jnp.zeros(n2)}

    for coord in KIN_COORDS:
        if coord not in bkg_model.coord_distributions:
            continue
        cp = bkg_model.coord_parameters[coord]
        low, high = float(cp["low"]), float(cp["high"])
        kn = np.asarray(cp["knots"]).ravel()
        spacing = float(np.diff(kn).mean())
        x = np.asarray(init_stream._coord_x(bkg_data, coord))
        y = np.asarray(bkg_data[coord])
        L = np.zeros((n_mixture, len(kn)))
        S = np.zeros_like(L)
        W = np.zeros_like(L)
        for j, k in enumerate(kn):
            hw = spacing / 2
            m = np.abs(x - k) < hw
            while m.sum() < min_n and hw < (kn[-1] - kn[0]):
                hw *= 1.5
                m = np.abs(x - k) < hw
            if method == "quick":
                loc, scale, w = _quick_mixture(y[m], n_mixture)
                loc = np.clip(loc, low, high)
            else:
                loc, scale, w, _ = fit_truncated_mixture(y[m], low, high, n_mixture)
            L[:, j], S[:, j], W[:, j] = np.asarray(loc), np.asarray(scale), np.asarray(w)
        L, S, W = relabel_by_loc_continuity(L, S, W)
        loc_lo, loc_hi = (-499.0, 499.0) if coord == "radial_velocity" else (-9.9, 9.9)
        s_min = 0.11 if coord == "radial_velocity" else 3e-3
        init[coord] = {
            "loc_vals": jnp.asarray(np.clip(L, loc_lo, loc_hi)),
            "scale_vals": jnp.asarray(np.maximum(S, s_min)),
            "mixing_vals": jnp.asarray(np.log(np.clip(W, 1e-4, None))),
        }
        if verbose:
            print(f"bkg {coord}: init locs {np.round(L.mean(axis=1), 2)}, scales {np.round(S.mean(axis=1), 2)}")
    return init


def stream_init_params(stream_model, stream_data, coord_bounds, start_scale=None):
    """Compute starting values for the stream component.

    Uniform phi1 weights, and the binned stream_data track (fallback track in
    empty bins) for every track coordinate; zero CMD offsets if there is a CMD
    term. Call `install_robust_track_interpolation` first.

    Parameters
    ----------
    stream_model : thalweg.ModelComponent
        The stream component.
    stream_data : dict
        Ragged stream data.
    coord_bounds : dict
        Coordinate bounds (the track is clipped just inside them).
    start_scale : dict, optional
        Starting widths per coordinate (defaults phi2 0.3, pm 0.15,
        radial_velocity 5).

    Returns
    -------
    dict
        Nested starting values.
    """
    start_scale = {"phi2": 0.3, "pm1": 0.15, "pm2": 0.15, "radial_velocity": 5.0} | (start_scale or {})
    init = {}
    p1 = stream_model.coord_parameters["phi1"]
    knots = jnp.asarray(p1["locs"]).ravel()
    K = len(knots)
    spacing = float(np.diff(np.asarray(knots)).mean())
    init["phi1"] = {"mixing_distribution": jnp.ones(K) / K, "scales": jnp.full(K, spacing)}
    tracks = init_stream.interpolate_stream_tracks(stream_data, coord_bounds["phi1"])
    for coord in TRACK_KEYS:
        if coord not in stream_model.coord_distributions:
            continue
        kn = np.asarray(stream_model.coord_parameters[coord]["knots"])
        lo, hi = coord_bounds[coord]
        loc = np.clip(tracks[coord](kn), lo + 1e-3, hi - 1e-3)
        init[coord] = {"loc_vals": jnp.asarray(loc), "scale_vals": jnp.full(len(kn), start_scale[coord])}
    if CMD_COORD in stream_model.coord_distributions:
        knots = getattr(stream_model.coord_distributions[CMD_COORD], "keywords", {}).get("dm_knots")
        dm0 = 0.0 if knots is None else jnp.zeros(len(knots))
        init[CMD_COORD] = {"dm_offset": dm0, "color_offset": 0.0, "color_scale": 0.05}
    return init


def offtrack_init_params(offtrack_model, track_init, n_nodes, weight_prior, kinematics_gp=False):
    """Stage 4 starting values for the off-track nodes.

    Parameters
    ----------
    offtrack_model : thalweg.ModelComponent
        The off-track component.
    track_init : dict
        Stream track at the nodes, from `make_offtrack`.
    n_nodes : int
        Number of nodes.
    weight_prior : {"dirichlet", "softmax", "gp"}
        Weight prior of the component: uniform probabilities for
        ``"dirichlet"``, zeros (log-amplitudes or whitened GP values)
        otherwise.
    kinematics_gp : bool, optional
        If True the kinematic ``loc_vals`` are the whitened GP values, started
        at zero (every node on the track). Default False.

    Returns
    -------
    dict
        Nested starting values.
    """
    # dirichlet: probabilities; softmax: log-amplitudes; gp: whitened z (zeros = uniform)
    init_mix = jnp.ones(n_nodes) / n_nodes if weight_prior == "dirichlet" else jnp.zeros(n_nodes)
    off_init = {("phi1", "phi2"): {"mixing_distribution": init_mix}}
    for c in KIN_COORDS:
        if c in offtrack_model.coord_distributions:
            # with kinematics_gp the loc site is whitened z; zeros = every node on the stream track
            off_init[c] = {"loc_vals": jnp.zeros(n_nodes) if kinematics_gp else track_init[c][0],
                           "scale_vals": track_init[c][1]}
    return off_init


def median_params(model, guide, svi_results):
    """Nested parameters at the guide's median (not a random draw).

    Parameters
    ----------
    model : thalweg.ModelComponent or thalweg.ComponentMixtureModel
        The fitted model.
    guide : numpyro.infer.autoguide.AutoGuide
        The guide.
    svi_results : numpyro.infer.svi.SVIRunResult
        The SVI result.

    Returns
    -------
    dict
    """
    return model.expand_numpyro_params(guide.median(svi_results.params))


__all__ = [n for n in dir() if not n.startswith("_") and n not in ("jax", "jnp", "np", "dist", "IUS")]
del jax
