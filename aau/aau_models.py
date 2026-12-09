"""
Model construction for AAU, built on the GD-1 helpers in ``stream-models/scripts``
(``initialize_stream``, ``svi_helpers``, ``initialization_helpers``,
``plot_stream_cmd``) and the current stream-membership package
(per-star joint mixture likelihood with analytic error convolution, softmax
off-track weights).

What this module adds on top of the GD-1 code, and why:

* ``table_to_arrays``: like ``svi_helpers.table_to_arrays`` but also drops
  NaN values (DES-only stars have NaN proper motions rather than masked ones)
  and can leave out radial velocities entirely.
* ``robust_interpolate_stream_tracks`` replaces
  ``initialize_stream.interpolate_stream_tracks`` (monkeypatched on import).
  The GD-1 version bins stream_data into 21-32 phi1 bins and fits a cubic
  spline; with a few hundred AAU stars many bins are empty, the spline turns
  NaN, and the stream priors (centered on it) break. Here empty bins fall back
  to the Li+21 galstreams track.
* Background phi2 gap: ``make_bkg_model_component`` hardcodes the GD-1 width
  (``stream_inputs['GD-1']['width']/2``) and centers the gap on binned
  stream_data. We set it to the exact corridor used to build bkg_data (Li+21
  track, including the kink, +/- ON_SKY_HALF_WIDTH).
* Stream RV knots: ``make_stream_model_component`` builds them with
  ``jnp.arange(rv_min, rv_max, spacing)``, i.e. in km/s, not in phi1. That
  happens to roughly cover phi1 for GD-1 but not for AAU, so we rebuild them on
  the phi1 grid.
* Optional coordinates: RVs are dropped from every component when there are
  too few; the CMD terms are only added for the "full" data set.
* ``pack``-ed initial values: run_SVI's ``init_to_value`` only matches flat
  numpyro site names ("stream:phi2:loc_vals"), so nested init dicts are packed
  with ``component.pack_params`` first.
"""

from __future__ import annotations

import sys

import aau_config as cfg

if str(cfg.SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(cfg.SCRIPTS_DIR))

import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import numpyro.distributions as dist  # noqa: E402
from scipy.interpolate import InterpolatedUnivariateSpline as IUS  # noqa: E402
from thalweg import FromDist, ModelComponent  # noqa: E402
from thalweg.distributions import MagLimSelectionFunction  # noqa: E402

import contamination as contam  # noqa: E402
import initialize_stream as init_stream  # noqa: E402

CMD_COORD = init_stream.CMD_COORD  # ("PS_g", "PS_r"): holds DES g_0, r_0 here
KIN_COORDS = ("pm1", "pm2", "radial_velocity")
_COLS = {
    "pm1": ("pm_phi1_cosphi2_unrefl", "pm1_error"),
    "pm2": ("pm_phi2_unrefl", "pm2_error"),
    "radial_velocity": ("radial_velocity", "radial_velocity_error"),
}


# -----------------------------------------------------------------------------
# Data
# -----------------------------------------------------------------------------
def table_to_arrays(tbl, use_rv=True):
    """astropy Table -> (data, err) dicts in the ragged per-coordinate format
    of the current ComponentMixtureModel. The CMD keys keep the GD-1 names
    ("PS_g", "PS_r") because initialize_stream/plot_stream_cmd hardcode them;
    for AAU they hold DES g_0 and r_0."""
    phi1 = jnp.asarray(np.asarray(tbl["phi1"], dtype="f8"))
    phi2 = jnp.asarray(np.asarray(tbl["phi2"], dtype="f8"))
    data = {"phi1": phi1, "phi2": phi2}
    data["PS_g"] = jnp.asarray(np.asarray(tbl["g_0"], dtype="f8"))
    data["PS_r"] = jnp.asarray(np.asarray(tbl["r_0"], dtype="f8"))
    data[init_stream._phi1_key(CMD_COORD)] = phi1
    data[init_stream._phi2_key(CMD_COORD)] = phi2
    err = {}
    for coord in KIN_COORDS:
        if coord == "radial_velocity" and not use_rv:
            continue
        col, ecol = _COLS[coord]
        v = np.asarray(tbl[col], dtype="f8")
        e = np.asarray(tbl[ecol], dtype="f8")
        valid = np.isfinite(v) & np.isfinite(e) & (e > 0)
        data[coord] = jnp.asarray(v[valid])
        err[coord] = jnp.asarray(e[valid])
        data[init_stream._phi1_key(coord)] = phi1[valid]
        data[init_stream._phi2_key(coord)] = phi2[valid]
        data[init_stream._valid_mask_key(coord)] = jnp.asarray(valid)
    return data, err


def decide_use_rv(ds, min_run=None, min_stream=None):
    min_run = cfg.MIN_RV_RUN if min_run is None else min_run  # read cfg at call time (notebook autoreload)
    min_stream = cfg.MIN_RV_STREAM if min_stream is None else min_stream  # read cfg at call time (notebook autoreload)
    n_run = int(np.isfinite(np.asarray(ds["run_data"]["radial_velocity"], dtype=float)).sum())
    n_str = int(np.isfinite(np.asarray(ds["stream_data"]["radial_velocity"], dtype=float)).sum())
    use = (n_run >= min_run) and (n_str >= min_stream)
    print(f"RVs: {n_run} in run_data, {n_str} in stream_data -> use_rv = {use}")
    return use


def get_coord_bounds(run_data, use_rv):
    """phi1/phi2 bounds are the fixed config limits (so both data sets share
    the same knots); pm/rv bounds come from run_data."""
    b = {"phi1": tuple(map(float, cfg.PHI1_LIM)), "phi2": tuple(map(float, cfg.PHI2_LIM))}
    for c in ("pm1", "pm2"):
        x = np.asarray(run_data[c])
        b[c] = (float(x.min()) - 1e-3, float(x.max()) + 1e-3)
    if use_rv:
        x = np.asarray(run_data["radial_velocity"])
        b["radial_velocity"] = (float(x.min()) - 1.0, float(x.max()) + 1.0)
    # Plot grids: 0.25 deg in phi1, 0.125 deg in phi2 (AAU samples are small,
    # so finer bins are mostly shot noise).
    grids = {
        "phi1": jnp.linspace(*b["phi1"], 145),
        "phi2": jnp.linspace(*b["phi2"], 61),
        "pm1": jnp.linspace(*b["pm1"], 81),
        "pm2": jnp.linspace(*b["pm2"], 81),
    }
    if use_rv:
        grids["radial_velocity"] = jnp.linspace(*b["radial_velocity"], 81)
    return b, grids


# -----------------------------------------------------------------------------
# Track interpolation (replaces initialize_stream.interpolate_stream_tracks)
# -----------------------------------------------------------------------------
def _robust_track(x, y, phi1_lim, track_key, bin_width=2.0, min_n=5):
    edges = np.arange(phi1_lim[0], phi1_lim[1] + bin_width, bin_width)
    centers = 0.5 * (edges[:-1] + edges[1:])
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    vals = cfg.track_value(centers, track_key).astype(float)
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        m = (x >= lo) & (x < hi) & np.isfinite(y)
        if m.sum() >= min_n:
            vals[i] = np.median(y[m])
    return IUS(centers, vals, k=1, ext=3)


def robust_interpolate_stream_tracks(stream_data, phi1_lim):
    keys = {"phi2": "phi2", "pm1": "pm1", "pm2": "pm2", "radial_velocity": "rv"}
    out = {}
    for coord, tkey in keys.items():
        if coord not in stream_data:
            out[coord] = IUS(np.array([phi1_lim[0], np.mean(phi1_lim), phi1_lim[1]]),
                             cfg.track_value(np.array([phi1_lim[0], np.mean(phi1_lim), phi1_lim[1]]), tkey),
                             k=1, ext=3)
            continue
        out[coord] = _robust_track(init_stream._coord_x(stream_data, coord), stream_data[coord], phi1_lim, tkey)
    return out


init_stream.interpolate_stream_tracks = robust_interpolate_stream_tracks


def corridor_center_spline():
    """Exact center of the on-sky corridor (Li+21 track, piecewise linear with
    the kink), as a scipy spline for LinearGradientSplineWithGap."""
    x = np.arange(cfg.PHI1_LIM[0], cfg.PHI1_LIM[1] + 0.05, 0.05)
    return IUS(x, cfg.track_value(x, "phi2"), k=1, ext=3)


# -----------------------------------------------------------------------------
# Component surgery
# -----------------------------------------------------------------------------
def drop_coord(component, coord):
    """A copy of ``component`` without ``coord``."""
    cd = {k: v for k, v in component.coord_distributions.items() if k != coord}
    cp = {k: v for k, v in component.coord_parameters.items() if k != coord}
    cond = {k: v for k, v in (component.conditional_data or {}).items() if k != coord}
    return ModelComponent(name=component.name, coord_distributions=cd, coord_parameters=cp,
                          conditional_data=cond)


def _with_dummy_rv(data, coord_bounds):
    """make_stream/offtrack_model_component always build an RV term. When we
    don't model RVs, give them a harmless placeholder and drop it afterwards."""
    d = dict(data)
    if "radial_velocity" not in d:
        d["radial_velocity"] = jnp.zeros(2)
        d[init_stream._phi1_key("radial_velocity")] = jnp.asarray(coord_bounds["phi1"])
        d[init_stream._phi2_key("radial_velocity")] = jnp.zeros(2)
    b = dict(coord_bounds)
    b.setdefault("radial_velocity", (-500.0, 500.0))
    return d, b


def make_bkg(data, stream_data, coord_bounds, use_rv, cmd_flow=None, cmd_norm_stats=None,
             gap_renormalize=True, knot_spacings=None, n_mixture=None,
             mask_renormalize=None):
    """Background component. mask_renormalize (None = cfg.BKG_MASK_RENORMALIZE): renormalize the
    phi2 term over the unmasked phi2 range at each phi1 (holes from cfg.MASK_OBJECTS)."""
    knot_spacings = cfg.BKG_KNOT_SPACINGS if knot_spacings is None else knot_spacings  # read cfg at call time (notebook autoreload)
    n_mixture = cfg.N_MIXTURE if n_mixture is None else n_mixture  # read cfg at call time (notebook autoreload)
    coords = ["phi2", "pm1", "pm2"] + (["radial_velocity"] if use_rv else [])
    m = init_stream.make_bkg_model_component(
        coords=coords, knot_spacings=jnp.array(knot_spacings), n_mixture=n_mixture,
        coord_bounds=coord_bounds, data=data, stream_data=stream_data,
        cmd_flow=cmd_flow, cmd_norm_stats=cmd_norm_stats, gap_renormalize=gap_renormalize,
    )
    m.coord_parameters["phi2"]["gap_center_spl"] = corridor_center_spline()
    m.coord_parameters["phi2"]["gap_half_width"] = cfg.ON_SKY_HALF_WIDTH
    if mask_renormalize is None:
        mask_renormalize = getattr(cfg, "BKG_MASK_RENORMALIZE", False)
    if mask_renormalize:
        circ = cfg.mask_circles_phi12()
        # keep only holes that reach into the region
        lo1, hi1 = cfg.PHI1_LIM; lo2, hi2 = cfg.PHI2_LIM
        keep = ((circ[:, 0] + circ[:, 2] > lo1) & (circ[:, 0] - circ[:, 2] < hi1)
                & (circ[:, 1] + circ[:, 2] > lo2) & (circ[:, 1] - circ[:, 2] < hi2))
        if keep.any():
            # global normalization (see LinearGradientSplineWithGap): the phi1 GMM is the
            # density without holes, and the dip in counts across a hole comes from geometry
            m.coord_parameters["phi2"]["mask_circles"] = jnp.asarray(circ[keep])
            m.coord_parameters["phi2"]["x_dist"] = FromDist("phi1")
            m.coord_parameters["phi2"]["x_grid"] = jnp.linspace(*map(float, coord_bounds["phi1"]), 3401)
    return m


def make_stream(data, coord_bounds, use_rv, stream_isochrone=None, selection_function=None,
                knot_spacings=None, **kwargs):
    knot_spacings = cfg.STREAM_KNOT_SPACINGS if knot_spacings is None else knot_spacings  # read cfg at call time (notebook autoreload)
    d, b = _with_dummy_rv(data, coord_bounds)
    m = init_stream.make_stream_model_component(
        knot_spacings=jnp.array(knot_spacings), coord_bounds=b, data=d,
        rv_min=-1.0, rv_max=1.0, stream_isochrone=stream_isochrone,
        selection_function=selection_function, **kwargs,
    )
    m.coord_parameters["phi2"]["spline_k"] = cfg.STREAM_PHI2_SPLINE_K
    if not use_rv:
        return drop_coord(m, "radial_velocity")
    # rebuild the RV knots on the phi1 grid (see module docstring)
    knots = init_stream.edge_knots(b["phi1"][0], b["phi1"][1], knot_spacings[4])  # ends at the phi1 limits
    K = knots.shape[0]
    rv = m.coord_parameters["radial_velocity"]
    rv["knots"] = knots
    rv["loc_vals"] = dist.Uniform(*b["radial_velocity"]).expand([K])
    rv["scale_vals"] = dist.TruncatedNormal(loc=5.0, scale=5.0, low=0.1, high=100).expand([K])
    rv["low"], rv["high"] = b["radial_velocity"]
    rv["clip_locs"] = b["radial_velocity"]
    return m


def make_offtrack(stream_model, stream_params, data, coord_bounds, use_rv,
                  offtrack_dx=None, opts=None,
                  track_min_sigma=None, n_sigma=None,
                  max_track_dphi2=None,
                  track_scale_max_factor=None):
    """Off-track component on a lattice of nodes (init_stream.make_offtrack_model_component).
    With ``max_track_dphi2`` set, only nodes within that many degrees in phi2 of
    the Li+21 track are kept. Returns (component, node locations (K, 2),
    stream track evaluated at the nodes)."""
    offtrack_dx = cfg.OFFTRACK_DX if offtrack_dx is None else offtrack_dx  # read cfg at call time (notebook autoreload)
    opts = cfg.OFFTRACK_OPTS if opts is None else opts  # read cfg at call time (notebook autoreload)
    track_min_sigma = cfg.TRACK_MIN_SIGMA if track_min_sigma is None else track_min_sigma  # read cfg at call time (notebook autoreload)
    n_sigma = cfg.OFFTRACK_N_SIGMA if n_sigma is None else n_sigma  # read cfg at call time (notebook autoreload)
    max_track_dphi2 = cfg.OFFTRACK_MAX_TRACK_DPHI2 if max_track_dphi2 is None else max_track_dphi2  # read cfg at call time (notebook autoreload)
    track_scale_max_factor = cfg.OFFTRACK_TRACK_SCALE_MAX_FACTOR if track_scale_max_factor is None else track_scale_max_factor  # read cfg at call time (notebook autoreload)
    coords = ("pm1", "pm2", "radial_velocity") if use_rv else ("pm1", "pm2")
    stream_track = init_stream.make_stream_track(stream_model, stream_params, coords=coords)
    d, b = _with_dummy_rv(data, coord_bounds)
    excl = getattr(cfg, "OFFTRACK_EXCLUDE_NODES_FILE", None)
    exclude_locs = None
    if excl:  # no-feature test: drop the nodes listed in the file (cfg.OFFTRACK_EXCLUDE_NODES_FILE)
        exclude_locs = np.asarray(np.load(excl)["locs"], float)
        print(f"make_offtrack: excluding {len(exclude_locs)} nodes listed in {excl} (no-feature model)")
    off, locs = init_stream.make_offtrack_model_component(
        jnp.array(offtrack_dx), stream_model, b, data=d,
        stream_track=stream_track, track_min_sigma=track_min_sigma, n_sigma=n_sigma,
        phi2_track=lambda x: cfg.track_value(x, "phi2"), max_track_dphi2=max_track_dphi2,
        track_scale_max_factor=track_scale_max_factor, exclude_locs=exclude_locs, **opts,
    )
    if not use_rv:
        off = drop_coord(off, "radial_velocity")
    track_init = init_stream.evaluate_stream_track_at_nodes(stream_track, locs, track_min_sigma)
    return off, locs, track_init


# -----------------------------------------------------------------------------
# Contamination component (Stage 2)
# -----------------------------------------------------------------------------
class ErrorWindowUniform(contam.WindowUniform):
    """`contamination.WindowUniform` with per-star edges, for a selection whose
    width depends on each star's measurement error. The AAU PM-track selection
    is |pm - track(phi1)| < sqrt(PM_TOL^2 + (PM_NSIG err)^2), so a background
    star with error e can only be in stream_data inside its own window, and its
    observed-PM density there is 1 / (window width). The likelihood is
    conditional on the errors anyway (the stream term is convolved with them).

    On the data (values with the same shape as `star_lo`) the per-star edges
    are used. Anywhere else (plot grids, sampling) the tabulated phi1 window is
    used, which `contamination_windows` sets to the median per-star width, so
    the grid plots of this term are only approximate.
    """

    def __init__(self, x, window_x, window_lo, window_hi, star_lo, star_hi, log_offset=0.0,
                 outside_log_prob=-1e4, validate_args=None):
        self.star_lo = jnp.asarray(star_lo)
        self.star_hi = jnp.asarray(star_hi)
        super().__init__(x, window_x, window_lo, window_hi, log_offset=log_offset,
                         outside_log_prob=outside_log_prob, validate_args=validate_args)

    def log_prob(self, value, x=None):
        value = jnp.asarray(value)
        if value.shape != self.star_lo.shape:
            return super().log_prob(value, x=x)
        lo, hi = self.star_lo, self.star_hi
        inside = (value >= lo) & (value <= hi)
        return jnp.where(inside, -jnp.log(jnp.maximum(hi - lo, 1e-12)) + self.log_offset,
                         self.outside_log_prob)


def contamination_windows(data, err, coord_bounds, use_rv, n_grid=1001, bin_width=2.0):
    """Selection windows of stream_data in the format of scripts/contamination.py.

    phi2: Li+21 track +/- ON_SKY_HALF_WIDTH, inside PHI2_LIM.
    pm1, pm2: per star, track(phi1) +/- sqrt(PM_TOL^2 + (PM_NSIG err)^2), inside
        the rough PM box ("star_lo"/"star_hi"); the tabulated edges use the
        running median of that half width (for plots only).
    radial_velocity: Li+21 RV track +/- RV_MAX_DEV (the RV cut in notebook 2),
        inside coord_bounds; coord_bounds if RV_MAX_DEV is None.
    """
    import aau_select as sel

    x = np.linspace(*cfg.PHI1_LIM, n_grid)
    hw = cfg.ON_SKY_HALF_WIDTH
    c = cfg.track_value(x, "phi2")
    w = {"phi2": {"x": x, "lo": np.maximum(c - hw, cfg.PHI2_LIM[0]), "hi": np.minimum(c + hw, cfg.PHI2_LIM[1])}}

    edges = np.arange(cfg.PHI1_LIM[0], cfg.PHI1_LIM[1] + bin_width, bin_width)
    for k, box in zip(("pm1", "pm2"), sel.pm_box()):
        p1 = np.asarray(init_stream._coord_x(data, k))
        hw_star = sel.pm_track_half_width(err[k])
        c_star = cfg.track_value(p1, k)
        med = np.array([np.median(hw_star[(p1 >= a) & (p1 < b)]) if np.any((p1 >= a) & (p1 < b)) else np.nan
                        for a, b in zip(edges[:-1], edges[1:])])
        cen = 0.5 * (edges[:-1] + edges[1:])
        ok = np.isfinite(med)
        hw_grid = np.interp(x, cen[ok], med[ok]) if ok.any() else np.full_like(x, cfg.PM_TOL)
        cg = cfg.track_value(x, k)
        w[k] = {"x": x, "lo": np.maximum(cg - hw_grid, box[0]), "hi": np.minimum(cg + hw_grid, box[1]),
                "star_lo": np.maximum(c_star - hw_star, box[0]), "star_hi": np.minimum(c_star + hw_star, box[1])}
        print(f"contamination {k}: per-star window half width {np.min(hw_star):.2f}-{np.max(hw_star):.2f} "
              f"(median {np.median(hw_star):.2f}) mas/yr")

    if use_rv:
        lo_b, hi_b = coord_bounds["radial_velocity"]
        if cfg.RV_MAX_DEV is None:
            w["radial_velocity"] = {"x": x, "lo": np.full_like(x, lo_b), "hi": np.full_like(x, hi_b)}
        else:
            cr = cfg.track_value(x, "rv")
            w["radial_velocity"] = {"x": x, "lo": np.maximum(cr - cfg.RV_MAX_DEV, lo_b),
                                    "hi": np.minimum(cr + cfg.RV_MAX_DEV, hi_b)}
    return w


def selected_flow_log_probs(data, cmd_flow, cmd_norm_stats, selection_function,
                            g_lim=(cfg.CMD_MINMAG - 1.0, cfg.MAXMAG_FULL + 1.0), color_lim=(-1.0, 2.0),
                            dg=0.02, dcolor=0.005, phi1_step=1.0, verbose=True):
    """Background CMD flow density restricted to a selected sample:

        lp_i = flow_lp_i + log S(g_i; phi1_i, phi2_i) - log Z(phi1_i, phi2_i),
        Z(phi1, phi2) = int int p_flow(g, r | phi1) S(g; phi1, phi2) dg dr,

    the same renormalization the stream IsochroneCMD gets from its selection
    function. Z is integrated on a (g, g - r) grid (dg dr = dg d(g - r), unit
    Jacobian) at phi1 every `phi1_step` deg and at the selection function's
    phi2 cell centres, then interpolated to each star (nearest phi2 cell,
    linear in phi1). Returns (per-star log probs, dict with the Z table)."""
    from cmd_flow_density import CalibratedFlowDensity
    from stream_models import bkg_cmd_log_probs

    sf = selection_function
    gg = np.arange(g_lim[0], g_lim[1] + 1e-9, dg)
    cc = np.arange(color_lim[0], color_lim[1] + 1e-9, dcolor)
    G, C = np.meshgrid(gg, cc, indexing="ij")
    val = jnp.asarray(np.stack([G.ravel(), (G - C).ravel()], axis=-1))
    p1_grid = np.arange(cfg.PHI1_LIM[0], cfg.PHI1_LIM[1] + 1e-9, phi1_step)
    p2_nodes = np.asarray(sf.phi2_nodes)
    flow_d = CalibratedFlowDensity(flow=cmd_flow, norm_stats=cmd_norm_stats, x=jnp.zeros(val.shape[0]))
    Z = np.empty((len(p1_grid), len(p2_nodes)))
    Z_total = np.empty(len(p1_grid))
    for j, x in enumerate(p1_grid):
        p = np.exp(np.asarray(flow_d.log_prob(val, x=jnp.full(val.shape[0], x)))).reshape(G.shape)
        Z_total[j] = np.trapezoid(np.trapezoid(p, cc, axis=1), gg)
        for k, y in enumerate(p2_nodes):
            S = np.exp(np.asarray(sf.log_S(jnp.asarray(gg), x, y)))  # S depends on g only
            Z[j, k] = np.trapezoid(np.trapezoid(p, cc, axis=1) * S, gg)
    phi1 = np.asarray(data["phi1"])
    phi2 = np.asarray(data["phi2"])
    k_star = np.abs(phi2[:, None] - p2_nodes[None, :]).argmin(axis=1)
    logZ_star = np.empty(len(phi1))
    for k in range(len(p2_nodes)):
        m = k_star == k
        logZ_star[m] = np.interp(phi1[m], p1_grid, np.log(Z[:, k]))
    flow_lp = np.asarray(bkg_cmd_log_probs(data, cmd_flow, cmd_norm_stats))
    log_s = np.asarray(sf.log_S(jnp.asarray(data[CMD_COORD[0]]), jnp.asarray(phi1), jnp.asarray(phi2)))
    if verbose:
        print(f"contamination CMD: flow renormalized to the selection function; Z(phi1) in "
              f"[{Z.min():.3f}, {Z.max():.3f}] (unselected flow mass on the grid: "
              f"[{Z_total.min():.4f}, {Z_total.max():.4f}])")
    info = {"phi1": p1_grid, "phi2": p2_nodes, "Z": Z, "Z_total": Z_total}
    return jnp.asarray(flow_lp + log_s - logZ_star), info


def make_contamination(stream_model, data, err, coord_bounds, use_rv, cmd_flow=None, cmd_norm_stats=None,
                       selection_function=None):
    """Stage 2 contamination component (scripts/contamination.py) with the same
    coordinates as `stream_model`, on the AAU selection windows. The pm1/pm2
    terms use the per-star windows (ErrorWindowUniform).

    selection_function: the MagLimSelectionFunction of `data` (selfn_stream in
    the notebooks). If given, the background-flow CMD term is renormalized to
    that selection (see selected_flow_log_probs), as the stream IsochroneCMD
    is. None keeps the full-depth flow density (the old behaviour)."""
    from stream_models import bkg_cmd_log_probs

    order = list(stream_model.coord_distributions)
    windows = contamination_windows(data, err, coord_bounds, use_rv)
    cmd_lp = None
    if CMD_COORD in order:
        if cmd_flow is None:
            msg = "the stream model has a CMD term, so the contamination needs the background CMD flow"
            raise ValueError(msg)
        if selection_function is None:
            cmd_lp = bkg_cmd_log_probs(data, cmd_flow, cmd_norm_stats)
        else:
            cmd_lp, _ = selected_flow_log_probs(data, cmd_flow, cmd_norm_stats, selection_function)
    m = contam.make_contamination_component(
        data, windows, coord_bounds, order, phi1_knot_spacing=cfg.BKG_KNOT_SPACINGS[0],
        cmd_coord=CMD_COORD, cmd_log_probs=cmd_lp,
    )
    cd, cp = dict(m.coord_distributions), {k: dict(v) for k, v in m.coord_parameters.items()}
    for k in ("pm1", "pm2"):
        if k in cd:
            cd[k] = ErrorWindowUniform
            cp[k]["star_lo"] = jnp.asarray(windows[k]["star_lo"])
            cp[k]["star_hi"] = jnp.asarray(windows[k]["star_hi"])
    return ModelComponent(name=m.name, coord_distributions=cd, coord_parameters=cp,
                          conditional_data=dict(m.conditional_data or {}))


def contamination_init_params(contam_model, bkg_model=None, bkg_params=None):
    return contam.contamination_init_params(contam_model, bkg_model=bkg_model, bkg_params=bkg_params)


def initial_contamination_fraction(estimate, lo=0.005, hi=0.5, default=0.05):
    """Starting contamination fraction: the sideband estimate, clipped to [lo, hi]."""
    est = None if estimate is None else estimate.get("fraction")
    f = default if est is None or not np.isfinite(est) else float(np.clip(est, lo, hi))
    return jnp.asarray(f)


# -----------------------------------------------------------------------------
# Selection function (dataset 2)
# -----------------------------------------------------------------------------

class FittedMagLimSelectionFunction:
    """Logistic completeness with m_lim AND width tabulated on a (phi1, phi2) grid
    (bilinear), times the sample's hard limits hard_min < mag < hard_max:

        S = sigmoid((m_lim(phi1, phi2) - mag) / w(phi1, phi2)) * 1[hard_min < mag < hard_max]

    Same interface as thalweg's MagLimSelectionFunction (phi1_nodes, phi2_nodes,
    log_S, mlim, log_Z, mag_min/mag_max, width); IsochroneCMD._log_Z sees hard_min /
    hard_max and integrates the step exactly (log_S_smooth inside the limits)."""

    def __init__(self, phi1_nodes, phi2_nodes, mlim_grid, width_grid, hard_min=None, hard_max=None,
                 mag_min=10.0, mag_max=30.0, info=None):
        from thalweg.distributions.selection_function import _bilinear_interp
        self._interp = _bilinear_interp
        self.phi1_nodes = jnp.asarray(phi1_nodes, dtype=float)
        self.phi2_nodes = jnp.asarray(phi2_nodes, dtype=float)
        self.mlim_grid = jnp.asarray(mlim_grid, dtype=float)
        self.width_grid = jnp.asarray(width_grid, dtype=float)
        self.width = float(np.median(np.asarray(width_grid)))  # scalar summary (plots / printouts)
        self.hard_min = None if hard_min is None else float(hard_min)
        self.hard_max = None if hard_max is None else float(hard_max)
        self.mag_min = jnp.asarray(mag_min if hard_min is None else hard_min, dtype=float)
        self.mag_max = jnp.asarray(mag_max if hard_max is None else hard_max, dtype=float)
        self.info = {} if info is None else info

    def mlim(self, phi1, phi2):
        return self._interp(self.phi1_nodes, self.phi2_nodes, self.mlim_grid, phi1, phi2)

    def width_at(self, phi1, phi2):
        return self._interp(self.phi1_nodes, self.phi2_nodes, self.width_grid, phi1, phi2)

    def log_S_smooth(self, mag, phi1, phi2):
        return jax.nn.log_sigmoid((self.mlim(phi1, phi2) - jnp.asarray(mag)) / self.width_at(phi1, phi2))

    def log_S(self, mag, phi1, phi2):
        mag = jnp.asarray(mag)
        inside = jnp.ones(jnp.shape(mag), dtype=bool)
        if self.hard_min is not None:
            inside = inside & (mag > self.hard_min)
        if self.hard_max is not None:
            inside = inside & (mag < self.hard_max)
        return jnp.where(inside, self.log_S_smooth(mag, phi1, phi2), -1e30)

    def log_Z(self, phi1, phi2, mag_min=None, mag_max=None):
        """log of int S dmag over [mag_min, mag_max] (defaults: the hard limits), closed form."""
        lo = self.mag_min if mag_min is None else jnp.asarray(mag_min)
        hi = self.mag_max if mag_max is None else jnp.asarray(mag_max)
        m, w = self.mlim(phi1, phi2), self.width_at(phi1, phi2)
        return jnp.log(w) + jnp.log(jax.nn.softplus((m - lo) / w) - jax.nn.softplus((m - hi) / w))


def _fit_logistic_cut(g, lo, hi):
    """ML fit of dN/dg ∝ exp(a (g - lo)) * sigmoid((m_lim - g) / w) on lo < g < hi.
    Returns (a, m_lim, w, n)."""
    from scipy.optimize import minimize
    from scipy.special import log_expit
    g = g[(g > lo) & (g < hi)]
    grid = np.linspace(lo, hi, 2001)

    def nll(th):
        a, m, lw = th
        w = np.exp(lw)
        z = np.trapezoid(np.exp(a * (grid - lo) + log_expit((m - grid) / w)), grid)
        return -(np.sum(a * (g - lo) + log_expit((m - g) / w)) - len(g) * np.log(z))

    best = None
    for m0 in (23.3, 23.7, 24.0, 24.4):
        for w0 in (0.05, 0.15, 0.3):
            r = minimize(nll, [0.5, m0, np.log(w0)], method="Nelder-Mead",
                         options=dict(maxiter=4000, xatol=1e-4, fatol=1e-3))
            if best is None or r.fun < best.fun:
                best = r
    a, m, lw = best.x
    return float(a), float(m), float(np.exp(lw)), int(len(g))


def fit_logistic_selection_function(tbl=None, phi1_bin=None, phi2_bin=None, mag_min_fit=None,
                                    min_stars=None, hard_limits=None, cache=True, verbose=True):
    """SELFN_MODE = "fit_logistic": fit m_lim and width per (phi1, phi2) cell to the g0
    distribution of the whole downloaded DES catalog in the region (extinction-corrected,
    before the g0 < MAXMAG_FULL cut); see the config comment. Cached in DATA_DIR."""
    phi1_bin = cfg.SELFN_FIT_PHI1_BIN if phi1_bin is None else phi1_bin
    phi2_bin = cfg.SELFN_FIT_PHI2_BIN if phi2_bin is None else phi2_bin
    mag_min_fit = cfg.SELFN_FIT_MAG_MIN if mag_min_fit is None else mag_min_fit
    min_stars = cfg.SELFN_FIT_MIN_STARS if min_stars is None else min_stars
    hard_limits = cfg.SELFN_FIT_HARD_LIMITS if hard_limits is None else hard_limits
    hard = (cfg.CMD_MINMAG, cfg.MAXMAG_FULL) if hard_limits else (None, None)
    path = cfg.DATA_DIR / cfg.SELFN_FIT_FILE
    key = np.array([phi1_bin, phi2_bin, mag_min_fit, min_stars, *cfg.PHI1_LIM, *cfg.PHI2_LIM], float)
    if cache and path.exists():
        f = np.load(path)
        if f["key"].shape == key.shape and np.allclose(f["key"], key):
            sf = FittedMagLimSelectionFunction(f["phi1_nodes"], f["phi2_nodes"], f["mlim"], f["width"],
                                               hard_min=hard[0], hard_max=hard[1],
                                               info={k: f[k] for k in f.files})
            if verbose:
                _print_fitted_selfn(sf, f"read {path.name}")
            return sf
    import aau_data as _data
    import aau_select as _sel
    if tbl is None:
        tbl = _data.load_combined_table()
    reg = np.asarray(_sel.region_mask(tbl), dtype=bool)
    g = np.asarray(tbl["g_0"], dtype=float)[reg]
    p1 = np.asarray(tbl["phi1"], dtype=float)[reg]
    p2 = np.asarray(tbl["phi2"], dtype=float)[reg]
    ok = np.isfinite(g)
    g, p1, p2 = g[ok], p1[ok], p2[ok]
    hi = float(g.max()) + 0.05
    a0, m0, w0, n0 = _fit_logistic_cut(g, mag_min_fit, hi)
    e1 = np.arange(cfg.PHI1_LIM[0], cfg.PHI1_LIM[1] + 1e-6, phi1_bin)
    if e1[-1] < cfg.PHI1_LIM[1]:
        e1 = np.append(e1, cfg.PHI1_LIM[1])
    e2 = np.arange(cfg.PHI2_LIM[0], cfg.PHI2_LIM[1] + 1e-6, phi2_bin)
    if e2[-1] < cfg.PHI2_LIM[1]:
        e2 = np.append(e2, cfg.PHI2_LIM[1])
    c1, c2 = 0.5 * (e1[:-1] + e1[1:]), 0.5 * (e2[:-1] + e2[1:])
    mlim = np.full((len(c1), len(c2)), m0)
    width = np.full((len(c1), len(c2)), w0)
    nfit = np.zeros((len(c1), len(c2)), int)
    for i in range(len(c1)):
        for j in range(len(c2)):
            k = (p1 >= e1[i]) & (p1 < e1[i + 1]) & (p2 >= e2[j]) & (p2 < e2[j + 1])
            if (k & (g > mag_min_fit)).sum() >= min_stars:
                _, mlim[i, j], width[i, j], nfit[i, j] = _fit_logistic_cut(g[k], mag_min_fit, hi)
    info = dict(key=key, phi1_nodes=c1, phi2_nodes=c2, mlim=mlim, width=width, nfit=nfit,
                global_fit=np.array([a0, m0, w0, n0]), fit_range=np.array([mag_min_fit, hi]))
    np.savez(path, **info)
    sf = FittedMagLimSelectionFunction(c1, c2, mlim, width, hard_min=hard[0], hard_max=hard[1], info=info)
    if verbose:
        _print_fitted_selfn(sf, f"fitted, wrote {path.name}")
    return sf


def _print_fitted_selfn(sf, how):
    m, w = np.asarray(sf.mlim_grid), np.asarray(sf.width_grid)
    gfit = sf.info.get("global_fit", [np.nan] * 4)
    nfit = np.asarray(sf.info.get("nfit", np.zeros_like(m)))
    print(f"selection function (fit_logistic, {how}): global m_lim {gfit[1]:.3f}, width {gfit[2]:.3f} "
          f"({int(gfit[3]):,} stars); per cell ({(nfit > 0).sum()} of {m.size} fitted) m_lim "
          f"[{m.min():.2f}, {m.max():.2f}], width [{w.min():.3f}, {w.max():.3f}]; hard limits "
          f"{sf.hard_min} < g0 < {sf.hard_max}")


def make_selection_function(data, mode=None, maxmag=None,
                            phi1_bin=None, phi2_bin=None,
                            quantile=None, width=None, min_stars=200,
                            mag_key="PS_g", ds_name=None):
    """MagLimSelectionFunction for the stream IsochroneCMD term.

    mode="hard_cut": m_lim = maxmag everywhere (the sample's own g0 cut, valid
        if DES is complete to that depth across the footprint).
    mode="fit_logistic": m_lim and width fitted to the whole downloaded catalog (only for
        ds_name == "full"; see fit_logistic_selection_function).
    mode="empirical": m_lim(phi1, phi2) = `quantile` of the observed g0 in each
        (phi1, phi2) cell, capped at maxmag (cells with < min_stars use the
        global value). This follows depth variations, unlike the GD-1 helper
        (initialize_stream.make_mag_limit_selection_function) which only varies
        with phi1.
    """
    mode = cfg.SELFN_MODE if mode is None else mode  # read cfg at call time (notebook autoreload)
    if mode == "fit_logistic":
        if ds_name == "full":
            return fit_logistic_selection_function()
        print(f"selection function: fit_logistic is for the full DES data set only "
              f"(ds_name={ds_name!r}); using 'empirical'")
        mode = "empirical"
    maxmag = cfg.MAXMAG_FULL if maxmag is None else maxmag  # read cfg at call time (notebook autoreload)
    phi1_bin = cfg.SELFN_PHI1_BIN if phi1_bin is None else phi1_bin  # read cfg at call time (notebook autoreload)
    phi2_bin = cfg.SELFN_PHI2_BIN if phi2_bin is None else phi2_bin  # read cfg at call time (notebook autoreload)
    quantile = cfg.SELFN_QUANTILE if quantile is None else quantile  # read cfg at call time (notebook autoreload)
    width = cfg.SELFN_WIDTH if width is None else width  # read cfg at call time (notebook autoreload)
    phi1 = np.asarray(data["phi1"])
    phi2 = np.asarray(data["phi2"])
    mag = np.asarray(data[mag_key])
    e1 = np.arange(cfg.PHI1_LIM[0], cfg.PHI1_LIM[1] + 1e-6, phi1_bin)
    if e1[-1] < cfg.PHI1_LIM[1]:
        e1 = np.append(e1, cfg.PHI1_LIM[1])
    e2 = np.arange(cfg.PHI2_LIM[0], cfg.PHI2_LIM[1] + 1e-6, phi2_bin)
    if e2[-1] < cfg.PHI2_LIM[1]:
        e2 = np.append(e2, cfg.PHI2_LIM[1])
    c1 = 0.5 * (e1[:-1] + e1[1:])
    c2 = 0.5 * (e2[:-1] + e2[1:])
    glob = min(np.quantile(mag, quantile), maxmag) if mode == "empirical" else maxmag
    grid = np.full((len(c1), len(c2)), glob)
    if mode == "empirical":
        for i in range(len(c1)):
            for j in range(len(c2)):
                m = (phi1 >= e1[i]) & (phi1 < e1[i + 1]) & (phi2 >= e2[j]) & (phi2 < e2[j + 1])
                if m.sum() >= min_stars:
                    grid[i, j] = min(np.quantile(mag[m], quantile), maxmag)
    print(f"selection function ({mode}): m_lim in [{grid.min():.2f}, {grid.max():.2f}] "
          f"on a {grid.shape} (phi1, phi2) grid, width={width}")
    return MagLimSelectionFunction(
        phi1_nodes=c1, phi2_nodes=c2, mlim_grid=grid, width=width,
        mag_min=float(mag.min()) - 1.0, mag_max=float(mag.max()) + 1.0,
    )


def make_stream_selection_function(ds, stream_data, mode=None, tbl=None, verbose=True):
    """Selection function of stream_data (Stage 2). mode (None = cfg.SELFN_STREAM_MODE):
    "gaia_completeness": the fraction of photometric-survey stars (inside the region and
        the data set's shifted hard CMD cut, before any PM cut) with a Gaia PM, vs g0 in
        phi1 bins of cfg.SELFN_STREAM_PHI1_BIN deg: the survey is the complete reference
        sample (scripts/gaia_completeness.py). Needs the combined table (`tbl`, loaded
        if None).
    anything else: the old percentile proxy, make_selection_function(stream_data)."""
    mode = getattr(cfg, "SELFN_STREAM_MODE", "gaia_completeness") if mode is None else mode
    if mode != "gaia_completeness":
        return make_selection_function(stream_data)
    import gaia_completeness as gcomp
    import aau_data as _data
    import aau_select as _sel
    if tbl is None:
        tbl = _data.load_combined_table()
    c = ds["config"]
    shift = (float(c.get("cmd_color_shift", 0.0)), float(c.get("cmd_mag_shift", 0.0)))
    ref = (np.asarray(_sel.region_mask(tbl), dtype=bool)
           & np.asarray(_sel.cmd_mask(tbl, _sel.load_isochrone(), maxmag=c.get("maxmag"), shift=shift), dtype=bool))
    return gcomp.gaia_completeness_selection_function(
        np.asarray(tbl["g_0"], dtype=float)[ref], np.asarray(_sel.has_pm_mask(tbl), dtype=bool)[ref],
        np.asarray(tbl["phi1"], dtype=float)[ref], cfg.PHI1_LIM, cfg.PHI2_LIM,
        phi1_bin=getattr(cfg, "SELFN_STREAM_PHI1_BIN", 6.0), verbose=verbose)


def make_gaia_selection_function(tbl, iso_meta=None, cmd_shift=None, maxmag=None, **kwargs):
    """Backward-compatible name (2026-12-06 test): the gaia_completeness stream selection
    function for the current full data set. Use make_stream_selection_function."""
    import aau_select as _sel
    return make_stream_selection_function(_sel.load_dataset("full"), None, mode="gaia_completeness", tbl=tbl)


# -----------------------------------------------------------------------------
# Initial values
# -----------------------------------------------------------------------------
def bkg_init_params(bkg_model, bkg_data, n_mixture=None, min_n=100, verbose=True):
    """Starting values for the background (nested dict), from simple data summaries; no fitting.
    (Until 2026-12-06 this ran optimizer fits, fit_phi1_scales_weights and fit_truncated_mixture with
    restarts at every knot; SVI does not need them, and they took most of Stage 1's time.)

    phi1: each knot's weight = fraction of stars nearest to it, scale = half the knot spacing.
    phi2: tilt a = 0.
    pm1/pm2/rv, at each knot, from the stars within half a knot spacing (window widened until it
    holds min_n stars): the same component is the narrow one at every knot, so the splines
    start without label swaps along phi1. Component 0 = core (median, robust std 1.4826 MAD),
    component k > 0 = broader (median, std x 2^k), weights 0.7 / 0.3 shared among the rest."""
    n_mixture = cfg.N_MIXTURE if n_mixture is None else n_mixture  # read cfg at call time (notebook autoreload)
    init = {}
    p1 = bkg_model.coord_parameters["phi1"]
    knots = np.asarray(p1["locs"]).ravel()
    x1 = np.asarray(bkg_data["phi1"])
    counts = np.bincount(np.argmin(np.abs(x1[:, None] - knots[None, :]), axis=1), minlength=len(knots))
    w = np.clip(counts / counts.sum(), 1e-3, None)
    init["phi1"] = {"mixing_distribution": jnp.asarray(w / w.sum()),
                    "scales": jnp.full(len(knots), 0.5 * float(np.diff(knots).mean()))}
    n2 = bkg_model.coord_parameters["phi2"]["knots"].shape[-1]
    init["phi2"] = {"a_vals": jnp.zeros(n2)}

    logw = np.log(np.r_[0.7, np.full(n_mixture - 1, 0.3 / max(n_mixture - 1, 1))][:n_mixture])
    for coord in ("pm1", "pm2", "radial_velocity"):
        if coord not in bkg_model.coord_distributions:
            continue
        cp = bkg_model.coord_parameters[coord]
        kn = np.asarray(cp["knots"]).ravel()
        spacing = float(np.diff(kn).mean())
        x = np.asarray(init_stream._coord_x(bkg_data, coord))
        y = np.asarray(bkg_data[coord])
        L = np.zeros((n_mixture, len(kn)))
        S = np.zeros_like(L)
        for j, k in enumerate(kn):
            hw = spacing / 2
            m = np.abs(x - k) < hw
            while m.sum() < min_n and hw < (kn[-1] - kn[0]):
                hw *= 1.5
                m = np.abs(x - k) < hw
            yy = y[m]
            med = np.median(yy)
            L[:, j] = med
            S[0, j] = 1.4826 * np.median(np.abs(yy - med))
            S[1:, j] = np.std(yy) * 2.0 ** np.arange(1, n_mixture)
        loc_lo, loc_hi = (-499.0, 499.0) if coord == "radial_velocity" else (-9.9, 9.9)
        s_min = 0.11 if coord == "radial_velocity" else 3e-3
        init[coord] = {
            "loc_vals": jnp.asarray(np.clip(L, loc_lo, loc_hi)),
            "scale_vals": jnp.asarray(np.maximum(S, s_min)),
            "mixing_vals": jnp.asarray(np.repeat(logw[:, None], len(kn), axis=1)),
        }
        if verbose:
            print(f"bkg {coord}: init locs {np.round(L.mean(axis=1), 2)}, scales {np.round(S.mean(axis=1), 2)}")
    return init


def stream_init_params(stream_model, stream_data, coord_bounds, cmd_shift=(0.0, 0.0)):
    """Starting values for the stream model. cmd_shift = (dcolor, dmag) from the
    data set config (cmd_color_shift, cmd_mag_shift): the isochrone shift used by
    the hard CMD cut, used as the starting IsochroneCMD color_offset / dm_offset."""
    init = {}
    p1 = stream_model.coord_parameters["phi1"]
    knots = jnp.asarray(p1["locs"]).ravel()
    K = len(knots)
    spacing = float(np.diff(np.asarray(knots)).mean())
    init["phi1"] = {"mixing_distribution": jnp.ones(K) / K, "scales": jnp.full(K, spacing)}
    tracks = robust_interpolate_stream_tracks(stream_data, coord_bounds["phi1"])
    start_scale = {"phi2": 0.3, "pm1": 0.15, "pm2": 0.15, "radial_velocity": 5.0}
    for coord in ("phi2", "pm1", "pm2", "radial_velocity"):
        if coord not in stream_model.coord_distributions:
            continue
        kn = np.asarray(stream_model.coord_parameters[coord]["knots"])
        lo, hi = coord_bounds[coord]
        loc = np.clip(tracks[coord](kn), lo + 1e-3, hi - 1e-3)
        init[coord] = {"loc_vals": jnp.asarray(loc), "scale_vals": jnp.full(len(kn), start_scale[coord])}
    if CMD_COORD in stream_model.coord_distributions:
        init[CMD_COORD] = {"dm_offset": float(cmd_shift[1]), "color_offset": float(cmd_shift[0]),
                           "color_scale": 0.05}
    return init


def cmd_shift_from_dataset(ds):
    """(cmd_color_shift, cmd_mag_shift) recorded by build_dataset (0, 0 for data
    sets built before the shift step)."""
    c = ds.get("config", {})
    return (float(c.get("cmd_color_shift", 0.0)), float(c.get("cmd_mag_shift", 0.0)))
