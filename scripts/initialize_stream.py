"""Builders for the background, stream and off-track model components.

These functions turn data, coordinate bounds and knot spacings into
``thalweg.ModelComponent`` objects with the distributions and priors used by
every stream pipeline:

* `make_bkg_model_component`: phi1 ``IndependentGMM``; phi2 linear (or
  quadratic) gradient with a gap over the stream corridor; per-knot
  truncated-normal mixtures in pm1, pm2 and rv; optionally the frozen
  background CMD flow.
* `make_stream_model_component`: phi1 ``IndependentGMM``; truncated-normal
  splines for the track and width in phi2, pm1, pm2 and rv; optionally an
  ``IsochroneCMD`` term with a selection function.
* `make_offtrack_model_component`: a lattice of (phi1, phi2) nodes with
  per-node kinematics tied to the fitted stream track, with Dirichlet,
  softmax or GP priors on the node weights.

Data use the ragged format of ``thalweg``: a coordinate that not every star
has (pm1, pm2, rv, photometry) carries its own ``<coord>_phi1``,
``<coord>_phi2`` and ``<coord>_valid`` arrays (see `_phi1_key`).
"""
import functools
import json
import warnings
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
from thalweg import ComponentMixtureModel, ModelComponent
from thalweg.model import FromDist
from thalweg.distributions import (
    IndependentGMM,
    IsochroneCMD,
    KROUPA_SLOPES,
    KROUPA_BREAKS,
    SALPETER_SLOPES,
    SALPETER_BREAKS,
    TruncatedNormalSpline,
    TruncatedNormalGMMConditional,
    PrecomputedAnchors,
    DirichletSpline,
    TruncatedNormal1DSplineMixture,
    LinearGradientSplineWithGap,
    QuadraticGradientSplineWithGap,
)
from scipy.stats import binned_statistic
from scipy.interpolate import InterpolatedUnivariateSpline as IUS

from cmd_flow_density import CalibratedFlowDensity, FrozenLogProb

# Default half width (deg) of the on-sky stream gap in the background phi2 model: half the
# GD-1 width in cats.inputs.stream_inputs["GD-1"] (2.0 deg), hard-coded so this module does
# not depend on cats. Stream pipelines set their own value after building the component
# (AAU: aau_models sets gap_half_width = aau_config.ON_SKY_HALF_WIDTH).
DEFAULT_GAP_HALF_WIDTH = 1.0


def edge_knots(lo, hi, spacing):
    """Knot (or node) grid whose first point is at ``lo`` and last at ``hi``.

    ``n = max(2, ceil((hi - lo) / spacing - 1e-6) + 1)`` points, evenly spaced by
    ``(hi - lo) / (n - 1)``, which is at most ``spacing``. When ``hi - lo`` is a
    multiple of ``spacing`` this is the old ``jnp.arange(lo, hi + 1e-3, spacing)``
    grid. Used for every phi1 knot grid (background, stream, contamination,
    off-track phi1 nodes).

    Parameters
    ----------
    lo, hi : float
        First and last knot.
    spacing : float
        Largest allowed spacing.

    Returns
    -------
    jax.Array
        The knots; the last one is exactly ``hi``.
    """
    import math

    lo, hi, spacing = float(lo), float(hi), float(spacing)
    n = max(2, int(math.ceil((hi - lo) / spacing - 1e-6)) + 1)
    step = (hi - lo) / (n - 1)
    return (lo + step * jnp.arange(n)).at[-1].set(hi)

# Coordinate key used for the (color, magnitude) CMD term. A tuple key is
# used because this is a joint 2D distribution over (mag1, mag2),
# following the same convention as e.g. IndependentGMM's ("phi1", "phi2") joint
# coordinate in make_offtrack_model_component.
CMD_COORD = ("PS_g", "PS_r")


def _phi1_key(coord_name):
    """Return the data key of a coordinate's own phi1 array, e.g. ``"pm1"`` -> ``"pm1_phi1"``.

    Joint (tuple) coordinates are joined with ``-``:
    ``("PS_g", "PS_r")`` -> ``"PS_g-PS_r_phi1"``. Not every star has proper
    motions, radial velocities or photometry, so each coordinate's terms are
    conditioned on its own valid stars' phi1; otherwise the conditioning array
    and the observed values would have different lengths.
    """
    name = coord_name if isinstance(coord_name, str) else "-".join(coord_name)
    return f"{name}_phi1"


def _coord_x(data, coord_name):
    """phi1 array to condition ``coord_name``'s distribution on.

    Uses the coordinate's own ``<coord>_phi1`` array if ``data`` has one (see
    `_phi1_key`), otherwise the full ``data["phi1"]``, which keeps the old
    single-length behaviour for callers that do not pass ragged data.
    """
    return data.get(_phi1_key(coord_name), data["phi1"])


def _phi2_key(coord_name):
    """Return the data key of a coordinate's own phi2 array, e.g. ``"pm1"`` -> ``"pm1_phi2"``.

    Needed when a coordinate is conditioned on (phi1, phi2), as the off-track
    ``TruncatedNormalGMMConditional`` terms are; see `_coord_x2`.
    """
    name = coord_name if isinstance(coord_name, str) else "-".join(coord_name)
    return f"{name}_phi2"


def _coord_x2(data, coord_name):
    """phi2 array to condition ``coord_name``'s distribution on.

    Mirror of `_coord_x`: the coordinate's own ``<coord>_phi2`` array if present,
    otherwise ``data["phi2"]``.
    """
    return data.get(_phi2_key(coord_name), data["phi2"])


def _valid_mask_key(coord_name):
    """Return the data key of a coordinate's valid-star mask, e.g. ``"pm1_valid"``.

    Used to scatter a ragged coordinate's per-star values back to the full sample
    (see `_scatter_ragged_lp`), e.g. when summing per-component log-posteriors
    for membership probabilities.
    """
    name = coord_name if isinstance(coord_name, str) else "-".join(coord_name)
    return f"{name}_valid"


def _scatter_ragged_lp(full_len, mask, ragged_values, fill_value=0.0):
    """Scatter a ragged coordinate's per-star values back to the full sample.

    Parameters
    ----------
    full_len : int
        Length of the full sample, e.g. ``len(data["phi1"])``.
    mask : array_like of bool, shape (full_len,)
        The coordinate's valid-star mask (see `_valid_mask_key`).
    ragged_values : jax.Array, shape (mask.sum(),)
        Per-star values (e.g. log-probabilities) in the order of the True
        entries of ``mask``.
    fill_value : float, optional
        Value for stars without this coordinate. Default 0, so a missing
        coordinate adds nothing to a summed log-posterior.

    Returns
    -------
    jax.Array, shape (full_len,)
        The values at their positions in the full sample.
    """
    full = jnp.full(full_len, fill_value, dtype=ragged_values.dtype)
    valid_idx = jnp.flatnonzero(mask, size=ragged_values.shape[0])
    return full.at[valid_idx].set(ragged_values)


def load_stream_isochrone(json_path):
    """Load a fixed stream isochrone track for the ``IsochroneCMD`` term.

    The json is written by each pipeline's isochrone step (e.g.
    ``aau_isochrone.write_isochrone_json``) with keys ``abs_mag1``, ``abs_mag2``,
    ``distmod_coeffs`` and optionally ``initial_mass``.

    Parameters
    ----------
    json_path : str or path-like
        The isochrone json.

    Returns
    -------
    dict
        ``track_abs_mag`` (absolute mag1), ``track_color`` (mag1 - mag2),
        ``distmod_coeffs`` (distance-modulus polynomial in phi1, highest power
        first) and, if present, ``track_mass`` (initial masses, used for an
        IMF-weighted luminosity function). Bound into ``IsochroneCMD`` by
        `make_stream_model_component`.
    """
    with open(json_path) as f:
        meta = json.load(f)
    iso = {
        "track_abs_mag": jnp.array(meta["abs_mag1"]),
        "track_color": jnp.array(meta["abs_mag1"]) - jnp.array(meta["abs_mag2"]),
        "distmod_coeffs": jnp.array(meta["distmod_coeffs"]), # QUITE SPECIFIC TO GD-1
    }
    # Initial stellar masses along the track, used to build a real
    # (IMF-weighted) luminosity function in ``IsochroneCMD`` -- see
    # ``make_stream_model_component``'s ``luminosity_function`` argument.
    if "initial_mass" in meta:
        iso["track_mass"] = jnp.array(meta["initial_mass"])
    return iso


def make_mag_limit_selection_function(
    data, mag_key="PS_g", phi1_bin=10.0, quantile=0.98, width=0.15,
    min_stars=50,
):
    """Build a ``MagLimSelectionFunction`` from the sample's own magnitude distribution.

    The limiting magnitude m_lim(phi1) (50% point of a logistic completeness
    curve) is the ``quantile`` of ``data[mag_key]`` in phi1 bins, i.e. where the
    observed magnitude distribution ends. This approximates a sample with a soft
    faint edge; m_lim is independent of phi2. Check the printed values against
    the cut you expect, or pass your own selection function if you have a depth
    map.

    Parameters
    ----------
    data : dict
        Ragged data with ``mag_key`` and the CMD coordinate's phi1/phi2 arrays.
    mag_key : str, optional
        Magnitude column. Default ``"PS_g"``.
    phi1_bin : float, optional
        Width of the phi1 bins, deg. Default 10.
    quantile : float, optional
        Quantile that sets m_lim. Default 0.98.
    width : float, optional
        Logistic width (softness of the edge), mag. Default 0.15.
    min_stars : int, optional
        Bins with fewer stars use the global quantile. Default 50.

    Returns
    -------
    thalweg.distributions.MagLimSelectionFunction
    """
    import numpy as np
    from thalweg.distributions import MagLimSelectionFunction

    phi1 = np.asarray(_coord_x(data, CMD_COORD))
    phi2 = np.asarray(_coord_x2(data, CMD_COORD))
    mag = np.asarray(data[mag_key])
    edges = np.arange(phi1.min(), phi1.max() + phi1_bin, phi1_bin)
    centers = 0.5 * (edges[:-1] + edges[1:])
    glob = np.quantile(mag, quantile)
    mlim = np.array([
        np.quantile(mag[(phi1 >= lo) & (phi1 < hi)], quantile)
        if ((phi1 >= lo) & (phi1 < hi)).sum() >= min_stars else glob
        for lo, hi in zip(edges[:-1], edges[1:])
    ])
    print(f"make_mag_limit_selection_function: m_lim(phi1) in "
          f"[{mlim.min():.2f}, {mlim.max():.2f}] over {len(centers)} phi1 bins "
          f"(global {glob:.2f}), width={width}")
    if len(centers) < 2:  # need >= 2 nodes for the bilinear grid
        centers = np.array([phi1.min(), phi1.max() + 1e-3]); mlim = np.repeat(mlim[:1], 2)
    phi2_nodes = np.array([phi2.min(), phi2.max() + 1e-3])
    return MagLimSelectionFunction(
        phi1_nodes=centers, phi2_nodes=phi2_nodes,
        mlim_grid=np.repeat(mlim[:, None], 2, axis=1), width=width,
        mag_min=float(mag.min()) - 1.0, mag_max=float(mag.max()) + 1.0,
    )

def get_bounds_and_grids(data, pawprint):
    """Coordinate bounds and plot grids from the data and a CATS pawprint.

    The pm1/pm2 bounds are the union of the pawprint's proper-motion polygon and
    the data range, so no background star is outside the truncation window of
    the background pm mixtures.

    Parameters
    ----------
    data : dict or astropy.table.Table
        Run data with ``phi1``, ``phi2``, ``pm1``, ``pm2``,
        ``radial_velocity``.
    pawprint : object
        A CATS pawprint with ``pmprint.vertices``.

    Returns
    -------
    coord_bounds : dict
        ``{coord: (lo, hi)}`` for phi1, phi2, pm1, pm2 and radial_velocity.
    plot_grids : dict
        ``{coord: linspace}`` (512 points in phi1, 128 otherwise).
    """
    phi1_lim = (jnp.min(data['phi1']), jnp.max(data['phi1']))
    phi2_lim = (jnp.min(data['phi2']), jnp.max(data['phi2']))

    # NOTE: pm1_lim/pm2_lim used to be set from the (rough, coarse) proper
    # motion polygon vertices alone. That polygon is only meant for an early
    # rough on-track/off-track cut, so it can be narrower than the actual
    # pm1/pm2 range spanned by `data` (which includes off-track background
    # stars, by construction more scattered in proper motion than on-track
    # stream stars). These pm1_lim/pm2_lim bounds are used downstream as the
    # *truncation* bounds (`low`/`high`) for the background model's
    # TruncatedNormal1DSplineMixture over pm1/pm2.
    #
    # This matters for the "FloatingPointError: invalid value (nan)
    # encountered in mul" SVI crash: the real root cause (fixed at its
    # source in thalweg/distributions/normal_spline.py's
    # TruncatedNormalSpline._make_helper_dist) is that the spline's
    # interpolated `loc` can drift far outside [low, high] during
    # optimization, which underflows the TruncatedNormal's normalizing
    # constant and produces a NaN gradient. Widening pm1_lim/pm2_lim here to
    # also cover the real data range (unioned with the polygon range) is a
    # complementary mitigation, not the primary fix: it narrows the gap
    # between this truncation window and the much wider `clip_locs=(-10,
    # 10)` bound on `loc` used in make_bkg_model_component() below, making
    # it less likely `loc` needs to travel far to reach the true background
    # population's pm1/pm2 range in the first place, and it also guarantees
    # no real background data point is itself outside [low, high].
    pm1_lim = (
        jnp.minimum(jnp.min(pawprint.pmprint.vertices[:, 0]), jnp.min(data['pm1'])),
        jnp.maximum(jnp.max(pawprint.pmprint.vertices[:, 0]), jnp.max(data['pm1'])),
    )
    pm2_lim = (
        jnp.minimum(jnp.min(pawprint.pmprint.vertices[:, 1]), jnp.min(data['pm2'])),
        jnp.maximum(jnp.max(pawprint.pmprint.vertices[:, 1]), jnp.max(data['pm2'])),
    )
    rv_lim = (jnp.min(data['radial_velocity']), jnp.max(data['radial_velocity']))

    coord_bounds = {"phi1": phi1_lim, "phi2": phi2_lim, "pm1": pm1_lim, "pm2": pm2_lim, "radial_velocity": rv_lim}
    
    plot_grids = {
    "phi1": jnp.linspace(*phi1_lim, 512),
    "phi2": jnp.linspace(*phi2_lim, 128),
    "pm1": jnp.linspace(*pm1_lim, 128),
    "pm2": jnp.linspace(*pm2_lim, 128),
    "radial_velocity": jnp.linspace(*rv_lim, 128)
}
    return coord_bounds, plot_grids

def interpolate_stream_tracks(stream_data, phi1_lim):
    # NOTE: each coordinate's phi1 values are looked up via `_coord_x`, so
    # this works whether `stream_data` has one shared "phi1" array (old,
    # single-N behavior) or per-coordinate "<coord>_phi1" subsamples (new
    # ragged-plate behavior, see `_phi1_key`/`_coord_x` above) -- the two
    # arrays passed into each `binned_statistic` call just need to be the
    # same length and co-indexed, which is guaranteed either way.
    """Rough stream tracks from binned means of the stream sample.

    Each coordinate is averaged in phi1 bins (20 for phi2, 31 for the
    kinematics) and interpolated with a cubic scipy spline. Used to initialize the
    stream track and to locate the background's phi2 gap. Works with shared or
    per-coordinate (ragged) phi1 arrays.

    Parameters
    ----------
    stream_data : dict
        Stream sample with ``phi2``, ``pm1``, ``pm2`` and ``radial_velocity``.
    phi1_lim : tuple of float
        phi1 range.

    Returns
    -------
    dict
        ``{"phi2", "pm1", "pm2", "radial_velocity"}`` to
        `scipy.interpolate.InterpolatedUnivariateSpline`. Empty bins give NaN
        (stream pipelines replace this function with a robust version, see
        ``stream_models.install_robust_track_interpolation``).
    """
    _phi2_stat = binned_statistic(_coord_x(stream_data, "phi2"), stream_data["phi2"], bins=jnp.linspace(phi1_lim[0], phi1_lim[1], 21))
    _phi2_interp = IUS(
        0.5 * (_phi2_stat.bin_edges[:-1] + _phi2_stat.bin_edges[1:]), _phi2_stat.statistic, ext=0, k=3
    )

    _pm1_stat = binned_statistic(_coord_x(stream_data, "pm1"), stream_data["pm1"], bins=jnp.linspace(phi1_lim[0], phi1_lim[1], 32))
    _pm1_interp = IUS(
        0.5 * (_pm1_stat.bin_edges[:-1] + _pm1_stat.bin_edges[1:]), _pm1_stat.statistic, ext=0, k=3
    )

    _pm2_stat = binned_statistic(_coord_x(stream_data, "pm2"), stream_data["pm2"], bins=jnp.linspace(phi1_lim[0], phi1_lim[1], 32))
    _pm2_interp = IUS(
        0.5 * (_pm2_stat.bin_edges[:-1] + _pm2_stat.bin_edges[1:]), _pm2_stat.statistic, ext=0, k=3
    )

    _rv_stat = binned_statistic(_coord_x(stream_data, "radial_velocity"), stream_data["radial_velocity"], bins=jnp.linspace(phi1_lim[0], phi1_lim[1], 32))
    _rv_interp = IUS(
        0.5 * (_rv_stat.bin_edges[:-1] + _rv_stat.bin_edges[1:]), _rv_stat.statistic, ext=0, k=3
    )

    interp_dict = {'phi2': _phi2_interp, 'pm1': _pm1_interp, 'pm2': _pm2_interp, 'radial_velocity': _rv_interp}

    return interp_dict

def _make_jax_gap_center_spline(x_data, y_data, phi1_lim, n_bins=21, k=3):
    """Binned-mean spline of the phi2 gap centre, as in `interpolate_stream_tracks`.

    Originally built with a JAX-native spline (``jax_cosmo``) so it could be
    traced inside the jitted SVI loop. That broke downstream code that expects a
    scipy ``InterpolatedUnivariateSpline``, so it is back to scipy. Currently
    unused (the call is commented out in `make_bkg_model_component`).
    """
    stat = binned_statistic(x_data, y_data, bins=jnp.linspace(phi1_lim[0], phi1_lim[1], n_bins))
    bin_centers = 0.5 * (stat.bin_edges[:-1] + stat.bin_edges[1:])
    return IUS(bin_centers, stat.statistic, k=k)

def make_bkg_model_component(coords, knot_spacings, n_mixture, coord_bounds, data, stream_data=None, cmd_flow=None, cmd_norm_stats=None, phi2_poly_degree=1, gap_renormalize=True):
    """Build the background ModelComponent.

    * phi1: ``IndependentGMM`` with one component per knot (fixed locations,
      fitted scales and weights).
    * phi2: ``LinearGradientSplineWithGap`` (or the quadratic version) with a gap
      over the stream corridor.
    * pm1, pm2, radial_velocity: ``TruncatedNormal1DSplineMixture`` with
      ``n_mixture`` components whose locations, scales and weights are splines
      in phi1.
    * CMD (optional): the pretrained background flow, evaluated once and frozen
      (`cmd_flow_density.FrozenLogProb`). To sample from the flow (e.g. for CMD
      plots), build a `cmd_flow_density.CalibratedFlowDensity` directly.

    Parameters
    ----------
    coords : sequence of str
        Coordinates to model besides phi1 (any of ``"phi2"``, ``"pm1"``,
        ``"pm2"``, ``"radial_velocity"``).
    knot_spacings : sequence of float
        Knot spacings in phi1 for (phi1, phi2, pm1, pm2, radial_velocity).
    n_mixture : int
        Number of mixture components for the kinematic coordinates.
    coord_bounds : dict
        ``{coord: (lo, hi)}`` truncation limits.
    data : dict
        Background data in the ragged format.
    stream_data : dict, optional
        The stream-member sample. Required if ``"phi2"`` is in ``coords``: its
        binned phi2 track locates the gap. Do not pass ``data`` here: the
        background sample has the corridor removed, so its track says nothing
        about where the corridor is. The gap half width is
        ``DEFAULT_GAP_HALF_WIDTH``; pipelines set their own after building the
        component.
    cmd_flow : flowjax distribution, optional
        Pretrained phi1-conditioned CMD flow (``pretrain_bkg_cmd_flow.load_flow``).
    cmd_norm_stats : dict, optional
        Its standardization statistics. Both are needed for a CMD term, and then
        ``data`` must have the magnitude columns.
    phi2_poly_degree : {1, 2}, optional
        Degree of the phi2 density polynomial (Legendre basis, per knot). 1
        (default) is ``LinearGradientSplineWithGap`` (tilt ``a_vals``); 2 is
        ``QuadraticGradientSplineWithGap``, which adds a curvature spline
        ``b_vals`` (initialize with zeros to start from the linear model).
    gap_renormalize : bool, optional
        Whether the phi2 term divides by ``1 - P_gap``. True (default) is right
        when fitting the gap-excised ``bkg_data``. Pass False for the background
        in the background + stream mixture evaluated on ``run_data`` (which
        contains the corridor); otherwise the background density is
        over-normalized and the stream fraction is biased low.

    Returns
    -------
    thalweg.ModelComponent
        The component, named ``"background"``.

    Raises
    ------
    ValueError
        If ``"phi2"`` is modelled without ``stream_data``, or
        ``phi2_poly_degree`` is not 1 or 2.
    """
    phi1_lim = coord_bounds['phi1']
    if 'phi2' in coords: phi2_lim = coord_bounds['phi2']
    if 'pm1' in coords: pm1_lim = coord_bounds['pm1']
    if 'pm2' in coords: pm2_lim = coord_bounds['pm2']
    if 'radial_velocity' in coords: rv_lim = coord_bounds['radial_velocity']

    phi1_knot_spacing, phi2_knot_spacing, pm1_knot_spacing, pm2_knot_spacing, rv_knot_spacing = knot_spacings

    # Knots/nodes always start and end at the phi1 limits (see edge_knots).
    bkg_phi1_knots = edge_knots(phi1_lim[0], phi1_lim[1], phi1_knot_spacing)
    bkg_phi2_knots = edge_knots(phi1_lim[0], phi1_lim[1], phi2_knot_spacing)
    bkg_pm1_knots  = edge_knots(phi1_lim[0], phi1_lim[1], pm1_knot_spacing)
    bkg_pm2_knots  = edge_knots(phi1_lim[0], phi1_lim[1], pm2_knot_spacing)
    bkg_rv_knots   = edge_knots(phi1_lim[0], phi1_lim[1], rv_knot_spacing)

    if 'phi2' in coords:
        # TODO: make this more general so it can be used for other coordinates
        if stream_data is None:
            msg = (
                "make_bkg_model_component(coords=[..., 'phi2', ...]) needs "
                "`stream_data` (the real stream-member sample) to locate the "
                "on-sky-masked corridor for the LinearGradientSplineWithGap "
                "phi2 term -- see this function's docstring."
            )
            raise ValueError(msg)
        # phi2_gap_center_spl = _make_jax_gap_center_spline(
        #     stream_data["phi1"], stream_data["phi2"], phi1_lim
        # )
        phi2_gap_center_spl = interpolate_stream_tracks(stream_data, phi1_lim)['phi2']

    coord_distributions = {
        "phi1": IndependentGMM,
    }
    if 'phi2' in coords:
        if phi2_poly_degree not in (1, 2):
            raise ValueError(f"phi2_poly_degree must be 1 or 2, got {phi2_poly_degree!r}")
        coord_distributions["phi2"] = (
            LinearGradientSplineWithGap if phi2_poly_degree == 1 else QuadraticGradientSplineWithGap
        )
    if 'pm1' in coords: coord_distributions["pm1"] = TruncatedNormal1DSplineMixture
    if 'pm2' in coords: coord_distributions["pm2"] = TruncatedNormal1DSplineMixture
    if 'radial_velocity' in coords: coord_distributions["radial_velocity"] = TruncatedNormal1DSplineMixture

    conditional_data = {}
    if 'phi2' in coords: conditional_data["phi2"] = {"x": "phi1"}
    if 'pm1' in coords: conditional_data["pm1"] = {"x": "phi1"}
    if 'pm2' in coords: conditional_data["pm2"] = {"x": "phi1"}
    if 'radial_velocity' in coords: conditional_data["radial_velocity"] = {"x": "phi1"}


    coord_parameters = {
            "phi1": {
                "mixing_distribution": (
                    dist.Categorical,
                    dist.Dirichlet(jnp.ones(len(bkg_phi1_knots))),
                ),
                "locs": bkg_phi1_knots.reshape(1, -1),
                "scales": dist.TruncatedNormal(loc=0.5*phi1_knot_spacing, scale=0.5*phi1_knot_spacing,
                                               low=0.1*phi1_knot_spacing).expand([bkg_phi1_knots.shape[0]]),
                "low":  jnp.array([phi1_lim[0]])[:, None],
                "high": jnp.array([phi1_lim[1]])[:, None],                  
            }
    }
    if 'phi2' in coords:
        coord_parameters["phi2"] = {
                "a_vals": dist.TruncatedNormal(loc=0, scale=0.1,
                                               low=-0.2, high=0.2).expand([bkg_phi2_knots.shape[0]]),
                "knots": bkg_phi2_knots,
                "x": _coord_x(data, "phi2"),
                "low": phi2_lim[0],
                "high": phi2_lim[1],
                "gap_center_spl": phi2_gap_center_spl,
                "gap_half_width": DEFAULT_GAP_HALF_WIDTH,
                "spline_k": 3,
                "clip_a": (-1+1e-3,1-1e-3),
                "gap_renormalize": gap_renormalize,
            }
        if phi2_poly_degree == 2:
            coord_parameters["phi2"]["b_vals"] = dist.TruncatedNormal(
                loc=0, scale=0.1, low=-0.2, high=0.2,
            ).expand([bkg_phi2_knots.shape[0]])
    if 'pm1' in coords:
        coord_parameters["pm1"] = {
                # NOTE: mixing_vals makes the mixing weights between the
                # n_mixture background components a smooth spline function of
                # phi1 (evaluated at the same bkg_pm1_knots used for
                # loc_vals/scale_vals below), instead of a single global
                # weight shared across all phi1. Each row is a per-component
                # sequence of knot logits; they're deterministically
                # spline-interpolated and softmaxed inside
                # TruncatedNormal1DSplineMixture (see
                # spline_mixture.py:_make_mixing_distribution). A weakly
                # informative Normal(0, 1) prior on the raw logits is used
                # here (analogous to loc_vals/scale_vals), rather than a
                # Dirichlet draw, since these are unconstrained spline control
                # points, not a probability simplex themselves.
                "mixing_vals": dist.Normal(0, 1).expand([n_mixture, bkg_pm1_knots.shape[0]]),
                "loc_vals": dist.Uniform(low=-20, high=20).expand([n_mixture, bkg_pm1_knots.shape[0]]),
                "scale_vals": dist.TruncatedNormal(loc=4,scale=3,low=2.78e-3).expand([n_mixture, bkg_pm1_knots.shape[0]]),
                "knots": bkg_pm1_knots,
                "x": _coord_x(data, "pm1"),
                "low": pm1_lim[0],
                "high": pm1_lim[1],
                "spline_k": 3,
                "clip_locs": (-20,20),
                "clip_scales": (2.78e-3, None),
                # Components are ordered/identified by loc, not a forced scale
                # ordering -- see initialization_helpers.relabel_by_loc_continuity.
                # scale_vals is already positive-constrained on its own via the
                # TruncatedNormal prior above and clip_scales, so ordered_scales
                # isn't needed for positivity, only (optionally) identifiability.
                "ordered_scales": False,
        }
    if 'pm2' in coords:
        coord_parameters["pm2"] = {
                # See the matching NOTE on "mixing_vals" in coord_parameters["pm1"]
                # above -- this makes the pm2 background mixing weights vary
                # smoothly with phi1 too.
                "mixing_vals": dist.Normal(0, 1).expand([n_mixture, bkg_pm2_knots.shape[0]]),
                "loc_vals": dist.Uniform(low=-20, high=20).expand([n_mixture, bkg_pm2_knots.shape[0]]),
                "scale_vals": dist.TruncatedNormal(loc=4,scale=3,low=2.78e-3).expand([n_mixture, bkg_pm2_knots.shape[0]]),
                "knots": bkg_pm2_knots,
                "x": _coord_x(data, "pm2"),
                "low": pm2_lim[0],
                "high": pm2_lim[1],
                "spline_k": 3,
                "clip_locs": (-10, 10),
                "clip_scales": (2.78e-3, None),
                "ordered_scales": False,
        }
    if 'radial_velocity' in coords:
        coord_parameters["radial_velocity"] = {
                # See the matching NOTE on "mixing_vals" in coord_parameters["pm1"]
                # above -- this makes the radial_velocity background mixing
                # weights vary smoothly with phi1 too.
                "mixing_vals": dist.Normal(0, 1).expand([n_mixture, bkg_rv_knots.shape[0]]),
                "loc_vals": dist.Uniform(low=-500, high=500).expand([n_mixture, bkg_rv_knots.shape[0]]),
                "scale_vals": dist.TruncatedNormal(loc=100,scale=100,low=0.1).expand([n_mixture, bkg_rv_knots.shape[0]]),
                "knots": bkg_rv_knots,
                "x": _coord_x(data, "radial_velocity"),
                "low": rv_lim[0], #-500
                "high": rv_lim[1], #500
                "spline_k": 3,
                "clip_locs": (-500, 500),
                "clip_scales": (0.1, None),
                "ordered_scales": False,
            }


    if cmd_flow is not None and cmd_norm_stats is not None:
        # SELECTION-FUNCTION NOTE: unlike the stream's IsochroneCMD term
        # (see its `selection_function` parameter), this background CMD
        # term deliberately gets no explicit selection-function correction.
        # `cmd_flow` is fit by maximum likelihood directly on real,
        # off-stream data (see pretrain_bkg_cmd_flow.py) -- i.e. on data
        # that has *already* been thinned by the survey's selection
        # function -- so a flexible density estimator trained that way
        # converges to the *observed* (selection-convolved) density
        # directly; it has no "true", pre-selection density to correct.
        # This assumes the flow is only ever evaluated on data from the
        # same field/depth it was trained on -- if it's ever reused across
        # fields with meaningfully different depths, that assumption breaks
        # and this reasoning would need revisiting.
        #
        # PERFORMANCE NOTE: unlike the stream's IsochroneCMD term, this
        # background CMD term has no learnable parameters attached at all --
        # `x` is fixed data (`data["phi1"]`), and `cmd_flow`/`cmd_norm_stats`
        # are frozen/pretrained. That means its log_prob is an exact
        # constant for the *entire* SVI run (identical every step, every
        # particle) -- but a real `CalibratedFlowDensity` still runs a full
        # forward pass through an 8-layer masked-autoregressive spline flow
        # every time `log_prob` is called, which dominates per-step cost
        # (measured 10x+ slower SVI with this term included vs. without
        # it). So we evaluate it ONCE here, up front, and swap in
        # `FrozenLogProb` -- a trivial lookup of the precomputed array --
        # for the model that SVI actually optimizes. This changes nothing
        # about the fit (the term contributes exactly zero gradient either
        # way); it just avoids recomputing it ~(num_particles * num_steps)
        # times for no benefit.
        #
        # If you need to *sample* from the background CMD flow (e.g. for
        # diagnostic CMD plots), construct a real
        # `CalibratedFlowDensity(cmd_flow, cmd_norm_stats, x=...)` directly
        # instead of pulling it out of `bkg_model` -- `FrozenLogProb`
        # doesn't implement `.sample()`.
        _cmd_value = jnp.stack([data["PS_g"], data["PS_r"]], axis=-1)
        _cmd_log_probs = CalibratedFlowDensity(
            flow=cmd_flow, norm_stats=cmd_norm_stats, x=_coord_x(data, CMD_COORD)
        ).log_prob(_cmd_value)

        coord_distributions[CMD_COORD] = functools.partial(
            FrozenLogProb, log_probs=_cmd_log_probs
        )
        coord_parameters[CMD_COORD] = {}
        conditional_data[CMD_COORD] = {}

    bkg_model = ModelComponent(
        name="background",
        coord_distributions=coord_distributions,
        coord_parameters=coord_parameters,
        conditional_data=conditional_data,
    )

    return bkg_model

def _expand_prior(d, n):
    """``d`` for a scalar parameter (``n`` None), or ``n`` independent copies."""
    return d if n is None else d.expand([int(n)])


def make_stream_model_component(
    knot_spacings, coord_bounds, data, rv_min, rv_max, stream_isochrone=None,
    selection_function=None, luminosity_function="kroupa",
    off_track_scale=0.3, dm_offset_bound=1.0, color_offset_bound=0.2,
    color_scale_max=0.2, dm_offset_knots=None, dm_offset_scale=0.3,
):
    """Build the stream ModelComponent.

    * phi1: ``IndependentGMM`` with one component per knot.
    * phi2, pm1, pm2, radial_velocity: ``TruncatedNormalSpline`` (track and
      width as splines in phi1), started from `interpolate_stream_tracks`.
    * CMD (optional): ``IsochroneCMD``, a fixed single-population isochrone
      shifted along phi1 by the distance-modulus track, with fitted colour
      scatter and offsets (the stream CMD approach of Starkman et al. 2025),
      optionally corrected by a selection function.

    Parameters
    ----------
    knot_spacings : sequence of float
        Knot spacings in phi1 for (phi1, phi2, pm1, pm2, radial_velocity).
    coord_bounds : dict
        ``{coord: (lo, hi)}`` truncation limits.
    data : dict
        Stream sample in the ragged format (with magnitude columns if
        ``stream_isochrone`` is given).
    rv_min, rv_max : float
        Unused; kept for the call signature (the RV knots used to be a grid in
        km/s and are now on the phi1 grid like the others).
    stream_isochrone : dict, optional
        Output of `load_stream_isochrone`. If None (default), no CMD term.
    selection_function : object, optional
        A fixed selection function with ``log_S(mag, phi1, phi2)``, e.g.
        ``thalweg.distributions.MagLimSelectionFunction`` or
        ``gaia_completeness.TabulatedSelectionFunction``, that corrects the CMD
        term for incompleteness at faint magnitudes. Only used with
        ``stream_isochrone``; adds the phi2 conditioning array.
    luminosity_function : {"kroupa", "salpeter", None} or dict, optional
        Density of the CMD term along the track. ``"kroupa"`` (default; slopes
        0.3, 1.3, 2.3 with breaks 0.08, 0.5 Msun), ``"salpeter"`` (slope 2.35) or
        ``dict(slopes=..., breaks=...)`` weight the track by an IMF; this needs
        ``stream_isochrone["track_mass"]`` and falls back to flat (with a
        warning) without it. ``None`` is flat in absolute magnitude, which puts
        most of the mass at sparse bright magnitudes and pushes the stream
        fraction towards zero.
    off_track_scale : float or None, optional
        ``IsochroneCMD``'s ``off_track_scale`` (mag): a smooth, steep penalty for
        stars whose implied absolute magnitude is beyond the ends of the track.
        Default 0.3; None keeps the old constant density.
    dm_offset_bound, color_offset_bound, color_scale_max : float or None, optional
        Hard bounds (mag) on the CMD nuisance parameters: ``dm_offset`` within
        +/- ``dm_offset_bound`` (default 1), ``color_offset`` within
        +/- ``color_offset_bound`` (default 0.2), ``color_scale`` in
        (5e-3, ``color_scale_max``) (default 0.2). Without bounds, a stream-only
        fit on a contaminated sample can slide ``dm_offset`` by many magnitudes.
        None means unbounded.
    dm_offset_knots : array_like, optional
        phi1 knots of a phi1-dependent distance-modulus offset (one
        ``dm_offset`` per knot, see ``IsochroneCMD``'s ``dm_knots``). None
        (default) is one constant offset.
    dm_offset_scale : float, optional
        Width (mag) of the Normal(0, scale) prior on each ``dm_offset``,
        truncated at +/- ``dm_offset_bound``. Default 0.3.

    Returns
    -------
    thalweg.ModelComponent
        The component, named ``"stream"``.
    """
    phi1_lim = coord_bounds['phi1']
    phi2_lim = coord_bounds['phi2']
    pm1_lim  = coord_bounds['pm1']
    pm2_lim  = coord_bounds['pm2']
    rv_lim   = coord_bounds['radial_velocity']

    phi1_knot_spacing, phi2_knot_spacing, pm1_knot_spacing, pm2_knot_spacing, rv_knot_spacing = knot_spacings

    # Knots always start and end at the phi1 limits (see edge_knots). The RV
    # knots used to be jnp.arange(rv_min, rv_max, rv_knot_spacing), i.e. in
    # km/s rather than phi1 (callers rebuilt them on the phi1 grid);
    # rv_min/rv_max are now unused and kept only for the call signature.
    stream_phi1_knots = edge_knots(phi1_lim[0], phi1_lim[1], phi1_knot_spacing)
    stream_phi2_knots = edge_knots(phi1_lim[0], phi1_lim[1], phi2_knot_spacing)
    stream_pm1_knots  = edge_knots(phi1_lim[0], phi1_lim[1], pm1_knot_spacing)
    stream_pm2_knots  = edge_knots(phi1_lim[0], phi1_lim[1], pm2_knot_spacing)
    stream_rv_knots   = edge_knots(phi1_lim[0], phi1_lim[1], rv_knot_spacing)

    _interp_dict = interpolate_stream_tracks(data, phi1_lim)
    eval_interp_phi2 = jnp.array(_interp_dict['phi2'](stream_phi2_knots))
    eval_interp_pm1 = jnp.array(_interp_dict['pm1'](stream_pm1_knots))
    eval_interp_pm2 = jnp.array(_interp_dict['pm2'](stream_pm2_knots))
    eval_interp_rv = jnp.array(_interp_dict['radial_velocity'](stream_rv_knots))
    
    coord_distributions = {
        "phi1": IndependentGMM,
        "phi2": TruncatedNormalSpline,
        "pm1": TruncatedNormalSpline,
        "pm2": TruncatedNormalSpline,
        "radial_velocity": TruncatedNormalSpline,
    }
    coord_parameters = {
            "phi1": {
                "mixing_distribution": (
                    dist.Categorical,
                    dist.Dirichlet(jnp.ones(len(stream_phi1_knots))),
                ),
                "locs": stream_phi1_knots.reshape(1, -1),
                "scales": dist.TruncatedNormal(loc=0.5*phi1_knot_spacing, scale=0.5*phi1_knot_spacing,
                                               low=0.1*phi1_knot_spacing).expand([stream_phi1_knots.shape[0]]),
                "low": jnp.array([phi1_lim[0]])[:, None],
                "high": jnp.array([phi1_lim[1]])[:, None],
            },
            "phi2": {
                # "loc_vals": dist.Uniform(*phi2_lim).expand([stream_phi2_knots.shape[0]]),
                "loc_vals": dist.TruncatedNormal(loc=eval_interp_phi2, scale=1,low=phi2_lim[0],high=phi2_lim[1]).expand([stream_phi2_knots.shape[0]]),
                "scale_vals": dist.TruncatedNormal(loc=0.5,scale=0.5,low=0.05).expand([stream_phi2_knots.shape[0]]),
                "knots": stream_phi2_knots,
                "x": _coord_x(data, "phi2"),
                "low": phi2_lim[0],
                "high": phi2_lim[1],
                "spline_k": 3,
                "clip_scales": (0.05, None),
            },
            "pm1": {
                # "loc_vals": dist.Uniform(*pm1_lim).expand([stream_pm1_knots.shape[0]]),
                "loc_vals": dist.TruncatedNormal(loc=eval_interp_pm1, scale=2, low=pm1_lim[0],high=pm1_lim[1]).expand([stream_pm1_knots.shape[0]]),
                "scale_vals": dist.TruncatedNormal(loc=0.1,scale=0.5,low=2.78e-3, high=2).expand([stream_pm1_knots.shape[0]]),
                "knots": stream_pm1_knots,
                "x": _coord_x(data, "pm1"),
                "low": pm1_lim[0],
                "high": pm1_lim[1],
                "spline_k": 3,
                "clip_locs": pm1_lim,
                "clip_scales": (2.78e-3, 2),
            },
            "pm2": {
                # "loc_vals": dist.Uniform(*pm2_lim).expand([stream_pm2_knots.shape[0]]),
                "loc_vals": dist.TruncatedNormal(loc=eval_interp_pm2, scale=2, low=pm2_lim[0],high=pm2_lim[1]).expand([stream_pm2_knots.shape[0]]),
                "scale_vals": dist.TruncatedNormal(loc=0.1,scale=0.5,low=2.78e-3, high=2).expand([stream_pm2_knots.shape[0]]),
                "knots": stream_pm2_knots,
                "x": _coord_x(data, "pm2"),
                "low": pm2_lim[0],
                "high": pm2_lim[1],
                "spline_k": 3,
                "clip_locs": pm2_lim,
                "clip_scales": (2.78e-3, 2),
            },
            "radial_velocity": {
                "loc_vals": dist.Uniform(*rv_lim).expand([stream_rv_knots.shape[0]]),
                # "loc_vals": dist.TruncatedNormal(loc=eval_interp_rv, scale=200, low=-500,high=500).expand([stream_rv_knots.shape[0]]),
                "scale_vals": dist.TruncatedNormal(loc=1,scale=5,low=0.1, high=100).expand([stream_rv_knots.shape[0]]),
                "knots": stream_rv_knots,
                "x": _coord_x(data, "radial_velocity"),
                "low": -500, #rv_lim[0],
                "high": 500, #rv_lim[1],
                "spline_k": 1,
                "clip_locs": (-500,500), #rv_lim,
                "clip_scales": (0.1, 100),
            },
    }
    conditional_data = {"phi2": {"x": "phi1"},
                          "pm1": {"x": "phi1"},
                          "pm2": {"x": "phi1"},
                          "radial_velocity": {"x": "phi1"}}

    if stream_isochrone is not None:
        # NOTE: see the matching NOTE in make_bkg_model_component -- fixed
        # (non-numpyro) track/distmod arrays must be bound via
        # functools.partial rather than placed directly in
        # coord_parameters[CMD_COORD], since ModelComponent.make_dists
        # interprets any *dict-valued* entry as kwargs for a nested
        # numpyro.sample() call. Only "x" (a plain array) and the fit
        # nuisance priors (dm_offset, color_offset, color_scale) go in
        # coord_parameters[CMD_COORD].
        lf_kwargs = {}
        if luminosity_function is not None and selection_function is None:
            warnings.warn(
                "A real luminosity function puts most of the stream CMD model's mass at "
                "faint, unobservable magnitudes (only ~6% of it is brighter than g=20.5 "
                "for Kroupa, vs ~53% for the flat default). Without a selection_function "
                "(see make_mag_limit_selection_function) the CMD term is then under-"
                "normalized over the observed range, which drives the fitted stream "
                "fraction toward zero. Pass selection_function=..., or "
                "luminosity_function=None for the old flat behavior.",
                stacklevel=2,
            )
        if luminosity_function is not None:
            if "track_mass" not in stream_isochrone:
                warnings.warn(
                    "luminosity_function was requested but stream_isochrone has "
                    "no 'track_mass' (older isochrone dict) -- falling back to a "
                    "flat luminosity function. Reload it with "
                    "load_stream_isochrone from a json that has 'initial_mass'.",
                    stacklevel=2,
                )
            else:
                presets = {
                    "kroupa": (KROUPA_SLOPES, KROUPA_BREAKS),
                    "salpeter": (SALPETER_SLOPES, SALPETER_BREAKS),
                }
                if isinstance(luminosity_function, str):
                    slopes, breaks = presets[luminosity_function.lower()]
                else:
                    slopes = luminosity_function["slopes"]
                    breaks = luminosity_function.get("breaks", ())
                lf_kwargs = dict(
                    track_mass=stream_isochrone["track_mass"],
                    imf_slopes=tuple(slopes),
                    imf_breaks=tuple(breaks),
                )
        coord_distributions[CMD_COORD] = functools.partial(
            IsochroneCMD,
            off_track_scale=off_track_scale,
            track_abs_mag=stream_isochrone["track_abs_mag"],
            track_color=stream_isochrone["track_color"],
            distmod_coeffs=stream_isochrone["distmod_coeffs"],
            **lf_kwargs,
            **({} if dm_offset_knots is None else {"dm_knots": jnp.asarray(dm_offset_knots)}),
            # `selection_function=None` (the default) reproduces the exact
            # old behavior with zero extra computation -- see this
            # function's docstring and IsochroneCMD's docstring.
            selection_function=selection_function,
        )
        coord_parameters[CMD_COORD] = {
            "x": _coord_x(data, CMD_COORD),
            # Small, weakly-informative priors letting the joint fit
            # calibrate for any (phi1-independent) mismatch between the
            # fixed Valluri+24 distance track / MIST isochrone and the real
            # GD-1 data, without turning the distance track into a free
            # phi1-dependent spline (per the modeling choice to keep this
            # fixed, given the modest ~1.5k-star stream sample).
            "dm_offset": _expand_prior(
                dist.Normal(loc=0.0, scale=dm_offset_scale) if dm_offset_bound is None else
                dist.TruncatedNormal(loc=0.0, scale=dm_offset_scale, low=-dm_offset_bound, high=dm_offset_bound),
                None if dm_offset_knots is None else len(dm_offset_knots),
            ),
            "color_offset": (
                dist.Normal(loc=0.0, scale=0.05) if color_offset_bound is None else
                dist.TruncatedNormal(loc=0.0, scale=0.05, low=-color_offset_bound, high=color_offset_bound)
            ),
            "color_scale": (
                dist.TruncatedNormal(loc=0.05, scale=0.05, low=5e-3) if color_scale_max is None else
                dist.TruncatedNormal(loc=0.05, scale=0.05, low=5e-3, high=color_scale_max)
            ),
        }
        conditional_data[CMD_COORD] = {"x": "phi1"}
        if selection_function is not None:
            # Only add the phi2 conditioning array if it's actually needed
            # -- keeps the `selection_function=None` path identical to the
            # pre-existing behavior (no extra data threaded through at all).
            coord_parameters[CMD_COORD]["phi2"] = _coord_x2(data, CMD_COORD)
            conditional_data[CMD_COORD]["phi2"] = "phi2"

    stream_model = ModelComponent(
        name="stream",
        coord_distributions=coord_distributions,
        coord_parameters=coord_parameters,
        conditional_data=conditional_data,
    )

    return stream_model

def make_stream_track(stream_model, stream_params, coords=("pm1", "pm2", "radial_velocity")):
    """Fitted stream track (loc, scale) as functions of phi1, per coordinate.

    Evaluates the stream's own ``TruncatedNormalSpline`` interpolants (same
    knots, spline order, endpoint handling and clipping as the model) from the
    fitted per-knot ``loc_vals`` and ``scale_vals``. Pass the result as
    ``stream_track`` to `make_offtrack_model_component`.

    Parameters
    ----------
    stream_model : thalweg.ModelComponent
        The stream component.
    stream_params : dict
        Nested stream parameters, e.g. ``no_off_params["stream"]``.
    coords : sequence of str, optional
        Coordinates. Default ``("pm1", "pm2", "radial_velocity")``.

    Returns
    -------
    dict
        ``{coord: callable(phi1) -> (loc, scale)}``.
    """
    from jax_cosmo.scipy.interpolate import InterpolatedUnivariateSpline as JIUS

    track = {}
    for coord in coords:
        cp = stream_model.coord_parameters[coord]
        knots = jnp.asarray(cp["knots"])
        k = cp.get("spline_k", 3)
        k_loc, k_scale = (k["loc"], k["scale"]) if isinstance(k, dict) else (k, k)
        loc_vals = jnp.asarray(stream_params[coord]["loc_vals"])
        scale_vals = jnp.asarray(stream_params[coord]["scale_vals"])
        loc_spl = JIUS(knots, loc_vals, k=k_loc, endpoints="not-a-knot")
        scale_spl = JIUS(knots, scale_vals, k=k_scale)
        clip_locs = cp.get("clip_locs", (-jnp.inf, jnp.inf))
        clip_scales = cp.get("clip_scales", (0.0, jnp.inf))

        def _eval(phi1, loc_spl=loc_spl, scale_spl=scale_spl,
                  clip_locs=clip_locs, clip_scales=clip_scales):
            phi1 = jnp.asarray(phi1)
            lo = -jnp.inf if clip_locs[0] is None else clip_locs[0]
            hi = jnp.inf if clip_locs[1] is None else clip_locs[1]
            slo = 0.0 if clip_scales[0] is None else clip_scales[0]
            shi = jnp.inf if clip_scales[1] is None else clip_scales[1]
            return (jnp.clip(loc_spl(phi1), lo, hi),
                    jnp.clip(scale_spl(phi1), slo, shi))

        track[coord] = _eval
    return track


def evaluate_stream_track_at_nodes(stream_track, offtrack_phi12_locs, min_sigma=None):
    """Stream track (centre, sigma) at the phi1 of each off-track node.

    Applies the same ``min_sigma`` floor as `make_offtrack_model_component`; use
    it to build starting values for the off-track ``loc_vals`` and
    ``scale_vals`` that are inside the per-node bounds.

    Parameters
    ----------
    stream_track : dict
        Output of `make_stream_track`.
    offtrack_phi12_locs : array_like, shape (K, 2)
        Node positions returned by `make_offtrack_model_component`.
    min_sigma : dict, optional
        Per-coordinate floor on sigma.

    Returns
    -------
    dict
        ``{coord: (center (K,), sigma (K,))}``.
    """
    min_sigma = min_sigma or {}
    phi1 = jnp.asarray(offtrack_phi12_locs)[:, 0]
    out = {}
    for coord, fn in stream_track.items():
        center, sigma = fn(phi1)
        out[coord] = (center, jnp.maximum(sigma, min_sigma.get(coord, 0.0)))
    return out


def _se_kernel_cholesky(locs, length_scale, amplitude, jitter=1e-6):
    """Cholesky factor of a squared-exponential kernel over node positions.

    Parameters
    ----------
    locs : array_like, shape (K, D)
        Node positions.
    length_scale : float or array_like, shape (D,)
        Per-axis length scales, in the units of ``locs``.
    amplitude : float
        Marginal standard deviation of the GP.
    jitter : float, optional
        Diagonal jitter relative to ``amplitude**2``. Default 1e-6.

    Returns
    -------
    jax.Array, shape (K, K)
        ``L`` with ``L @ L.T = A^2 exp(-0.5 sum_d ((x_i - x_j) / l_d)^2) + jitter A^2 I``.
    """
    locs = jnp.asarray(locs, dtype=float)
    ls = jnp.broadcast_to(jnp.asarray(length_scale, dtype=float), (locs.shape[1],))
    diff = (locs[:, None, :] - locs[None, :, :]) / ls
    cov = amplitude**2 * jnp.exp(-0.5 * jnp.sum(diff**2, axis=-1))
    cov = cov + jitter * amplitude**2 * jnp.eye(locs.shape[0])
    return jnp.linalg.cholesky(cov)


def _gp_categorical_logits(z, mean, chol):
    """Categorical over nodes with GP log-weights ``mean + L z``.

    With ``z ~ Normal(0, 1)^K`` the logits are a GP draw with kernel Cholesky
    factor ``L``. Module-level (not a lambda) so models that use it can be
    pickled.
    """
    return dist.CategoricalLogits(logits=mean + chol @ z)


def _clip_loc_window(center, half_width, lim, degenerate_frac=0.05):
    """Clip each node's window ``center +/- half_width`` to ``lim = (lo, hi)``.

    Nodes whose window is inside ``lim`` keep their values exactly. A window
    wholly outside ``lim`` becomes a narrow window at the nearest bound, half
    width ``min(half_width, degenerate_frac * (hi - lo))``.

    Returns
    -------
    center, half_width, low, high : jax.Array
        The clipped windows.
    """
    center = jnp.asarray(center)
    half_width = jnp.asarray(half_width)
    b_lo, b_hi = lim[0], lim[1]
    lo0, hi0 = center - half_width, center + half_width
    inside = (lo0 >= b_lo) & (hi0 <= b_hi)
    lo = jnp.maximum(lo0, b_lo)
    hi = jnp.minimum(hi0, b_hi)
    hw_deg = jnp.minimum(half_width, degenerate_frac * (b_hi - b_lo))
    below = hi0 <= b_lo  # whole window below the lower bound
    above = lo0 >= b_hi  # whole window above the upper bound
    lo = jnp.where(below, b_lo, jnp.where(above, b_hi - 2 * hw_deg, lo))
    hi = jnp.where(below, b_lo + 2 * hw_deg, jnp.where(above, b_hi, hi))
    new_center = jnp.where(inside, center, 0.5 * (lo + hi))
    new_half = jnp.where(inside, half_width, 0.5 * (hi - lo))
    new_lo = jnp.where(inside, lo0, lo)
    new_hi = jnp.where(inside, hi0, hi)
    return new_center, new_half, new_lo, new_hi


def _gp_windowed_offset(z, center, half_width, chol):
    """Map a whitened GP to per-node values inside ``center +/- half_width``.

    ``value_k = center_k + half_width_k * tanh((L z)_k)``. The tanh keeps every
    node strictly inside its window while neighbouring nodes stay correlated
    through ``L``. Near the centre tanh(x) ~ x, so with amplitude 1/n_sigma the
    prior is close to Normal(center, half_width / n_sigma) per node.
    """
    return center + half_width * jnp.tanh(chol @ z)


def make_offtrack_model_component(
    offtrack_dx,
    stream_model,
    coord_bounds,
    data,
    stream_kinematics=None,
    n_sigma=3.0,
    lattice="rectangular",
    fixed_scales=False,
    sigma_frac=1.0,
    weight_prior="dirichlet",
    logit_scale=2.0,
    stream_track=None,
    track_min_sigma=None,
    track_scale_max_factor=3.0,
    gp_length_scale=None,
    gp_amplitude=None,
    gp_mean=None,
    gp_jitter=1e-6,
    kinematics_gp=False,
    kinematics_gp_length_scale=None,
    kinematics_gp_amplitude=None,
    precompute_anchors=True,
    compute_dtype=jnp.float32,
    phi2_track=None,
    max_track_dphi2=None,
    clip_loc_window=True,
    exclude_locs=None,
):
    """Build the off-track ModelComponent: a lattice of (phi1, phi2) nodes.

    The spatial density is a joint 2D ``IndependentGMM`` over the K nodes, so
    off-track stars are not confined to one phi2 track at a given phi1. pm1, pm2
    and radial_velocity are each a ``TruncatedNormalGMMConditional`` with free
    per-node values that share the spatial nodes' weights, locations and scales
    (``FromDist(("phi1", "phi2"))``) to compute each star's responsibilities, so
    two nodes at the same phi1 but different phi2 have independent kinematics. If
    the stream has a CMD term, the off-track component reuses it unchanged
    (``ComponentMixtureModel`` needs the same coordinates in every component).

    Parameters
    ----------
    offtrack_dx : sequence of float
        ``[phi1_dx, phi2_dx]``: node spacing along each axis. For the
        rectangular lattice the nodes are the K1 x K2 meshgrid of the two axes,
        and each dx also sets that axis's node-width prior (unless
        ``fixed_scales``).
    stream_model : thalweg.ModelComponent
        The stream component (for the CMD term).
    coord_bounds : dict
        ``{coord: (lo, hi)}`` limits.
    data : dict
        Full ragged data, so each kinematic coordinate is conditioned on its own
        stars' (phi1, phi2).
    stream_kinematics : dict, optional
        ``{coord: (mean, std)}`` for any of pm1/pm2/radial_velocity: every
        node's ``loc_vals`` prior is a TruncatedNormal at ``mean`` truncated to
        ``mean +/- n_sigma * std``. Coordinates not given (and not in
        ``stream_track``) get a uniform prior over their bounds.
    n_sigma : float, optional
        Half width, in stream dispersions, of the window for coordinates in
        ``stream_kinematics`` or ``stream_track``. Default 3.
    lattice : {"rectangular", "diamond"}, optional
        Node layout. ``"rectangular"`` (default) is the meshgrid.
        ``"diamond"`` is a staggered lattice with nodes at
        ``(phi1_min + i dx1/2, phi2_min + j dx2/2)`` for i + j even: same-row
        neighbours are dx1 apart, nearest neighbours are diagonal, the node
        density is twice the rectangular one at the same dx, and the lattice
        spans the full bounds.
    fixed_scales : bool, optional
        If False (default), each node's 2D width is sampled with a
        TruncatedNormal prior centred on dx. If True, the widths are fixed at
        ``sigma_frac * (dx1, dx2)`` (rectangular) or
        ``sigma_frac * (dx1/2, dx2/2)`` (diamond), and only the weights are
        fitted spatially.
    sigma_frac : float, optional
        See ``fixed_scales``. ~1 gives nearly ripple-free sums on the diamond
        lattice. Default 1.
    weight_prior : {"dirichlet", "softmax", "gp"}, optional
        Prior on the node weights:

        * ``"dirichlet"`` (default): Dirichlet(1, ..., 1). Poorly conditioned
          at large K under AutoNormal's stick-breaking transform.
        * ``"softmax"``: iid Normal(0, ``logit_scale``) log-amplitudes, weights
          = softmax. Symmetric in the nodes. The sampled
          ``mixing_distribution`` site then holds log-amplitudes (init zeros),
          not probabilities.
        * ``"gp"``: logits = ``gp_mean + L z`` with ``z ~ Normal(0, 1)^K`` and
          ``L`` the Cholesky factor of a squared-exponential kernel over the
          node positions. Neighbouring nodes share information and the map is
          smooth on scales of ``gp_length_scale``. The site holds the whitened
          ``z`` (init zeros = weights softmax(gp_mean)). Keep the node spacing
          at or below about half the length scale.
    logit_scale : float, optional
        Std of the softmax log-amplitude prior; also the default
        ``gp_amplitude``. Default 2.
    stream_track : dict, optional
        Output of `make_stream_track`. For each coordinate in it (takes
        precedence over ``stream_kinematics``), node k's ``loc_vals`` gets a
        hard window ``center_k +/- n_sigma sigma_k`` around the stream track at
        the node's phi1, with a TruncatedNormal(center_k, sigma_k) prior inside.
        ``scale_vals[k]`` is TruncatedNormal(sigma_k, sigma_k) on
        ``[0.05 sigma_k, track_scale_max_factor sigma_k]``. Starting values must
        be inside these bounds; see `evaluate_stream_track_at_nodes`.
    track_min_sigma : dict, optional
        Per-coordinate floor on sigma_k.
    track_scale_max_factor : float or None, optional
        Upper bound of the node scales in units of sigma_k; None for no bound.
        Default 3.
    gp_length_scale : float or array_like of shape (2,)
        Correlation length (deg) of the node log-weights along (phi1, phi2).
        Required for ``weight_prior="gp"``.
    gp_amplitude : float, optional
        Marginal std of the GP log-weights. Defaults to ``logit_scale``.
    gp_mean : float or array_like of shape (K,), optional
        Prior mean of the log-weights (only differences matter), e.g. a value
        that falls off away from the track. Default zero.
    gp_jitter : float, optional
        Diagonal jitter relative to ``gp_amplitude**2``. Default 1e-6.
    kinematics_gp : bool, optional
        If True (requires ``stream_track``), each node's kinematic ``loc_vals``
        are a GP-correlated offset from the track inside the same hard window,
        ``loc_k = center_k + n_sigma sigma_k tanh((L z)_k)``. The sampled site
        holds ``z`` (init zeros = every node on the track); ``scale_vals`` keep
        independent priors. Default False.
    kinematics_gp_length_scale : float or array_like, optional
        Length scale of the kinematics GP. Defaults to ``gp_length_scale``.
    kinematics_gp_amplitude : float, optional
        GP std before the tanh. Defaults to ``1 / n_sigma``, which is close to
        the per-node TruncatedNormal prior near the track.
    precompute_anchors : bool, optional
        With ``fixed_scales=True`` only: compute each kinematic coordinate's
        ``log N_k(phi1, phi2)`` for its stars once
        (``thalweg.distributions.PrecomputedAnchors``) instead of every step;
        pm1 and pm2 share one copy when they cover the same stars. Exact.
        Default True.
    compute_dtype : dtype or None, optional
        dtype of the per-(star, node) arithmetic of the kinematic terms. Default
        float32 (about 2x faster, relative log-likelihood change ~1e-8); None
        keeps float64.
    phi2_track : callable, optional
        phi1 -> phi2 of the stream track, used with ``max_track_dphi2``.
    max_track_dphi2 : float, optional
        Drop every node with ``|phi2 - phi2_track(phi1)| > max_track_dphi2``
        (deg). The lattice itself is unchanged.
    clip_loc_window : bool, optional
        If True (default), clip each node's kinematic window to the coordinate
        bounds (see ``_clip_loc_window``): the GP/tanh window is recentred and
        the TruncatedNormal prior truncated to the clipped range. Without this,
        a node outside the bounds with a tiny scale can have an unbounded
        density (the truncation normalizer of ``TruncatedNormalGMMConditional``
        with ``exact_truncation=False``). False is the old behaviour.
    exclude_locs : array_like of shape (n, 2), optional
        (phi1, phi2) positions of nodes to drop after the ``max_track_dphi2``
        cut, e.g. for a fit without a given off-track feature. Every position
        must match a node.

    Returns
    -------
    offtrack_model : thalweg.ModelComponent
        The component, named ``"offtrack"``.
    offtrack_phi12_locs : jax.Array, shape (K, 2)
        (phi1, phi2) of the nodes.
    """
    stream_kinematics = stream_kinematics if stream_kinematics is not None else {}

    offtrack_phi1_dx, offtrack_phi2_dx = offtrack_dx

    phi1_lim = coord_bounds['phi1']
    phi2_lim = coord_bounds['phi2']
    pm1_lim = coord_bounds['pm1']
    pm2_lim = coord_bounds['pm2']
    rv_lim = coord_bounds['radial_velocity']

    if lattice not in ("rectangular", "diamond"):
        raise ValueError(f"lattice must be 'rectangular' or 'diamond', got {lattice!r}")
    if weight_prior not in ("dirichlet", "softmax", "gp"):
        raise ValueError(
            f"weight_prior must be 'dirichlet', 'softmax' or 'gp', got {weight_prior!r}"
        )
    if weight_prior == "gp" and gp_length_scale is None:
        raise ValueError("weight_prior='gp' needs gp_length_scale (deg, scalar or (phi1, phi2)).")
    if kinematics_gp and not stream_track:
        raise ValueError("kinematics_gp=True needs stream_track (see make_stream_track).")
    if kinematics_gp and (kinematics_gp_length_scale is None and gp_length_scale is None):
        raise ValueError("kinematics_gp=True needs kinematics_gp_length_scale (or gp_length_scale).")

    if lattice == "rectangular":
        offtrack_phi1_nodes = jnp.arange(
            phi1_lim[0] + offtrack_phi1_dx,
            phi1_lim[1] - offtrack_phi1_dx / 2 + 1e-3,  # factor of two added by hand to make sure the high phi1 edge is properly included
            offtrack_phi1_dx,
        )
        offtrack_phi2_nodes = jnp.arange(
            phi2_lim[0] + offtrack_phi2_dx,
            phi2_lim[1] - offtrack_phi2_dx / 2 + 1e-3,  # factor of two added by hand to make sure the high phi2 edge is properly included
            offtrack_phi2_dx,
        )
        K1 = offtrack_phi1_nodes.shape[0]
        K2 = offtrack_phi2_nodes.shape[0]
        K = K1 * K2

        # Full K1 x K2 meshgrid of (phi1, phi2) node locations, raveled into the
        # (2, K) locs shape IndependentGMM expects for a D=2 grid.
        phi1_grid, phi2_grid = jnp.meshgrid(
            offtrack_phi1_nodes, offtrack_phi2_nodes, indexing="ij",
        )
        offtrack_phi12_locs = jnp.stack([phi1_grid.ravel(), phi2_grid.ravel()], axis=0)  # (2, K)
        half_dx = jnp.array([offtrack_phi1_dx, offtrack_phi2_dx])  # per-axis unit for fixed scales
    else:
        # Diamond (checkerboard) lattice: rectangular grid of half-spacings
        # (a, b), keeping only nodes with i + j even.
        a = float(offtrack_phi1_dx) / 2
        b = float(offtrack_phi2_dx) / 2
        n1 = int(jnp.floor((float(phi1_lim[1]) - float(phi1_lim[0])) / a + 1e-6)) + 1
        n2 = int(jnp.floor((float(phi2_lim[1]) - float(phi2_lim[0])) / b + 1e-6)) + 1
        ii, jj = jnp.meshgrid(jnp.arange(n1), jnp.arange(n2), indexing="ij")
        keep = ((ii + jj) % 2 == 0).ravel()
        offtrack_phi12_locs = jnp.stack(
            [
                (phi1_lim[0] + a * ii.ravel())[keep],
                (phi2_lim[0] + b * jj.ravel())[keep],
            ],
            axis=0,
        )  # (2, K)
        K = offtrack_phi12_locs.shape[1]
        half_dx = jnp.array([a, b])

    if max_track_dphi2 is not None:
        if phi2_track is None:
            raise ValueError("max_track_dphi2 needs phi2_track (callable phi1 -> phi2).")
        _locs_np = np.asarray(offtrack_phi12_locs)
        _dphi2 = _locs_np[1] - np.asarray(phi2_track(_locs_np[0]))
        _band = np.abs(_dphi2) <= float(max_track_dphi2)
        if not _band.any():
            raise ValueError("max_track_dphi2 removed every offtrack node.")
        offtrack_phi12_locs = jnp.asarray(_locs_np[:, _band])
        K = offtrack_phi12_locs.shape[1]

    if exclude_locs is not None:
        # no-feature tests: drop the lattice nodes at these (phi1, phi2) positions (matched to 1e-6 deg)
        _locs_np = np.asarray(offtrack_phi12_locs)
        _ex = np.asarray(exclude_locs, dtype=float).reshape(-1, 2)
        _hit = np.any((np.abs(_locs_np[0][:, None] - _ex[None, :, 0]) < 1e-6)
                      & (np.abs(_locs_np[1][:, None] - _ex[None, :, 1]) < 1e-6), axis=1)
        if _hit.sum() != len(_ex):
            raise ValueError(f"exclude_locs: matched {_hit.sum()} of {len(_ex)} nodes")
        offtrack_phi12_locs = jnp.asarray(_locs_np[:, ~_hit])
        K = offtrack_phi12_locs.shape[1]

    stream_track = stream_track if stream_track is not None else {}
    if stream_track:
        _node_track = evaluate_stream_track_at_nodes(
            stream_track, offtrack_phi12_locs.T, track_min_sigma
        )

    if kinematics_gp:
        _kin_ls = gp_length_scale if kinematics_gp_length_scale is None else kinematics_gp_length_scale
        _kin_amp = (1.0 / n_sigma) if kinematics_gp_amplitude is None else kinematics_gp_amplitude
        _kin_chol = _se_kernel_cholesky(offtrack_phi12_locs.T, _kin_ls, _kin_amp, gp_jitter)

    def _loc_vals_prior(coord_name, lim):
        """Prior on the node locations of one kinematic coordinate.

        The per-node stream-track window if ``stream_track`` has this coordinate;
        otherwise a TruncatedNormal on the stream's global value, truncated to
        +/- n_sigma std, if ``stream_kinematics`` gives one; otherwise
        Uniform(*lim).
        """
        if coord_name in stream_track:
            center, sigma = _node_track[coord_name]
            win_center, half_width = center, n_sigma * sigma
            win_lo, win_hi = center - n_sigma * sigma, center + n_sigma * sigma
            if clip_loc_window:
                win_center, half_width, win_lo, win_hi = _clip_loc_window(
                    center, n_sigma * sigma, lim
                )
            if kinematics_gp:
                # Whitened GP squashed into the same hard window (see docstring).
                return (
                    functools.partial(
                        _gp_windowed_offset,
                        center=win_center, half_width=half_width, chol=_kin_chol,
                    ),
                    dist.Normal(0.0, 1.0).expand([K]),
                )
            return dist.TruncatedNormal(
                loc=center, scale=sigma,
                low=win_lo, high=win_hi,
            )
        if coord_name in stream_kinematics:
            mean, std = stream_kinematics[coord_name]
            return dist.TruncatedNormal(
                loc=mean, scale=std,
                low=mean - n_sigma * std, high=mean + n_sigma * std,
            ).expand([K])
        return dist.Uniform(low=lim[0], high=lim[1]).expand([K])

    def _scale_vals_prior(coord_name, lim):
        """TruncatedNormal prior on the node widths of one kinematic coordinate.

        Per node from ``stream_track``; otherwise informed by the stream's global
        dispersion (``stream_kinematics``); otherwise a generic prior of about 10%
        of the coordinate's bounds.
        """
        if coord_name in stream_track:
            _, sigma = _node_track[coord_name]
            high = None if track_scale_max_factor is None else track_scale_max_factor * sigma
            return dist.TruncatedNormal(
                loc=sigma, scale=sigma, low=0.05 * sigma, high=high,
            )
        if coord_name in stream_kinematics:
            _, std = stream_kinematics[coord_name]
            scale_loc = std
        else:
            scale_loc = 0.1 * (lim[1] - lim[0])
        return dist.TruncatedNormal(
            loc=scale_loc, scale=scale_loc, low=0.05 * scale_loc,
        ).expand([K])

    ## NOTE: This model is tied to the stream model only for the CMD term
    ##       (see below) -- the spatial term is a genuine joint (phi1, phi2)
    ##       grid, and pm1/pm2/radial_velocity are each their own per-node
    ##       TruncatedNormalGMMConditional (see the module NOTE above),
    ##       sharing the grid's sampled weights/locs/scales via FromDist.
    coord_distributions = {
        ("phi1", "phi2"): IndependentGMM,
        "pm1": TruncatedNormalGMMConditional,
        "pm2": TruncatedNormalGMMConditional,
        "radial_velocity": TruncatedNormalGMMConditional,
    }

    dx_per_axis = jnp.array([offtrack_phi1_dx, offtrack_phi2_dx])[:, None]  # (2, 1)
    if weight_prior == "gp":
        _amp = logit_scale if gp_amplitude is None else gp_amplitude
        _chol = _se_kernel_cholesky(offtrack_phi12_locs.T, gp_length_scale, _amp, gp_jitter)
        _mean = jnp.zeros(K) if gp_mean is None else jnp.broadcast_to(jnp.asarray(gp_mean, dtype=float), (K,))
        mixing_spec = (
            functools.partial(_gp_categorical_logits, mean=_mean, chol=_chol),
            dist.Normal(0.0, 1.0).expand([K]),
        )
    elif weight_prior == "softmax":
        mixing_spec = (
            dist.CategoricalLogits,
            dist.Normal(0.0, logit_scale).expand([K]),
        )
    else:
        mixing_spec = (dist.Categorical, dist.Dirichlet(jnp.full(K, 1)))

    if fixed_scales:
        scales_spec = jnp.broadcast_to((sigma_frac * half_dx)[:, None], (2, K))
    else:
        scales_spec = dist.TruncatedNormal(
            loc=dx_per_axis, scale=dx_per_axis, low=0.1 * dx_per_axis,
        ).expand([2, K])

    # Precomputed (constant) spatial anchors log N_k(phi1, phi2) for each
    # kinematic coordinate's own stars; only valid when the node scales are fixed.
    kin_x = {
        c: jnp.stack([_coord_x(data, c), _coord_x2(data, c)], axis=-1)
        for c in ("pm1", "pm2", "radial_velocity")
    }
    kin_extra = {c: {"compute_dtype": compute_dtype} for c in kin_x}
    if fixed_scales and precompute_anchors:
        _low = jnp.array([phi1_lim[0], phi2_lim[0]])[:, None]
        _high = jnp.array([phi1_lim[1], phi2_lim[1]])[:, None]
        _shared = []  # (x, anchors): reuse one object for identical x (pm1/pm2)
        for c, xc in kin_x.items():
            match = next(
                (a for x0, a in _shared if x0.shape == xc.shape and bool(jnp.array_equal(x0, xc))),
                None,
            )
            if match is None:
                match = PrecomputedAnchors(
                    offtrack_phi12_locs, scales_spec, xc, low=_low, high=_high,
                    dtype=compute_dtype,
                )
                _shared.append((xc, match))
            kin_extra[c]["anchor_log_probs"] = match

    coord_parameters = {
        ("phi1", "phi2"): {
            "mixing_distribution": mixing_spec,
            "locs": offtrack_phi12_locs,
            "scales": scales_spec,
            "low": jnp.array([phi1_lim[0], phi2_lim[0]])[:, None],
            "high": jnp.array([phi1_lim[1], phi2_lim[1]])[:, None],
        },
        "pm1": {
            "conditioning_dist": FromDist(("phi1", "phi2")),
            "loc_vals": _loc_vals_prior("pm1", pm1_lim),
            "scale_vals": _scale_vals_prior("pm1", pm1_lim),
            "x": kin_x["pm1"],
            "low": pm1_lim[0],
            "high": pm1_lim[1],
            **kin_extra["pm1"],
        },
        "pm2": {
            "conditioning_dist": FromDist(("phi1", "phi2")),
            "loc_vals": _loc_vals_prior("pm2", pm2_lim),
            "scale_vals": _scale_vals_prior("pm2", pm2_lim),
            "x": kin_x["pm2"],
            "low": pm2_lim[0],
            "high": pm2_lim[1],
            **kin_extra["pm2"],
        },
        "radial_velocity": {
            "conditioning_dist": FromDist(("phi1", "phi2")),
            "loc_vals": _loc_vals_prior("radial_velocity", rv_lim),
            "scale_vals": _scale_vals_prior("radial_velocity", rv_lim),
            "x": kin_x["radial_velocity"],
            "low": rv_lim[0],
            "high": rv_lim[1],
            **kin_extra["radial_velocity"],
        },
    }
    conditional_data = {
        "pm1": {"x": "phi1"},
        "pm2": {"x": "phi1"},
        "radial_velocity": {"x": "phi1"},
    }

    if CMD_COORD in stream_model.coord_distributions:
        # `ComponentMixtureModel` requires every component in a mixture to
        # share the same `coord_names` (see
        # `thalweg.model.ComponentMixtureModel.__post_init__`), so
        # once the stream model has a CMD_COORD term (see
        # `make_stream_model_component`'s `stream_isochrone` argument), the
        # offtrack component -- which is combined with the stream model in
        # Stage 4's full mixture -- must have one too, or the mixture
        # construction will fail. Physically, offtrack stars are stream
        # stars that have scattered spatially off the main track, so it's
        # natural to tie the offtrack CMD term directly to the stream's
        # (fixed-track) IsochroneCMD term -- unlike pm1/pm2/rv above, this
        # one stays a direct reuse of the stream's own single term (i.e. it
        # does *not* get its own per-node freedom); revisit this if offtrack
        # stars' colors/magnitudes should also vary node-to-node.
        coord_distributions[CMD_COORD] = stream_model.coord_distributions[CMD_COORD]
        coord_parameters[CMD_COORD] = stream_model.coord_parameters[CMD_COORD]
        conditional_data[CMD_COORD] = {"x": "phi1"}

    offtrack_model = ModelComponent(
        name="offtrack",
        coord_distributions=coord_distributions,
        coord_parameters=coord_parameters,
        conditional_data=conditional_data,
    )

    # (K, 2), not (2, K): matches how downstream code (e.g. the Stage 4
    # notebook's diagnostic scatter plot) indexes this as
    # `offtrack_phi12_locs[:, 0]` / `[:, 1]` for the phi1/phi2 columns of
    # each of the K grid nodes.
    return offtrack_model, offtrack_phi12_locs.T