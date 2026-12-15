"""
Contamination component for the stream-only (Stage 2) fit.

The Stage 2 sample (``stream_data``) is the on-sky corridor around a stream
track, inside a phi1-dependent proper-motion (and optionally RV) window, after
the CMD cut. Even that sample has some background stars in it, and where the
stream is faint a stream-only model widens to absorb them. This module adds a
second, nuisance component for those stars:

    p(star) = (1 - f) p_stream(star) + f p_contam(star)

with the contamination density

    p_contam = p(phi1) * U(phi2 | window(phi1)) * U(pm1 | window(phi1))
               * U(pm2 | window(phi1)) * [U(rv | window(phi1))] * [p_bkg(CMD | phi1)]

* phi1: an IndependentGMM on the background's phi1 knots, so it can follow the
  background density along the stream. It is initialized from the Stage 1
  background phi1 density (`contamination_init_params`).
* phi2, pm1, pm2, rv: uniform inside the selection window, which can depend
  on phi1 (`WindowUniform`). The window is the one used to build stream_data,
  so the density is normalized over exactly the selected volume.
* CMD: the pretrained background CMD flow, frozen (same as the background
  component; stream_data has the same CMD cut the flow was trained on).
* f: one global weight, with a prior that favors small values
  (Dirichlet([a_stream, a_contam]), e.g. [20, 1], i.e. f ~ Beta(1, 20)).

The component is only used in Stage 2. Stages 3 and 4 use the stream
parameters from Stage 2 and model the background with the full background
component, as before.

Window format
-------------
A window for one coordinate is a dict

    {"x": phi1 grid (sorted), "lo": lower edge at x, "hi": upper edge at x,
     "log_offset": float (optional, default 0)}

`log_offset` is added to the log density. It is only needed when two
coordinates are selected jointly (e.g. the CATS proper-motion ellipse, which
is not a product of a pm1 and a pm2 window): then the per-coordinate windows
are the ellipse's bounding box and the offset log(box area / ellipse area)
fixes the joint normalization.
"""

from __future__ import annotations

import functools
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
from jax.typing import ArrayLike

__all__ = [
    "WindowUniform",
    "make_contamination_component",
    "contamination_init_params",
    "window_mask",
]


class WindowUniform(dist.Distribution):
    """Uniform density between phi1-dependent edges lo(x) and hi(x).

    The edges are tabulated on a grid in x (phi1) and linearly interpolated
    (constant past the ends). Like the thalweg spline distributions, ``x`` is fixed
    at construction (the stars' phi1) and can be overridden in
    ``log_prob(value, x=...)`` and ``sample(..., x=...)``, e.g. for grid plots.

    `log_prob_convolved` ignores measurement errors on purpose. The window is
    applied to the *observed* values and the background is broad compared with
    the window, so the observed contaminant density is uniform inside the window
    and zero outside, whatever the errors. Convolving a uniform true density with
    the errors would put probability outside the window, where no star can be,
    and under-normalize it inside.

    Parameters
    ----------
    x : array_like
        Conditioning values (phi1) of the stars.
    window_x : array_like
        Sorted grid on which the edges are tabulated.
    window_lo, window_hi : array_like
        Lower and upper window edges at ``window_x``.
    log_offset : float, optional
        Constant added to the log density (see the module docstring, *Window
        format*). Default 0.
    outside_log_prob : float, optional
        Log density returned outside the window. A large negative number rather
        than ``-inf``, so a star just outside an edge (float round-off) cannot
        make the mixture log-likelihood NaN. Default -1e4.
    validate_args : bool, optional
        Passed to `numpyro.distributions.Distribution`.
    """

    support = dist.constraints.real
    reparametrized_params = []

    def __init__(
        self,
        x: ArrayLike,
        window_x: ArrayLike,
        window_lo: ArrayLike,
        window_hi: ArrayLike,
        log_offset: float = 0.0,
        outside_log_prob: float = -1e4,
        validate_args: bool | None = None,
    ) -> None:
        self.x = jnp.asarray(x)
        self.window_x = jnp.asarray(window_x)
        self.window_lo = jnp.asarray(window_lo)
        self.window_hi = jnp.asarray(window_hi)
        self.log_offset = log_offset
        # A large negative number rather than -inf, so a star that sits just
        # outside the window (e.g. from float round-off at an edge) cannot turn
        # the mixture log-likelihood into NaN.
        self.outside_log_prob = outside_log_prob
        super().__init__(batch_shape=self.x.shape, event_shape=(), validate_args=validate_args)

    def bounds(self, x: ArrayLike | None = None) -> tuple[jax.Array, jax.Array]:
        """Window edges at ``x``.

        Parameters
        ----------
        x : array_like, optional
            Conditioning values; defaults to the stored ``x``.

        Returns
        -------
        lo, hi : jax.Array
            Interpolated lower and upper edges.
        """
        x = self.x if x is None else jnp.asarray(x)
        lo = jnp.interp(x, self.window_x, self.window_lo)
        hi = jnp.interp(x, self.window_x, self.window_hi)
        return lo, hi

    def _x_for(self, value, x):
        if x is None:
            return self.x
        x = jnp.asarray(x)
        # plot_stream_cmd._make_lp_dict passes the full-sample phi1 to
        # distributions it has no special case for, also for ragged
        # coordinates (pm/rv), whose values are a subset. Use the stored x then.
        if x.ndim == 1 and value.ndim == 1 and x.shape != value.shape and value.shape == self.x.shape:
            return self.x
        return x

    def log_prob(self, value: ArrayLike, x: ArrayLike | None = None) -> jax.Array:
        """Log density: ``-log(hi - lo) + log_offset`` inside the window.

        Parameters
        ----------
        value : array_like
            Values of the coordinate.
        x : array_like, optional
            Conditioning values; defaults to the stored ``x``. A full-sample ``x``
            passed for a ragged coordinate (whose values are a subset) is replaced
            by the stored ``x``.

        Returns
        -------
        jax.Array
            Log density, ``outside_log_prob`` outside the window.
        """
        value = jnp.asarray(value)
        lo, hi = self.bounds(self._x_for(value, x))
        width = jnp.maximum(hi - lo, 1e-12)
        inside = (value >= lo) & (value <= hi)
        return jnp.where(inside, -jnp.log(width) + self.log_offset, self.outside_log_prob)

    def log_prob_convolved(self, value: ArrayLike, err: ArrayLike, x: ArrayLike | None = None) -> jax.Array:
        """Return `log_prob`; the errors are ignored (see the class docstring).

        Parameters
        ----------
        value : array_like
            Observed values.
        err : array_like
            Measurement errors (unused).
        x : array_like, optional
            Conditioning values.

        Returns
        -------
        jax.Array
            Log density.
        """
        del err
        return self.log_prob(value, x=x)

    def sample(self, key: jax.Array, sample_shape: Any = (), x: ArrayLike | None = None) -> jax.Array:
        """Draw uniform samples inside the window.

        Parameters
        ----------
        key : jax.Array
            PRNG key.
        sample_shape : tuple, optional
            Leading sample shape.
        x : array_like, optional
            Conditioning values; defaults to the stored ``x``.

        Returns
        -------
        jax.Array
            Samples of shape ``sample_shape + x.shape``.
        """
        lo, hi = self.bounds(x)
        u = jax.random.uniform(key, shape=tuple(sample_shape) + lo.shape)
        return lo + u * (hi - lo)


def window_mask(phi1, value, window) -> np.ndarray:
    """Boolean mask of the values inside a selection window.

    Parameters
    ----------
    phi1 : array_like
        phi1 of each star.
    value : array_like
        Coordinate values of each star.
    window : dict
        Window as described in the module docstring (keys ``x``, ``lo``, ``hi``).

    Returns
    -------
    numpy.ndarray
        True where ``lo(phi1) <= value <= hi(phi1)``; NaN values give False.
    """
    phi1 = np.asarray(phi1, dtype=float)
    value = np.asarray(value, dtype=float)
    lo = np.interp(phi1, window["x"], window["lo"])
    hi = np.interp(phi1, window["x"], window["hi"])
    with np.errstate(invalid="ignore"):
        return (value >= lo) & (value <= hi)


def _coord_x(data, coord):
    """phi1 values aligned with ``data[coord]``.

    Same convention as ``initialize_stream._coord_x``: ragged coordinates carry
    their own ``"<coord>_phi1"`` array.
    """
    name = coord if isinstance(coord, str) else "-".join(coord)
    return data.get(f"{name}_phi1", data["phi1"])


def make_contamination_component(
    data: dict,
    windows: dict,
    coord_bounds: dict,
    coord_order,
    phi1_knot_spacing: float,
    cmd_coord=None,
    cmd_log_probs: ArrayLike | None = None,
    name: str = "contamination",
):
    """Build the ModelComponent for the contamination in stream_data.

    Parameters
    ----------
    data : dict
        The stream_data dict (ragged format, as for the stream component).
    windows : dict
        ``{coord: window}`` for every coordinate in ``coord_order`` except phi1
        and the CMD (window format in the module docstring).
    coord_bounds : dict
        Only ``coord_bounds["phi1"]`` is used (knot range and truncation of the
        phi1 GMM).
    coord_order : sequence
        The stream component's ``coord_distributions`` keys, in order.
        ``ComponentMixtureModel`` needs every component to have the same
        coordinates in the same order.
    phi1_knot_spacing : float
        Spacing of the phi1 GMM knots. Use the background's, so the knots match
        and the Stage 1 phi1 fit can be copied as the starting point.
    cmd_coord : str or tuple, optional
        Key of the CMD coordinate.
    cmd_log_probs : array_like, optional
        Precomputed per-star log densities of the background CMD flow on
        ``data`` (as the background component uses). Required if ``cmd_coord``
        is in ``coord_order``.
    name : str, optional
        Component name. Default ``"contamination"``.

    Returns
    -------
    thalweg.ModelComponent
        phi1: `~thalweg.distributions.IndependentGMM` on edge-aligned knots;
        other coordinates: `WindowUniform`; CMD: `cmd_flow_density.FrozenLogProb`.

    Raises
    ------
    ValueError
        If the stream has a CMD term and ``cmd_log_probs`` is not given.
    KeyError
        If a coordinate has no window.
    """
    from thalweg import ModelComponent
    from thalweg.distributions import IndependentGMM

    from cmd_flow_density import FrozenLogProb

    phi1_lim = coord_bounds["phi1"]
    from initialize_stream import edge_knots  # first/last knot at the phi1 limits

    knots = edge_knots(phi1_lim[0], phi1_lim[1], phi1_knot_spacing)

    coord_distributions, coord_parameters, conditional_data = {}, {}, {}
    for coord in coord_order:
        if coord == "phi1":
            coord_distributions["phi1"] = IndependentGMM
            coord_parameters["phi1"] = {
                "mixing_distribution": (dist.Categorical, dist.Dirichlet(jnp.ones(len(knots)))),
                "locs": knots.reshape(1, -1),
                "scales": dist.TruncatedNormal(
                    loc=0.5 * phi1_knot_spacing, scale=0.5 * phi1_knot_spacing, low=0.1 * phi1_knot_spacing
                ).expand([knots.shape[0]]),
                "low": jnp.array([phi1_lim[0]])[:, None],
                "high": jnp.array([phi1_lim[1]])[:, None],
            }
        elif cmd_coord is not None and coord == cmd_coord:
            if cmd_log_probs is None:
                msg = "the stream component has a CMD term, so pass cmd_log_probs (background flow on data)"
                raise ValueError(msg)
            coord_distributions[coord] = functools.partial(FrozenLogProb, log_probs=jnp.asarray(cmd_log_probs))
            coord_parameters[coord] = {}
            conditional_data[coord] = {}
        else:
            if coord not in windows:
                msg = f"no selection window for {coord!r}; windows has {list(windows)}"
                raise KeyError(msg)
            w = windows[coord]
            coord_distributions[coord] = WindowUniform
            coord_parameters[coord] = {
                "x": jnp.asarray(_coord_x(data, coord)),
                "window_x": jnp.asarray(w["x"]),
                "window_lo": jnp.asarray(w["lo"]),
                "window_hi": jnp.asarray(w["hi"]),
                "log_offset": float(w.get("log_offset", 0.0)),
            }
            conditional_data[coord] = {"x": "phi1"}

    return ModelComponent(
        name=name,
        coord_distributions=coord_distributions,
        coord_parameters=coord_parameters,
        conditional_data=conditional_data,
    )


def contamination_init_params(contam_model, bkg_model=None, bkg_params=None, verbose=True):
    """Compute starting values for the contamination phi1 GMM.

    If the Stage 1 background fit is given, its phi1 density is the starting
    point: copied directly when the knots match, otherwise evaluated at the
    contamination knots. Without it, the weights are uniform.

    Parameters
    ----------
    contam_model : thalweg.ModelComponent
        The component from `make_contamination_component`.
    bkg_model : thalweg.ModelComponent, optional
        Stage 1 background component.
    bkg_params : dict, optional
        Nested Stage 1 background parameters.
    verbose : bool, optional
        Print which start was used. Default True.

    Returns
    -------
    dict
        Nested ``{"phi1": {"mixing_distribution": ..., "scales": ...}}``.
    """
    p1 = contam_model.coord_parameters["phi1"]
    knots = np.asarray(p1["locs"]).ravel()
    spacing = float(np.diff(knots).mean()) if len(knots) > 1 else 1.0
    init = {"phi1": {"mixing_distribution": jnp.ones(len(knots)) / len(knots),
                     "scales": jnp.full(len(knots), spacing)}}
    if bkg_model is None or bkg_params is None or "phi1" not in bkg_params:
        if verbose:
            print("contamination phi1: uniform start (no Stage 1 background fit given)")
        return init

    bkg_knots = np.asarray(bkg_model.coord_parameters["phi1"]["locs"]).ravel()
    bp = bkg_params["phi1"]
    if bkg_knots.shape == knots.shape and np.allclose(bkg_knots, knots):
        init["phi1"] = {"mixing_distribution": jnp.asarray(bp["mixing_distribution"]),
                        "scales": jnp.asarray(bp["scales"])}
        how = "copied from the Stage 1 background (same knots)"
    else:
        d = bkg_model.make_dists(pars=bkg_params)["phi1"]
        lp = np.asarray(d.log_prob(jnp.asarray(knots)[:, None])).ravel()
        w = np.exp(lp - lp.max())
        init["phi1"]["mixing_distribution"] = jnp.asarray(w / w.sum())
        how = "background phi1 density evaluated at the contamination knots"
    if verbose:
        print(f"contamination phi1: {how}")
    return init
