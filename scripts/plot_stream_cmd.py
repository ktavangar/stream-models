"""Membership probabilities and diagnostics for the stream's CMD term.

The stream CMD term is the fixed single-population ``IsochroneCMD``
distribution of ``initialize_stream.make_stream_model_component`` (coordinate
``initialize_stream.CMD_COORD``), following the stream CMD modelling of
Starkman et al. 2025.

Two entry points:

- `compute_membership_probs`: per-star membership probabilities
  ``p(component | data)`` for every component of a fitted
  ``ComponentMixtureModel``. It scores each star with the same error
  convolution as the fit (``log_prob_convolved``), so fit and membership
  treat errors identically.
- `plot_stream_cmd_fit`: a three-panel figure:

  1. the CMD of the data (optionally coloured by stream membership) with the
     fitted isochrone ridge line at several phi1;
  2. the fitted apparent distance-modulus track against phi1, with the fixed
     literature track;
  3. likely members against ``IsochroneCMD`` samples drawn at the same phi1.

Examples
--------
Stage 2 (stream-only fit, no membership probabilities yet)::

    from plot_stream_cmd import plot_stream_cmd_fit
    fig, axes = plot_stream_cmd_fit(stream_model, stream_params, stream_data)

Stages 3 and 4 (colour the CMD by fitted stream membership)::

    from plot_stream_cmd import compute_membership_probs, plot_stream_cmd_fit
    membership = compute_membership_probs(mm, run_data, run_data_err, full_params)
    fig, axes = plot_stream_cmd_fit(
        stream_model_mm, full_params["stream"], run_data,
        membership_probs=membership["stream"],
    )
"""

import jax
import jax.numpy as jnp
import numpyro.distributions as dist
import matplotlib.pyplot as plt
import numpy as np

import initialize_stream as init_stream
from thalweg.distributions import (
    IndependentGMM,
    TruncatedNormalSpline,
    TruncatedNormal1DSplineMixture,
    TruncatedNormalGMMConditional,
)

__all__ = ["compute_membership_probs", "plot_stream_cmd_fit"]


def _make_lp_dict(model, data, data_err, params):
    """Per-component, per-star total log-posterior.

    The sum over coordinates of each term's log density plus
    ``log(mixture-probs)``. Started as a copy of ``run_full_gd1_model.make_lp_dict``
    (copied to avoid that script's ``cats`` import).

    Coordinates with a per-star error in ``data_err`` are scored with the
    distribution's ``log_prob_convolved``, the same error convolution the fit
    uses; coordinates without errors use ``log_prob``. pm1, pm2 and
    radial_velocity are ragged: each is evaluated on its own stars (with their own
    phi1, or (phi1, phi2) for the off-track ``TruncatedNormalGMMConditional``
    terms) and scattered back to the full sample with
    ``initialize_stream._scatter_ragged_lp``, so a missing measurement adds 0.

    Parameters
    ----------
    model : thalweg.ComponentMixtureModel
        The mixture.
    data, data_err : dict
        Ragged data and errors.
    params : dict
        Nested (expanded) parameters of the mixture.

    Returns
    -------
    dict
        ``{component name: jax.Array of shape (N,)}``.
    """
    lp_dict = {}

    for n_comp, component in enumerate(model.components):
        dists = component.make_dists(params[component.name])
        component_lp_stack = jnp.empty((len(dists), len(data["phi1"])))

        for i, (coord_name, dist_) in enumerate(dists.items()):
            if isinstance(coord_name, tuple):  # e.g. (phi1, phi2) offtrack, or the CMD term
                _data = jnp.stack([data[k] for k in coord_name], axis=-1)
            else:
                _data = jnp.asarray(data[coord_name])
            # NOTE: `_errors` is deliberately *not* computed here for every
            # coordinate -- `data_err` (from `table_to_arrays`) only has
            # entries for the ragged pm1/pm2/radial_velocity coordinates.
            # phi1/phi2 (position space) and the CMD magnitudes are treated
            # as noiseless, so they have no `data_err` entry at all; eagerly
            # looking one up for them raised `KeyError: 'phi1'`. Each branch
            # below that actually needs an error term looks it up itself.

            if isinstance(dist_, (IndependentGMM, dist.Uniform)):
                variable_lp = dist_.log_prob(value=_data)

            # ---------------------------------------------------------------
            # CONSISTENT WITH THE FIT: pm1/pm2/radial_velocity terms with a
            # per-star error in `data_err` are scored with each distribution's
            # `log_prob_convolved`, the same exact error convolution that
            # `ComponentMixtureModel.__call__` now uses during SVI (see
            # thalweg/distributions/convolved.py). Coordinates with
            # no error entry (e.g. the stream's phi2 track) use the plain
            # `log_prob`, also exactly as in the fit. This replaces the
            # hand-built truncnorm code commented out below, which
            #   - truncated the *inflated* Normal at [low, high] (approximate;
            #     the exact convolved density is not a truncated Normal),
            #   - skipped the loc clipping that TruncatedNormalSpline applies,
            #   - ignored errors entirely for the offtrack
            #     TruncatedNormalGMMConditional terms, and
            #   - assumed spline mixing weights (`_mixing_spls`) for the
            #     background mixtures.
            # ---------------------------------------------------------------
            elif isinstance(
                dist_,
                (TruncatedNormalGMMConditional, TruncatedNormalSpline, TruncatedNormal1DSplineMixture),
            ):
                if isinstance(dist_, TruncatedNormalGMMConditional):
                    # offtrack: conditioned on this coordinate's own valid-star
                    # (phi1, phi2) pairs, the same `x` used at fit time.
                    _x = jnp.stack(
                        [init_stream._coord_x(data, coord_name), init_stream._coord_x2(data, coord_name)],
                        axis=-1,
                    )
                else:
                    # Ragged coordinates have their own valid-star phi1 subsample.
                    _x = init_stream._coord_x(data, coord_name)

                _errors = None if isinstance(coord_name, tuple) else data_err.get(coord_name)
                if _errors is None:
                    variable_lp = dist_.log_prob(_data, x=_x)
                else:
                    variable_lp = dist_.log_prob_convolved(_data, jnp.asarray(_errors), x=_x)

            # --- previous hand-built version (kept for reference) ---
            # elif isinstance(dist_, TruncatedNormalGMMConditional):
            #     # pm1/pm2/radial_velocity for the offtrack component: ragged
            #     # (not every star has this measurement) and conditioned on
            #     # this coordinate's own valid-star (phi1, phi2) pairs --
            #     # exactly the `x` convention `make_offtrack_model_component`
            #     # built at fit time (see `init_stream._coord_x`/`_coord_x2`),
            #     # so the full 2D joint responsibility is used here too,
            #     # rather than falling back to a phi1-only marginal.
            #     _x = jnp.stack(
            #         [init_stream._coord_x(data, coord_name), init_stream._coord_x2(data, coord_name)],
            #         axis=-1,
            #     )
            #     variable_lp = dist_.log_prob(value=_data, x=_x)
            #
            # elif isinstance(dist_, TruncatedNormalSpline):
            #     # Not every TruncatedNormalSpline coordinate has a real
            #     # per-star error in `data_err` -- only the ragged pm1/pm2/
            #     # radial_velocity measurements do. Other coordinates using
            #     # this same distribution class (e.g. the stream's "phi2"
            #     # track) are treated as noiseless, so default to 0 error
            #     # rather than assuming a `data_err` entry exists.
            #     _errors = jnp.asarray(data_err.get(coord_name, 0.0))
            #     # Ragged coordinates (pm1/pm2/radial_velocity) have their own,
            #     # generally-shorter valid-star phi1 subsample -- `_coord_x`
            #     # returns that if present, else falls back to `data["phi1"]`.
            #     _phi1 = init_stream._coord_x(data, coord_name)
            #     spline_mean = dist_._loc_spl(_phi1)
            #     adjusted_spline_scale = jnp.sqrt(dist_._scale_spl(_phi1) ** 2 + _errors**2)
            #     lower = (dist_.low - spline_mean) / adjusted_spline_scale
            #     higher = (dist_.high - spline_mean) / adjusted_spline_scale
            #     variable_lp = jax.scipy.stats.truncnorm.logpdf(
            #         x=_data, loc=spline_mean, scale=adjusted_spline_scale, a=lower, b=higher
            #     )
            #
            # elif isinstance(dist_, TruncatedNormal1DSplineMixture):
            #     # NOTE: see the matching NOTE in the TruncatedNormalSpline
            #     # branch above -- default to 0 error for any coordinate that
            #     # has no real per-star error in `data_err`.
            #     _errors = jnp.asarray(data_err.get(coord_name, 0.0))
            #     _phi1 = init_stream._coord_x(data, coord_name)
            #     spline_mean = jnp.stack(
            #         [dist_._component_distributions[i]._loc_spl(_phi1) for i in range(dist_._n_components)]
            #     )
            #     spline_scale = jnp.stack(
            #         [dist_._component_distributions[i]._scale_spl(_phi1) for i in range(dist_._n_components)]
            #     )
            #     adjusted_spline_scale = jnp.sqrt(spline_scale**2 + _errors**2)
            #     lower = (dist_.low - spline_mean) / adjusted_spline_scale
            #     higher = (dist_.high - spline_mean) / adjusted_spline_scale
            #     component_lp = jax.scipy.stats.truncnorm.logpdf(
            #         x=_data[None, :], loc=spline_mean, scale=adjusted_spline_scale, a=lower, b=higher
            #     )
            #     # Mixing weights are now a spline function of phi1 (see
            #     # spline_mixture.py's `mixing_vals` support) instead of one
            #     # global weight, so `params[...]["mixing_distribution"]` no
            #     # longer exists. Evaluate the per-component mixing logits at
            #     # each data point's phi1 -- mirroring exactly how
            #     # spline_mean/spline_scale are evaluated above -- and softmax
            #     # over components to get properly-normalized, per-datapoint
            #     # weights (shape (K, len(data))).
            #     mixing_logits = jnp.stack([spl(_phi1) for spl in dist_._mixing_spls])
            #     log_mixture_weights = jax.nn.log_softmax(mixing_logits, axis=0)
            #     weighted_comp_lp = component_lp + log_mixture_weights
            #     variable_lp = jax.scipy.special.logsumexp(weighted_comp_lp, axis=0)

            else:
                # Handles IsochroneCMD (and anything else phi1-conditioned).
                variable_lp = dist_.log_prob(value=_data, x=jnp.asarray(data["phi1"]))

            # Ragged coordinates (pm1/pm2/radial_velocity) produce a
            # shorter-than-full-length `variable_lp` here -- scatter it back
            # into a full-length array (0 for stars missing this coordinate,
            # so they simply don't contribute this term to the summed total
            # log-posterior below) before stacking. Full-length coordinates
            # (phi1, phi2, and tuple-keyed terms like the offtrack spatial
            # grid or the CMD term) have no valid-mask entry in `data`, so
            # this is a no-op for them.
            mask_key = None if isinstance(coord_name, tuple) else init_stream._valid_mask_key(coord_name)
            if mask_key is not None and mask_key in data:
                variable_lp = init_stream._scatter_ragged_lp(len(data["phi1"]), data[mask_key], variable_lp)

            component_lp_stack = component_lp_stack.at[i].set(variable_lp)

        comp_lp = jnp.sum(component_lp_stack, axis=0) + jnp.log(params["mixture-probs"][n_comp])
        lp_dict[component.name] = comp_lp

    return lp_dict


def compute_membership_probs(mixture_model, data, data_err, params):
    """Per-star membership probabilities for every component of a mixture.

    The per-component log-posteriors of `_make_lp_dict`, softmax-normalized over
    components: the standard mixture responsibility ``p(component | data)``.

    Parameters
    ----------
    mixture_model : thalweg.ComponentMixtureModel
        The fitted mixture (Stage 3 or 4).
    data, data_err : dict
        Ragged data and errors, as used in the fit (or any other aligned data
        set).
    params : dict
        Nested (expanded) fitted parameters, e.g. from
        ``svi_helpers.get_svi_params``.

    Returns
    -------
    dict
        ``{component name: array of shape (len(data["phi1"]),)}``; the values
        sum to 1 over components for each star.
    """
    lp_dict = _make_lp_dict(mixture_model, data, data_err, params)
    names = mixture_model.component_names
    lps = jnp.stack([lp_dict[name] for name in names], axis=0)  # (n_components, N)
    probs = jax.nn.softmax(lps, axis=0)
    return {name: probs[i] for i, name in enumerate(names)}


def plot_stream_cmd_fit(
    stream_model,
    stream_params,
    data,
    *,
    membership_probs=None,
    phi1_vals=None,
    n_track_phi1=5,
    n_flow_samples=3000,
    flow_sample_key=None,
    cmap="viridis",
    track_cmap="plasma",
    figsize=(15, 4.2),
):
    """Three-panel diagnostic of the stream's fitted ``IsochroneCMD`` term.

    Parameters
    ----------
    stream_model : thalweg.ModelComponent
        A stream component with a CMD term (built with ``stream_isochrone=``),
        either the Stage 2 stream model or the one inside a Stage 3/4 mixture.
    stream_params : dict
        The stream component's nested fitted parameters, e.g. Stage 2's
        ``stream_params`` or ``full_params["stream"]``.
    data : dict
        Must contain ``"phi1"`` and the two magnitude columns of
        ``initialize_stream.CMD_COORD``, aligned with ``membership_probs``.
    membership_probs : array_like, optional
        Per-star stream membership probability. If given, it colours panel 1
        and restricts panel 3 to ``p > 0.5``; otherwise all of ``data`` is
        used (right for a Stage 2 fit, whose data are stream-only).
    phi1_vals : array_like, optional
        phi1 (deg) at which to draw the shifted ridge line. Default
        ``n_track_phi1`` percentiles (5th to 95th) of ``data["phi1"]``.
    n_track_phi1 : int, optional
        Number of default ridge lines. Default 5.
    n_flow_samples : int, optional
        Largest number of ``IsochroneCMD`` samples drawn for panel 3. Default
        3000.
    flow_sample_key : jax.Array, optional
        PRNG key for the samples. Default ``PRNGKey(0)``.
    cmap, track_cmap : str, optional
        Colour maps for the membership colouring and the ridge lines.
    figsize : tuple of float, optional
        Figure size. Default (15, 4.2).

    Returns
    -------
    fig : matplotlib.figure.Figure
    axes : numpy.ndarray of matplotlib.axes.Axes

    Raises
    ------
    ValueError
        If ``stream_model`` has no CMD term.
    """
    if init_stream.CMD_COORD not in stream_model.coord_distributions:
        msg = (
            "stream_model has no CMD term -- it must be built with "
            "stream_isochrone=... (see make_stream_model_component)."
        )
        raise ValueError(msg)

    cmd_dist = stream_model.make_dists(stream_params)[init_stream.CMD_COORD]

    mag1 = np.asarray(data["PS_g"])
    mag2 = np.asarray(data["PS_r"])
    phi1 = np.asarray(data["phi1"])
    probs_arr = None if membership_probs is None else np.asarray(membership_probs)

    fig, axes = plt.subplots(1, 3, figsize=figsize, constrained_layout=True)

    # --- Panel 1: CMD scatter (optionally membership-colored) + isochrone
    # ridge lines at several representative phi1 values ---
    ax = axes[0]
    if probs_arr is not None:
        sc = ax.scatter(
            mag1-mag2, mag1, c=probs_arr, cmap=cmap, vmin=0, vmax=1,
            s=3, alpha=0.7, rasterized=True,
        )
        cb = fig.colorbar(sc, ax=ax)
        cb.set_label("p(stream)")
    else:
        ax.scatter(mag1-mag2, mag1, color="0.4", s=3, alpha=0.5, rasterized=True)

    if phi1_vals is None:
        phi1_vals = np.percentile(phi1, np.linspace(5, 95, n_track_phi1))
    else:
        phi1_vals = np.asarray(phi1_vals)

    abs_mag_grid = jnp.linspace(cmd_dist._abs_mag_min, cmd_dist._abs_mag_max, 200)
    ridge_color = np.asarray(cmd_dist._color_spl(abs_mag_grid) + cmd_dist.color_offset)
    abs_mag_grid_np = np.asarray(abs_mag_grid)

    track_line_colors = plt.get_cmap(track_cmap)(np.linspace(0.15, 0.9, len(phi1_vals)))
    for phi1_val, tc in zip(phi1_vals, track_line_colors, strict=True):
        dm = float(cmd_dist._distmod(jnp.asarray(phi1_val)))
        ax.plot(
            ridge_color, abs_mag_grid_np + dm, color=tc, lw=1.5,
            label=rf"$\phi_1={phi1_val:.0f}^\circ$",
        )
    ax.legend(fontsize=7, loc="upper left", ncol=2, framealpha=0.8)
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylim(10, 22)
    ax.invert_yaxis()
    ax.set_xlabel("BP - RP")
    ax.set_ylabel("Gaia G")
    ax.set_title("Stream CMD + fitted isochrone track")

    # --- Panel 2: fitted vs. literature (Valluri+24) distance-modulus track ---
    ax = axes[1]
    phi1_grid = np.linspace(phi1.min(), phi1.max(), 200)
    dm_raw = np.polyval(np.asarray(cmd_dist.distmod_coeffs), phi1_grid)
    dm_fit = np.asarray(cmd_dist._distmod(jnp.asarray(phi1_grid)))
    dm_off = np.asarray(cmd_dist.dm_offset, dtype=float)
    ax.plot(phi1_grid, dm_raw, "k--", lw=1.5, label="Valluri+24 (fixed)")
    if getattr(cmd_dist, "dm_knots", None) is None:
        lab = f"fitted (dm_offset={float(dm_off):+.3f} mag)"
    else:
        lab = f"fitted (dm_offset spline, {dm_off.min():+.2f}..{dm_off.max():+.2f} mag)"
        kn = np.asarray(cmd_dist.dm_knots)
        ax.plot(kn, np.polyval(np.asarray(cmd_dist.distmod_coeffs), kn) + dm_off, "o", color="C1", ms=4)
    ax.plot(phi1_grid, dm_fit, "C1-", lw=1.5, label=lab)
    ax.set_xlabel(r"$\phi_1$ [deg]")
    ax.set_ylabel("apparent distance modulus")
    ax.legend(fontsize=8)
    ax.set_title("Distance-modulus track")

    # --- Panel 3: likely-member data vs. IsochroneCMD posterior samples,
    # drawn at the same phi1 values, as a sanity check on the fit ---
    ax = axes[2]
    member_mask = np.ones(len(phi1), dtype=bool) if probs_arr is None else probs_arr > 0.5
    n_member = int(member_mask.sum())
    ax.scatter(
        mag1[member_mask]-mag2[member_mask], mag1[member_mask], s=4, alpha=0.5, color="0.3",
        label=f"data (N={n_member})", rasterized=True,
    )

    key = flow_sample_key if flow_sample_key is not None else jax.random.PRNGKey(0)
    phi1_for_samples = jnp.asarray(phi1[member_mask][:n_flow_samples])
    samples = jax.vmap(lambda k, x: cmd_dist.sample(k, x=x))(
        jax.random.split(key, phi1_for_samples.shape[0]), phi1_for_samples
    )
    # `IsochroneCMD.sample()` returns (magnitude1, magnitude2) -- e.g.
    # (PS_g, PS_r) -- matching its (magnitude1, magnitude2) `log_prob`/
    # `sample` convention, NOT a precomputed (color, magnitude) pair. Compute
    # the color here for plotting, same as the `mag1 - mag2` done for the
    # real data above and in panel 1.
    sample_mag1 = np.asarray(samples[:, 0])
    sample_mag2 = np.asarray(samples[:, 1])
    ax.scatter(
        sample_mag1 - sample_mag2, sample_mag1, s=4, alpha=0.5,
        color="C1", label=f"IsochroneCMD samples (N={phi1_for_samples.shape[0]})",
        rasterized=True,
    )
    ax.legend(fontsize=8)
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylim(10, 22)
    ax.invert_yaxis()
    ax.set_xlabel("BP - RP")
    ax.set_ylabel("Gaia G")
    ax.set_title("Likely members vs. model samples")

    return fig, axes
