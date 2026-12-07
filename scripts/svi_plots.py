"""
Post-fit plot helpers for the stream-membership SVI notebooks.

Stream-agnostic: nothing here knows about GD-1 or AAU. Coordinate names,
component names, the CMD bands and plot ranges are all arguments, with
defaults that match the current pipeline (coords phi2/pm1/pm2/rv, CMD bands
``initialize_stream.CMD_COORD``, components "stream" and "offtrack").

Used directly by notebooks/CMD_Cut_and_Modeling_Pipeline/svi_runs_streamlined.ipynb
and, through the thin wrapper aau/aau_plots.py, by the AAU notebooks.
"""

from __future__ import annotations

import jax
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from thalweg.model import ComponentMixtureModel
from thalweg.plot import plot_data_projections

import initialize_stream as init_stream
from initialization_helpers import plot_shape_only_residual, plot_shape_only_residual_mixture

try:
    import cmasher as cmr

    CMAP = cmr.sunburst_r
    RESID_CMAP = cmr.fusion
    BLANK = cmr.take_cmap_colors(CMAP, N=2, return_fmt="hex")[0]
except ImportError:  # pragma: no cover
    CMAP = "viridis"
    RESID_CMAP = "RdBu_r"
    BLANK = "white"

ALL_COORDS = ("phi2", "pm1", "pm2", "radial_velocity")
CMD_COORD = init_stream.CMD_COORD  # (mag, second band); color = mag - second band

LABELS = {
    "phi1": r"$\phi_1$ [deg]",
    "phi2": r"$\phi_2$ [deg]",
    "pm1": r"$\mu_{\phi_1}$ [mas/yr]",
    "pm2": r"$\mu_{\phi_2}$ [mas/yr]",
    "radial_velocity": r"$v_r$ [km/s]",
}


def _label(c):
    return LABELS.get(c, c)


def _cmd_labels(cmd_coord):
    m1, m2 = cmd_coord
    return f"{m1} - {m2}", m1


def _row_vmax(x, y, xgrid, ygrid, pct=99.5):
    H, *_ = np.histogram2d(np.asarray(x), np.asarray(y), bins=[np.asarray(xgrid), np.asarray(ygrid)])
    return np.percentile(H[H > 0], pct) if np.any(H > 0) else 1.0


def _ndata(data, coord):
    """Number of stars measured in `coord` (ragged pm/rv have their own length)."""
    return len(data["phi1"]) if coord == "phi2" else len(data[coord])


def _present(coords, data, grids):
    return [c for c in coords if c in data and c in grids]


def _component(mixture_model, name):
    names = [c.name for c in mixture_model.components]
    i = names.index(name)
    return i, mixture_model.components[i]


# ---------------------------------------------------------------------------
# Fit diagnostics
# ---------------------------------------------------------------------------

def plot_loss(svi_results, title="", ax=None):
    """Negative ELBO vs step, zoomed on the second half of the run."""
    losses = np.asarray(svi_results.losses)
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 3.5))
    ax.plot(losses, lw=0.5)
    lo = np.nanmin(losses[len(losses) // 2:]) if len(losses) > 1 else losses[-1]
    if np.isfinite(lo) and lo != 0:
        converged_range = np.max(losses[-int(len(losses) / 2):]) - np.min(losses[-int(len(losses) / 2):]) 
        ax.set_ylim(lo, lo + 5*converged_range)
    ax.set_xlabel("SVI step")
    ax.set_ylabel("negative ELBO")
    ax.set_title(f"{title}  (final {losses[-1]:.6g})")
    ax.grid()
    plt.show()


def plot_dmr(model, data, params, grids, coords=ALL_COORDS, title="", vmax=None,
             resid_frac=5.0, mask_polygon=None, savepath=None):
    """Data | Model | Residual for each (phi1, coord) pair.

    Works for a single ModelComponent or a ComponentMixtureModel. Coordinates
    missing from `data` or `grids` (e.g. no RV) are skipped.
    vmax: None (99.5th percentile of the data histogram, per row), a number,
    or a {coord: vmax} dict. The residual color range is +-vmax/resid_frac.
    mask_polygon: (N, 2) phi1/phi2 vertices drawn over the phi2 row, e.g. the
    stream corridor that a background-only fit excludes.
    """
    coords = _present(coords, data, grids)
    x_data = {c: init_stream._coord_x(data, c) for c in coords}
    fig, axes = plt.subplots(len(coords), 3, figsize=(18, 3.3 * len(coords)), sharex=True,
                             sharey="row", constrained_layout=True)
    axes = np.atleast_2d(axes)
    for row, c in enumerate(coords):
        if vmax is None:
            vm = _row_vmax(x_data[c], data[c], grids["phi1"], grids[c])
        elif isinstance(vmax, dict):
            vm = vmax[c]
        else:
            vm = vmax
        # label=False: thalweg's default labels don't cover every coord (e.g. radial_velocity)
        plot_data_projections(data=data, grids=grids, axes=axes[row, 0], coord_names=[("phi1", c)], label=False,
                              pcolormesh_kwargs=dict(rasterized=True, vmin=0, vmax=vm, cmap=CMAP),
                              x_data=x_data)
        model.plot_model_projections(ndata=_ndata(data, c), grids=grids, grid_coord_names=[("phi1", c)],
                                     pars=params, axes=axes[row, 1], label=False,
                                     pcolormesh_kwargs=dict(rasterized=True, vmin=0, vmax=vm, cmap=CMAP))
        v = vm / resid_frac
        model.plot_residual_projections(grids=grids, grid_coord_names=[("phi1", c)], pars=params,
                                        data=data, axes=axes[row, 2], label=False, x_data=x_data,
                                        pcolormesh_kwargs=dict(vmin=-v, vmax=v, cmap=RESID_CMAP, rasterized=True))
        axes[row, 0].set_ylabel(_label(c))
        if c == "phi2" and mask_polygon is not None:
            for ax in axes[row]:
                ax.add_patch(mpl.patches.Polygon(np.asarray(mask_polygon), facecolor=BLANK, alpha=1))
    axes[-1, 1].set_xlabel(_label("phi1"))
    axes[0, 0].set_title("Data", fontsize=20)
    axes[0, 1].set_title("Model", fontsize=20)
    axes[0, 2].set_title("Residual", fontsize=20)
    if title:
        fig.suptitle(title, fontsize=15)
    if savepath is not None:
        fig.savefig(savepath, dpi=110)
    plt.show()


def plot_shape_residuals(model, data, params, grids, coords=ALL_COORDS, title=""):
    """Column-normalized (shape-only) residuals of p(coord | phi1), one panel
    per coordinate. Uses the mixture or single-component version depending on
    the model type (see initialization_helpers.plot_shape_only_residual)."""
    coords = _present(coords, data, grids)
    # duck-typed rather than isinstance: after an autoreload of thalweg.model, objects built
    # before the reload are no longer instances of the reloaded ComponentMixtureModel class
    fn = plot_shape_only_residual_mixture if hasattr(model, "components") else plot_shape_only_residual
    fig, axes = plt.subplots(1, len(coords), figsize=(5.5 * len(coords), 4), constrained_layout=True)
    for ax, c in zip(np.atleast_1d(axes), coords):
        fn(c, model, data, params, grids, ax=ax)
    if title:
        fig.suptitle(title, fontsize=15)
    plt.show()


def plot_cmd_flow_check(cmd_flow, cmd_norm_stats, data, key, cmd_coord=CMD_COORD,
                        color_range=(-0.5, 1.5), mag_range=(12, 23), bins=100,
                        title="background CMD: data vs flow"):
    """Hess diagrams of the background data, samples from the CMD flow
    (conditioned on each star's phi1), and their difference."""
    from cmd_flow_density import CalibratedFlowDensity

    m1, m2 = cmd_coord
    cmd_dist = CalibratedFlowDensity(flow=cmd_flow, norm_stats=cmd_norm_stats, x=data["phi1"])
    s = jax.vmap(lambda k, x: cmd_dist.sample(k, x=x))(jax.random.split(key, len(data["phi1"])), data["phi1"])
    rng = [list(color_range), list(mag_range)]
    H1, xe, ye = np.histogram2d(np.asarray(data[m1] - data[m2]), np.asarray(data[m1]), bins=bins, range=rng)
    H2, _, _ = np.histogram2d(np.asarray(s[:, 0] - s[:, 1]), np.asarray(s[:, 0]), bins=bins, range=rng)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), constrained_layout=True)
    axes[0].pcolormesh(xe, ye, H1.T, norm=mpl.colors.LogNorm(), cmap=CMAP, rasterized=True)
    axes[1].pcolormesh(xe, ye, H2.T, norm=mpl.colors.LogNorm(), cmap=CMAP, rasterized=True)
    r = H1 - H2
    v = np.nanmax(np.abs(r)) or 1.0
    axes[2].pcolormesh(xe, ye, r.T, cmap=RESID_CMAP, vmin=-v, vmax=v, rasterized=True)
    xl, yl = _cmd_labels(cmd_coord)
    for ax, t in zip(axes, ["data", "flow", "data - flow"]):
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        ax.invert_yaxis()
        ax.set_title(t)
    fig.suptitle(title)
    plt.show()


# ---------------------------------------------------------------------------
# Membership and component plots
# ---------------------------------------------------------------------------

def plot_members(data, p_stream, coord_bounds, p_offtrack=None, cut=0.5, mag_max=None,
                 kin_coord="pm1", cmd_coord=CMD_COORD, title="", savepath=None, data_err=None):
    """Likely members (p_stream [+ p_offtrack] > cut, optionally mag < mag_max)
    on the sky, in (phi1, kin_coord) and in the CMD, plus the
    membership-probability histograms. Returns the boolean `likely` mask.

    kin_coord : str or sequence of str
        Kinematic coordinate(s) to plot against phi1, one row each (e.g.
        ("pm1", "pm2")).
    data_err : dict, optional
        The err dict the model was fit with. When given, kinematic points get
        their measurement error bars.
    """
    p_stream = np.asarray(p_stream)
    p_mem = p_stream + (np.asarray(p_offtrack) if p_offtrack is not None else 0.0)
    likely = p_mem > cut
    has_cmd = all(b in data for b in cmd_coord)
    if mag_max is not None and has_cmd:
        likely &= np.asarray(data[cmd_coord[0]]) < mag_max
    label = "p(stream)" + (" + p(off-track)" if p_offtrack is not None else "")
    print(f"N({label} > {cut}) = {int(likely.sum())} / {len(p_mem)}   sum({label}) = {p_mem.sum():.1f}")

    kin_coords = [kin_coord] if isinstance(kin_coord, str) else list(kin_coord)
    kin_coords = [c for c in kin_coords if c in data]
    nrow = max(2, 1 + len(kin_coords))
    fig, axes = plt.subplots(nrow, 2, figsize=(16, 3.5 * nrow), constrained_layout=True,
                             gridspec_kw={"width_ratios": [3, 1]})
    sc = axes[0, 0].scatter(np.asarray(data["phi1"])[likely], np.asarray(data["phi2"])[likely],
                            c=p_mem[likely], s=3, cmap="gray_r", vmin=0.25, vmax=1, rasterized=True)
    axes[0, 0].set_ylim(coord_bounds["phi2"])
    axes[0, 0].set_ylabel(_label("phi2"))
    plt.colorbar(sc, ax=axes[0, 0], label=label)

    for row, c in enumerate(kin_coords, start=1):
        ax = axes[row, 0]
        valid = np.asarray(data[init_stream._valid_mask_key(c)])
        lk = likely[valid]
        x = np.asarray(init_stream._coord_x(data, c))[lk]
        y = np.asarray(data[c])[lk]
        if data_err is not None and data_err.get(c) is not None:
            ax.errorbar(x, y, yerr=np.asarray(data_err[c])[lk], fmt="o", ms=2, elinewidth=0.6,
                        alpha=0.6, rasterized=True)
        else:
            ax.scatter(x, y, s=3, rasterized=True)
        ax.set_ylabel(_label(c))
        if c in coord_bounds:
            ax.set_ylim(coord_bounds[c])
    axes[-1, 0].set_xlabel(_label("phi1"))
    if not kin_coords:
        axes[1, 0].set_xlabel(_label("phi1"))
    for ax in axes[1:, 0]:
        ax.sharex(axes[0, 0])

    if has_cmd:
        m1, m2 = (np.asarray(data[b]) for b in cmd_coord)
        axes[0, 1].scatter((m1 - m2)[likely], m1[likely], s=3, rasterized=True)
        axes[0, 1].invert_yaxis()
        xl, yl = _cmd_labels(cmd_coord)
        axes[0, 1].set_xlabel(xl)
        axes[0, 1].set_ylabel(yl)

    axes[1, 1].hist(p_stream, bins=50, alpha=0.6, label="stream")
    if p_offtrack is not None:
        axes[1, 1].hist(np.asarray(p_offtrack), bins=50, alpha=0.6, label="off-track")
    axes[1, 1].set_yscale("log")
    axes[1, 1].legend()
    axes[1, 1].set_xlabel("membership probability")
    for ax in axes[2:, 1]:
        ax.set_visible(False)
    if title:
        fig.suptitle(title, fontsize=15)
    if savepath is not None:
        fig.savefig(savepath, dpi=110)
    plt.show()
    return likely


def plot_component_densities(mixture_model, params, data, grids, components=("stream", "offtrack"),
                             coords=ALL_COORDS, node_locs=None, node_component="offtrack", title=""):
    """Each named component's density in every (phi1, coord) projection,
    scaled by its fitted mixture weight (expected counts in `data`, so the
    colors compare directly to plot_dmr's Model column). Columns are
    components, rows are coordinates. `node_locs` (K, 2) are overplotted on
    the phi2 panel of `node_component`."""
    coords = _present(coords, data, grids)
    fig, axes = plt.subplots(len(coords), len(components), figsize=(9 * len(components), 3 * len(coords)),
                             sharex=True, squeeze=False, constrained_layout=True)
    for j, comp in enumerate(components):
        i, model = _component(mixture_model, comp)
        w = float(params["mixture-probs"][i])
        for row, c in enumerate(coords):
            model.plot_model_projections(ndata=w * _ndata(data, c), grids=grids,
                                         grid_coord_names=[("phi1", c)], pars=params[comp],
                                         axes=axes[row, j], label=False,
                                         pcolormesh_kwargs=dict(rasterized=True, cmap=CMAP, vmin=0))
            axes[row, j].set_ylabel(_label(c))
        axes[-1, j].set_xlabel(_label("phi1"))
        axes[0, j].set_title(f"{comp} (weight {w:.4f})", fontsize=15)
        if comp == node_component and node_locs is not None and "phi2" in coords:
            axes[coords.index("phi2"), j].scatter(node_locs[:, 0], node_locs[:, 1], s=4, c="tab:blue", alpha=0.6)
    if title:
        fig.suptitle(title, fontsize=15)
    plt.show()


def plot_offtrack_summary(mixture_model, params, data, grids, node_locs=None, likely=None,
                          stream_name="stream", offtrack_name="offtrack", savepath=None):
    """Paper-style figure in (phi1, phi2): the off-track density (top), and
    stream + off-track with likely members overplotted (bottom), both scaled
    by the fitted mixture weights."""
    i_str, stream_model = _component(mixture_model, stream_name)
    i_off, off_model = _component(mixture_model, offtrack_name)
    n = len(data["phi1"])
    w_str = float(params["mixture-probs"][i_str])
    w_off = float(params["mixture-probs"][i_off])

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 5), sharex=True, constrained_layout=True)
    _, _, pcm_off = off_model.plot_model_projections(
        ndata=w_off * n, grids=grids, pars=params[offtrack_name], grid_coord_names=[("phi1", "phi2")],
        axes=ax1, label=False, pcolormesh_kwargs=dict(rasterized=True, cmap=CMAP))
    if node_locs is not None:
        ax1.scatter(node_locs[:, 0], node_locs[:, 1], color="tab:blue", s=3)
    fig.colorbar(pcm_off[0], ax=ax1).set_label(r"$n$ per bin", fontsize=14)

    # Draw the stream projection on a throwaway axis to get its grid values,
    # then plot stream + off-track on ax2.
    tmp_fig, tmp_ax = plt.subplots()
    _, _, pcm_str = stream_model.plot_model_projections(
        ndata=w_str * n, grids=grids, pars=params[stream_name], grid_coord_names=[("phi1", "phi2")],
        axes=tmp_ax, label=False, pcolormesh_kwargs=dict(rasterized=True, cmap=CMAP))
    total = pcm_str[0].get_array() + pcm_off[0].get_array()
    plt.close(tmp_fig)
    im = ax2.pcolormesh(np.asarray(grids["phi1"]), np.asarray(grids["phi2"]), total, rasterized=True, cmap=CMAP)
    fig.colorbar(im, ax=ax2).set_label(r"$n$ per bin", fontsize=14)
    if likely is not None:
        ax2.scatter(np.asarray(data["phi1"])[likely], np.asarray(data["phi2"])[likely],
                    s=1, alpha=0.5, c="b", rasterized=True)
    ax2.set_xlabel(_label("phi1"))
    ax1.set_ylabel(_label("phi2"))
    ax2.set_ylabel(_label("phi2"))
    ax1.set_title(offtrack_name)
    ax2.set_title(f"{stream_name} + {offtrack_name}")
    if savepath is not None:
        fig.savefig(savepath)
    plt.show()


# ---------------------------------------------------------------------------
# Summaries
# ---------------------------------------------------------------------------

def stream_track_on_grid(stream_model, stream_params, phi1_grid, coords=ALL_COORDS):
    """Mean and width of the fitted stream track in each coordinate on a phi1
    grid (from the TruncatedNormalSpline location / scale splines). Returns
    {"phi1": grid, coord: loc, f"{coord}_width": scale}."""
    dists = stream_model.make_dists(stream_params)
    out = {"phi1": np.asarray(phi1_grid)}
    for c in coords:
        d = dists.get(c)
        if d is None or not hasattr(d, "_loc_spl"):
            continue
        out[c] = np.asarray(d._loc_spl(phi1_grid))
        out[f"{c}_width"] = np.asarray(d._scale_spl(phi1_grid))
    return out
