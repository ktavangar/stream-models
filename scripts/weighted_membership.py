"""Probability-weighted (sum of p) views of an SVI membership run.

A p > 0.5 cut keeps only stars whose own data single them out. Below the Gaia
proper-motion limit (g0 ~ 21) a star has only its position and CMD, so its
membership probability is capped near the local stream / (stream + background)
ratio, often 0.2-0.3, and a p > 0.5 cut drops nearly all faint stream stars
even though the model has found them. Summing p over stars (or weighting
histograms by p) counts those stars statistically. These plots sit next to the
p > 0.5 plots; they do not replace them.

Nothing here is stream specific: every function takes a members table
(columns ``phi1``, ``phi2``, ``g_0``, ``r_0``, ``p_stream``, ``p_offtrack``,
optional ``has_pm``) and a callable for the reference phi2 track. For a PS1
stream, pass a table whose ``g_0``/``r_0`` hold the PS1 magnitudes (the labels
say g0 and (g-r)0).

Examples
--------
::

    import weighted_membership as wm   # with <repo>/scripts on sys.path
    wm.plot_all(members_table, track_phi2=lambda x: cfg.track_value(x, "phi2"),
                phi1_lim=cfg.PHI1_LIM, phi2_lim=cfg.PHI2_LIM, out_dir=FIG_DIR)
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

MAG_LABEL = r"$g_0$"
COLOR_LABEL = r"$(g-r)_0$"


# ---------------------------------------------------------------- helpers

def _arrays(members, p_cols=("p_stream", "p_offtrack")):
    """phi1, phi2, g0, r0, p (summed over ``p_cols``) and has_pm from a members table."""
    p = np.zeros(len(members))
    for c in p_cols:
        p = p + np.nan_to_num(np.asarray(members[c], float))
    has_pm = (np.asarray(members["has_pm"], bool) if "has_pm" in members.colnames
              else np.ones(len(members), bool))
    return dict(phi1=np.asarray(members["phi1"], float), phi2=np.asarray(members["phi2"], float),
                g=np.asarray(members["g_0"], float), r=np.asarray(members["r_0"], float),
                p=p, has_pm=has_pm)


def _strip_area(track_phi2, phi1_lim, phi2_lim, lo, hi, n=2000):
    """Area (deg^2, no cos factor) of ``track + [lo, hi]`` clipped to ``phi2_lim``."""
    x = np.linspace(*phi1_lim, n)
    t = track_phi2(x)
    a = np.clip(t + lo, *phi2_lim)
    b = np.clip(t + hi, *phi2_lim)
    return np.trapezoid(np.maximum(b - a, 0), x) if hasattr(np, "trapezoid") else np.trapz(np.maximum(b - a, 0), x)


def on_track_vs_sideband(members, track_phi2, phi1_lim, phi2_lim, *, on_half_width=0.4,
                         sidebands=((1.8, 3.5),), mag_bins=None, p_cut=0.5,
                         p_cols=("p_stream", "p_offtrack")):
    """Per magnitude bin: on-track excess, summed p and the count above a cut.

    The excess is the background-subtracted star count in an on-track strip;
    the sideband counts are scaled by the ratio of strip areas (clipped to
    ``phi2_lim``). Masked objects are not subtracted from either area.

    Parameters
    ----------
    members : astropy.table.Table
        Members table (see the module docstring).
    track_phi2 : callable
        phi1 -> phi2 of the reference track.
    phi1_lim, phi2_lim : tuple of float
        Region.
    on_half_width : float, optional
        Half width of the on-track strip, deg. Default 0.4.
    sidebands : sequence of tuple, optional
        ``(lo, hi)`` phi2 offsets from the track (signed, so one side can be
        left out, e.g. to avoid a second component). Default ``((1.8, 3.5),)``.
    mag_bins : array_like, optional
        Magnitude bin edges. Default 0.5 mag bins over the data.
    p_cut : float, optional
        Default 0.5.
    p_cols : sequence of str, optional
        Columns summed into p. Default ``("p_stream", "p_offtrack")``.

    Returns
    -------
    dict
        ``mag_bins``, ``mag``, ``excess``, ``excess_err``, ``sum_p``, ``n_cut``,
        ``frac_pm`` (fraction of on-track stars with a Gaia PM), ``scale``,
        ``on_half_width`` and ``p_cut``.
    """
    d = _arrays(members, p_cols)
    if mag_bins is None:
        mag_bins = np.arange(np.floor(np.nanmin(d["g"]) * 2) / 2, np.nanmax(d["g"]) + 0.5, 0.5)
    inbox = (d["phi1"] >= phi1_lim[0]) & (d["phi1"] <= phi1_lim[1])
    dphi2 = d["phi2"] - track_phi2(d["phi1"])
    on = inbox & (np.abs(dphi2) < on_half_width)
    side = np.zeros_like(on)
    side_area = 0.0
    for lo, hi in sidebands:
        side |= inbox & (dphi2 >= lo) & (dphi2 < hi)
        side_area += _strip_area(track_phi2, phi1_lim, phi2_lim, lo, hi)
    scale = _strip_area(track_phi2, phi1_lim, phi2_lim, -on_half_width, on_half_width) / side_area

    def h(mask, w=None):
        return np.histogram(d["g"][mask], mag_bins, weights=None if w is None else w[mask])[0]

    n_on, n_side = h(on), h(side)
    return dict(mag_bins=mag_bins, mag=0.5 * (mag_bins[1:] + mag_bins[:-1]),
                excess=n_on - scale * n_side,
                excess_err=np.sqrt(n_on + scale ** 2 * n_side),
                sum_p=h(on, d["p"]),
                n_cut=h(on & (d["p"] > p_cut)),
                frac_pm=np.divide(h(on & d["has_pm"]), n_on, out=np.zeros(len(n_on)), where=n_on > 0),
                scale=scale, on_half_width=on_half_width, p_cut=p_cut)


# ---------------------------------------------------------------- plots

def plot_sum_p_vs_mag(stats, ax=None, title=None):
    """Plot the on-track excess, the summed p and N(p > cut) per magnitude bin.

    Parameters
    ----------
    stats : dict
        Output of `on_track_vs_sideband`.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on.
    title : str, optional
        Axes title.

    Returns
    -------
    matplotlib.axes.Axes
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4))
    m = stats["mag"]
    ax.errorbar(m, stats["excess"], yerr=stats["excess_err"], fmt="o", color="k", ms=4,
                label="on-track excess (sideband-subtracted)")
    ax.step(m, stats["sum_p"], where="mid", color="C3", lw=2, label=r"$\sum p$ (on track)")
    ax.step(m, stats["n_cut"], where="mid", color="C0", lw=1.5, ls="--",
            label=f"N(p > {stats['p_cut']})")
    ax2 = ax.twinx()
    ax2.plot(m, stats["frac_pm"], color="0.6", lw=1, ls=":")
    ax2.set_ylim(0, 1.05)
    ax2.set_ylabel("fraction with Gaia PM", color="0.5")
    ax.axhline(0, color="0.8", lw=0.8)
    ax.set_xlabel(MAG_LABEL)
    ax.set_ylabel(f"stars per {np.diff(stats['mag_bins'])[0]:.2g} mag")
    ax.set_title(title or f"|Δφ₂| < {stats['on_half_width']}° of the reference track", fontsize=10)
    ax.legend(fontsize=8, loc="upper left")
    return ax


def plot_p_vs_mag(members, ax=None, p_cut=0.5, p_cols=("p_stream", "p_offtrack"), mag_bins=None):
    """Plot upper percentiles of p per magnitude bin (the ceiling once PMs run out).

    Parameters
    ----------
    members : astropy.table.Table
        Members table.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on.
    p_cut : float, optional
        Reference line. Default 0.5.
    p_cols : sequence of str, optional
        Columns summed into p.
    mag_bins : array_like, optional
        Default 0.25 mag bins.

    Returns
    -------
    matplotlib.axes.Axes
    """
    d = _arrays(members, p_cols)
    if mag_bins is None:
        mag_bins = np.arange(np.floor(np.nanmin(d["g"])), np.nanmax(d["g"]) + 0.25, 0.25)
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 3.5))
    idx = np.digitize(d["g"], mag_bins) - 1
    m = 0.5 * (mag_bins[1:] + mag_bins[:-1])
    for q, ls in ((99, "-"), (90, "--")):
        v = [np.percentile(d["p"][idx == i], q) if (idx == i).sum() > 20 else np.nan
             for i in range(len(m))]
        ax.plot(m, v, color="C3", ls=ls, label=f"{q}th percentile of p")
    ax.axhline(p_cut, color="C0", lw=1, ls=":", label=f"p = {p_cut}")
    ax.set_xlabel(MAG_LABEL); ax.set_ylabel("p(member)"); ax.set_ylim(0, 1.02)
    ax.legend(fontsize=8)
    return ax


def plot_sum_p_sky(members, track_phi2, phi1_lim, phi2_lim, *, mag_split=21.0, p_cut=0.5,
                   bin_deg=(0.25, 0.1), p_cols=("p_stream", "p_offtrack"), extra_tracks=()):
    """Sky maps: stars with p > p_cut next to summed-p maps of bright and faint stars.

    Parameters
    ----------
    members : astropy.table.Table
        Members table.
    track_phi2 : callable
        phi1 -> phi2 of the reference track.
    phi1_lim, phi2_lim : tuple of float
        Region.
    mag_split : float, optional
        Bright/faint split in g0. Default 21.
    p_cut : float, optional
        Default 0.5.
    bin_deg : tuple of float, optional
        (phi1, phi2) pixel size, deg. Default (0.25, 0.1).
    p_cols : sequence of str, optional
        Columns summed into p.
    extra_tracks : sequence of tuple, optional
        ``(callable, linestyle)`` pairs of further tracks to draw.

    Returns
    -------
    matplotlib.figure.Figure
    """
    d = _arrays(members, p_cols)
    bx = np.arange(phi1_lim[0], phi1_lim[1] + 1e-6, bin_deg[0])
    by = np.arange(phi2_lim[0], phi2_lim[1] + 1e-6, bin_deg[1])
    area = bin_deg[0] * bin_deg[1]
    bright = d["g"] < mag_split
    panels = [
        ("p", d["p"] > p_cut, f"stars with p > {p_cut} (all magnitudes)"),
        ("sum", bright, rf"$\sum p$, $g_0 < {mag_split}$"),
        ("sum", ~bright, rf"$\sum p$, $g_0 > {mag_split}$"),
    ]
    fig, axes = plt.subplots(len(panels), 1, figsize=(12, 2.6 * len(panels)), sharex=True,
                             constrained_layout=True)
    x = np.linspace(*phi1_lim, 300)
    for ax, (kind, m, title) in zip(axes, panels):
        if kind == "p":
            ax.scatter(d["phi1"][m], d["phi2"][m], c=d["p"][m], s=3, cmap="gray_r", vmin=p_cut, vmax=1)
            ax.text(0.01, 0.92, f"{m.sum()} stars", transform=ax.transAxes, fontsize=8)
        else:
            H, _, _ = np.histogram2d(d["phi1"][m], d["phi2"][m], [bx, by], weights=d["p"][m])
            im = ax.pcolormesh(bx, by, H.T / area, cmap="Greys", shading="flat",
                               vmax=np.percentile(H[H > 0] / area, 99.5) if (H > 0).any() else None)
            fig.colorbar(im, ax=ax, label=r"$\sum p$ deg$^{-2}$", pad=0.01)
            ax.text(0.01, 0.92, rf"$\sum p$ = {d['p'][m].sum():.0f}", transform=ax.transAxes, fontsize=8)
        ax.plot(x, track_phi2(x), color="C1", lw=0.6, ls="--")
        for fn, ls in extra_tracks:
            ax.plot(x, fn(x), color="C1", lw=0.6, ls=ls)
        ax.set_ylim(*phi2_lim); ax.set_xlim(*phi1_lim)
        ax.set_ylabel(r"$\phi_2$"); ax.set_title(title, fontsize=10)
    axes[-1].set_xlabel(r"$\phi_1$")
    return fig


def plot_sum_p_cmd(members, *, p_cut=0.5, p_cols=("p_stream", "p_offtrack"),
                   color_range=(-0.3, 1.2), mag_range=None, bins=(0.02, 0.1), isochrone=None):
    """CMD of the p > p_cut stars next to the p-weighted Hess diagram of all stars.

    Parameters
    ----------
    members : astropy.table.Table
        Members table.
    p_cut : float, optional
        Default 0.5.
    p_cols : sequence of str, optional
        Columns summed into p.
    color_range : tuple of float, optional
        Default (-0.3, 1.2).
    mag_range : tuple of float, optional
        Default: the data range.
    bins : tuple of float, optional
        (colour, magnitude) bin sizes. Default (0.02, 0.1).
    isochrone : tuple of array_like, optional
        ``(color, mag)`` of an isochrone to draw.

    Returns
    -------
    matplotlib.figure.Figure
    """
    d = _arrays(members, p_cols)
    c = d["g"] - d["r"]
    if mag_range is None:
        mag_range = (np.floor(np.nanmin(d["g"])), np.ceil(np.nanmax(d["g"])))
    bx = np.arange(color_range[0], color_range[1] + 1e-6, bins[0])
    by = np.arange(mag_range[0], mag_range[1] + 1e-6, bins[1])
    fig, axes = plt.subplots(1, 2, figsize=(10, 6), sharey=True, constrained_layout=True)
    m = d["p"] > p_cut
    axes[0].scatter(c[m], d["g"][m], c=d["p"][m], s=3, cmap="gray_r", vmin=p_cut, vmax=1)
    axes[0].set_title(f"p > {p_cut}: {m.sum()} stars", fontsize=10)
    H, _, _ = np.histogram2d(c, d["g"], [bx, by], weights=d["p"])
    im = axes[1].pcolormesh(bx, by, H.T, cmap="Greys", shading="flat",
                            vmax=np.percentile(H[H > 0], 99.5) if (H > 0).any() else None)
    fig.colorbar(im, ax=axes[1], label=r"$\sum p$ per bin")
    axes[1].set_title(rf"all stars weighted by p: $\sum p$ = {d['p'].sum():.0f}", fontsize=10)
    for ax in axes:
        if isochrone is not None:
            ax.plot(*isochrone, color="C1", lw=0.8, alpha=0.8)
        ax.set_xlim(*color_range); ax.set_xlabel(COLOR_LABEL)
    axes[0].set_ylim(mag_range[1], mag_range[0]); axes[0].set_ylabel(MAG_LABEL)
    return fig


def plot_sum_p_linear_density(members, phi1_lim, *, mag_split=21.0, p_cut=0.5, bin_deg=1.0,
                              p_cols=("p_stream", "p_offtrack"), ax=None, vlines=()):
    """Linear density from summed p (bright, faint, all) and from the p > cut count.

    Parameters
    ----------
    members : astropy.table.Table
        Members table.
    phi1_lim : tuple of float
        phi1 range.
    mag_split : float, optional
        Bright/faint split in g0. Default 21.
    p_cut : float, optional
        Default 0.5.
    bin_deg : float, optional
        Bin width, deg. Default 1.
    p_cols : sequence of str, optional
        Columns summed into p.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on.
    vlines : sequence of float, optional
        phi1 positions to mark.

    Returns
    -------
    matplotlib.axes.Axes
    """
    d = _arrays(members, p_cols)
    edges = np.arange(phi1_lim[0], phi1_lim[1] + 1e-6, bin_deg)
    ctr = 0.5 * (edges[1:] + edges[:-1])
    if ax is None:
        _, ax = plt.subplots(figsize=(12, 3.8), constrained_layout=True)
    bright = d["g"] < mag_split
    for m, col, lab in ((np.ones_like(bright), "k", r"$\sum p$, all"),
                        (bright, "C0", rf"$\sum p$, $g_0 < {mag_split}$"),
                        (~bright, "C3", rf"$\sum p$, $g_0 > {mag_split}$")):
        n = np.histogram(d["phi1"][m], edges, weights=d["p"][m])[0]
        ax.step(ctr, n / bin_deg, where="mid", color=col, lw=1.5, label=lab)
    n = np.histogram(d["phi1"][d["p"] > p_cut], edges)[0]
    ax.step(ctr, n / bin_deg, where="mid", color="0.5", ls="--", lw=1, label=f"N(p > {p_cut}), all")
    for v in vlines:
        ax.axvline(v, color="0.6", ls=":")
    ax.set_xlabel(r"$\phi_1$ [deg]"); ax.set_ylabel("stars / deg"); ax.legend(fontsize=8, ncol=2)
    return ax


def plot_all(members, track_phi2, phi1_lim, phi2_lim, *, out_dir=None, prefix="sum_p",
             mag_split=21.0, p_cut=0.5, on_half_width=0.4, sidebands=((1.8, 3.5),),
             extra_tracks=(), isochrone=None, vlines=(), label=""):
    """Make all the summed-p figures.

    Parameters
    ----------
    members : astropy.table.Table
        Members table.
    track_phi2 : callable
        phi1 -> phi2 of the reference track.
    phi1_lim, phi2_lim : tuple of float
        Region.
    out_dir : str or path-like, optional
        If given, saves ``<prefix>_{vs_mag,sky,cmd,linear_density}.png`` there.
    prefix : str, optional
        Default ``"sum_p"``.
    mag_split, p_cut, on_half_width, sidebands, extra_tracks, isochrone, vlines
        Passed to the individual plots.
    label : str, optional
        Figure title.

    Returns
    -------
    dict
        The figures (``"vs_mag"``, ``"sky"``, ``"cmd"``, ``"linear_density"``)
        and ``"stats"`` from `on_track_vs_sideband`.
    """
    out = {}
    stats = on_track_vs_sideband(members, track_phi2, phi1_lim, phi2_lim, on_half_width=on_half_width,
                                 sidebands=sidebands, p_cut=p_cut)
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.2), constrained_layout=True)
    plot_sum_p_vs_mag(stats, ax=axes[0])
    plot_p_vs_mag(members, ax=axes[1], p_cut=p_cut)
    if label:
        fig.suptitle(label)
    out["vs_mag"] = fig
    out["sky"] = plot_sum_p_sky(members, track_phi2, phi1_lim, phi2_lim, mag_split=mag_split,
                                p_cut=p_cut, extra_tracks=extra_tracks)
    out["cmd"] = plot_sum_p_cmd(members, p_cut=p_cut, isochrone=isochrone)
    fig, ax = plt.subplots(figsize=(12, 3.8), constrained_layout=True)
    plot_sum_p_linear_density(members, phi1_lim, mag_split=mag_split, p_cut=p_cut, ax=ax, vlines=vlines)
    out["linear_density"] = fig
    if label:
        for k in ("sky", "cmd", "linear_density"):
            out[k].suptitle(label)
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        for k, f in out.items():
            f.savefig(out_dir / f"{prefix}_{k}.png", dpi=120)
    out["stats"] = stats
    return out
