"""Selection function of a Gaia-PM sample, measured against the photometric survey.

stream_data needs a Gaia proper motion, so its faint edge is Gaia's. Taking the
deeper photometric survey (DES / DELVE / DR10 / PS1) as complete over that
magnitude range, the selection function is the fraction of survey stars that
have a Gaia PM, as a function of the survey's dereddened g (Kiyan, 2026-12-06)::

    S(g, phi1) = N(has Gaia PM | g, phi1) / N(all | g, phi1)

It is measured in phi1 bins, on the stars inside the stream's region and hard
CMD cut (so they have stream-like colours, which fixes the g - G relation). No
logistic shape or G-band limit is assumed. It replaces the old percentile proxy
(a 0.15 mag logistic at the 98th percentile of stream_data's g), which put the
limit ~0.1 mag too deep and missed the gradual fall-off of Gaia's completeness.

`TabulatedSelectionFunction` has the interface that ``IsochroneCMD`` and the
contamination CMD term use (``phi1_nodes``, ``phi2_nodes``,
``log_S(mag, phi1, phi2)``). S does not depend on phi2; ``phi2_nodes`` only set
the quadrature grid of the normalization.
"""
from __future__ import annotations

import jax.numpy as jnp
import numpy as np


class TabulatedSelectionFunction:
    """Selection function S(mag, phi1) tabulated on a magnitude grid at phi1 nodes.

    One row per phi1 node, linear in magnitude along each row, linear in phi1
    between rows and flat outside the node range. Independent of phi2.

    Parameters
    ----------
    phi1_nodes : array_like
        Sorted phi1 positions of the rows.
    phi2_nodes : array_like
        phi2 positions used only for the normalization quadrature.
    mag_grid : array_like
        Magnitude grid of each row.
    table : array_like
        S values, shape ``(len(phi1_nodes), len(mag_grid))``; clipped to
        ``[floor, 1]``.
    floor : float, optional
        Smallest S, so ``log_S`` stays finite. Default 1e-6.
    info : dict, optional
        Diagnostics stored with the table (see
        `gaia_completeness_selection_function`).
    """

    def __init__(self, phi1_nodes, phi2_nodes, mag_grid, table, floor=1e-6, info=None):
        self.phi1_nodes = jnp.asarray(phi1_nodes, dtype=float)
        self.phi2_nodes = jnp.asarray(phi2_nodes, dtype=float)
        self.mag_grid = jnp.asarray(mag_grid, dtype=float)
        self.table = jnp.clip(jnp.asarray(table, dtype=float), floor, 1.0)
        self.info = {} if info is None else info

    def log_S(self, mag, phi1, phi2=None):
        """Log of the selection function.

        Parameters
        ----------
        mag : array_like
            Magnitudes.
        phi1 : array_like
            phi1 values, broadcast against ``mag``.
        phi2 : array_like, optional
            Ignored (S is independent of phi2).

        Returns
        -------
        jax.Array
            ``log S(mag, phi1)`` with the broadcast shape.
        """
        mag = jnp.asarray(mag, dtype=float)
        phi1 = jnp.asarray(phi1, dtype=float)
        shape = jnp.broadcast_shapes(mag.shape, phi1.shape)
        mag = jnp.broadcast_to(mag, shape)
        rows = jnp.stack([jnp.interp(mag, self.mag_grid, r) for r in self.table])  # (n1, *shape)
        if len(self.phi1_nodes) == 1:
            return jnp.log(rows[0])
        x = jnp.clip(jnp.broadcast_to(phi1, shape), self.phi1_nodes[0], self.phi1_nodes[-1])
        i = jnp.clip(jnp.searchsorted(self.phi1_nodes, x, side="right") - 1, 0, len(self.phi1_nodes) - 2)
        t = (x - self.phi1_nodes[i]) / (self.phi1_nodes[i + 1] - self.phi1_nodes[i])
        lo = jnp.take_along_axis(rows, i[None], axis=0)[0]
        hi = jnp.take_along_axis(rows, (i + 1)[None], axis=0)[0]
        return jnp.log((1 - t) * lo + t * hi)


def _completeness_row(g, hp, gb, smooth, min_stars, bright_complete):
    gc = 0.5 * (gb[1:] + gb[:-1])
    na, _ = np.histogram(g, gb)
    npm, _ = np.histogram(g[hp], gb)
    if smooth:
        ker = np.ones(2 * smooth + 1)
        na = np.convolve(na, ker, mode="same")
        npm = np.convolve(npm, ker, mode="same")
    ok = na >= min_stars
    if ok.sum() < 3:
        return None
    f = np.interp(gc, gc[ok], npm[ok] / na[ok])  # fills gaps; flat beyond the measured range
    if hp.any():
        f[gc > g[hp].max() + 0.2] = 0.0  # no Gaia PMs fainter than this
    # Gaia is complete for these stars at g < bright_complete; the few bright survey
    # stars in the cut are dominated by saturated or blended photometry, so use the
    # plateau just fainter than that
    plateau = (gc >= bright_complete) & (gc < bright_complete + 1.0)
    if plateau.any():
        f[gc < bright_complete] = np.median(f[plateau])
    return f


def gaia_completeness_selection_function(mag, has_pm, phi1, phi1_lim, phi2_lim, phi1_bin=6.0, dmag=0.1,
                                         mag_range=(14.0, 24.5), smooth=1, min_stars=50, min_row_stars=2000,
                                         bright_complete=18.5, verbose=True):
    """Measure S(g, phi1), the fraction of reference (survey) stars with a Gaia PM.

    Parameters
    ----------
    mag : array_like
        Dereddened survey magnitude of the reference stars: survey stars inside
        the region and the hard CMD cut, before any PM cut.
    has_pm : array_like of bool
        Whether each reference star has a Gaia proper motion.
    phi1 : array_like
        phi1 of each reference star.
    phi1_lim, phi2_lim : tuple of float
        Region limits.
    phi1_bin : float, optional
        Width of the phi1 bins (one table row each). Default 6 deg.
    dmag : float, optional
        Magnitude bin width. Default 0.1.
    mag_range : tuple of float, optional
        Magnitude range of the table. Default (14, 24.5).
    smooth : int, optional
        Half width (in bins) of a boxcar applied to both histograms. Default 1.
    min_stars : int, optional
        Magnitude bins with fewer reference stars are interpolated over.
        Default 50.
    min_row_stars : int, optional
        phi1 bins with fewer reference stars use the curve of the whole sample.
        Default 2000.
    bright_complete : float, optional
        Brighter than this, S is set to the median over the next magnitude
        (the few bright survey stars are dominated by saturated or blended
        photometry). Default 18.5.
    verbose : bool, optional
        Print a summary. Default True.

    Returns
    -------
    TabulatedSelectionFunction
        With ``info`` holding the phi1 edges, star counts, the magnitude where
        S = 0.5 in each row (``g50``), the number of fallback rows and the table.
    """
    mag = np.asarray(mag, float)
    has_pm = np.asarray(has_pm, bool)
    phi1 = np.asarray(phi1, float)
    good = np.isfinite(mag)
    mag, has_pm, phi1 = mag[good], has_pm[good], phi1[good]
    gb = np.arange(mag_range[0], mag_range[1] + 1e-6, dmag)
    gc = 0.5 * (gb[1:] + gb[:-1])
    n_bins = max(1, int(round((phi1_lim[1] - phi1_lim[0]) / phi1_bin)))
    edges = np.linspace(phi1_lim[0], phi1_lim[1], n_bins + 1)
    all_row = _completeness_row(mag, has_pm, gb, smooth, min_stars, bright_complete)
    rows, n_fallback = [], 0
    for i in range(n_bins):
        k = (phi1 >= edges[i]) & (phi1 < edges[i + 1])
        r = _completeness_row(mag[k], has_pm[k], gb, smooth, min_stars, bright_complete) if k.sum() >= min_row_stars else None
        if r is None:
            r, n_fallback = all_row, n_fallback + 1
        rows.append(r)
    nodes = 0.5 * (edges[1:] + edges[:-1])
    p2_nodes = np.linspace(phi2_lim[0], phi2_lim[1], 4)[1:-1]
    rows = np.array(rows)
    g50 = [gc[np.argmax(r < 0.5)] for r in rows]
    info = {"phi1_edges": edges, "n_reference": int(len(mag)), "n_with_pm": int(has_pm.sum()), "g50": g50,
            "n_fallback_rows": n_fallback, "mag_grid": gc, "table": rows}
    if verbose:
        print(f"stream_data selection function (Gaia PM completeness vs the photometric survey): "
              f"{len(mag):,} reference stars ({has_pm.sum():,} with PMs), {n_bins} phi1 rows"
              f"{f' ({n_fallback} from the whole sample)' if n_fallback else ''}; S = 0.5 at g0 = "
              f"{min(g50):.2f}-{max(g50):.2f}")
    return TabulatedSelectionFunction(nodes, p2_nodes, gc, rows, info=info)


def plot_completeness(sf, mag=None, has_pm=None, phi1=None, proxy=None, ax=None, xlim=None):
    """Plot the measured completeness and the tabulated rows.

    Parameters
    ----------
    sf : TabulatedSelectionFunction
        Output of `gaia_completeness_selection_function`.
    mag, has_pm, phi1 : array_like, optional
        Reference sample; if given, the binned data are shown as points.
    proxy : object, optional
        Another selection function with ``log_S`` (e.g. the old percentile
        proxy), drawn dashed for comparison.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; a new figure is made if None.
    xlim : tuple of float, optional
        Magnitude range shown; default around the median ``g50``.

    Returns
    -------
    matplotlib.axes.Axes
        The axes.
    """
    import matplotlib.pyplot as plt
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4.5), constrained_layout=True)
    info = sf.info
    edges = info["phi1_edges"]
    gc = np.asarray(sf.mag_grid)
    cols = plt.cm.viridis(np.linspace(0, 0.9, len(edges) - 1))
    for i, col in enumerate(cols):
        lab = f"$\\phi_1$ {edges[i]:.0f} to {edges[i + 1]:.0f}"
        if mag is not None:
            k = (phi1 >= edges[i]) & (phi1 < edges[i + 1])
            bins = np.arange(gc[0] - 0.05, gc[-1] + 0.1, 0.1)
            na, _ = np.histogram(mag[k], bins)
            npm, _ = np.histogram(mag[k & has_pm], bins)
            c = 0.5 * (bins[1:] + bins[:-1])
            ax.plot(c, np.where(na > 30, npm / np.maximum(na, 1), np.nan), "o", ms=2.5, color=col)
        ax.plot(gc, np.asarray(sf.table[i]), color=col, lw=1.5, label=lab)
    if proxy is not None:
        xx = jnp.asarray(gc)
        ax.plot(gc, np.exp(np.asarray(proxy.log_S(xx, jnp.zeros_like(xx), jnp.zeros_like(xx)))), "k--", lw=1.2,
                label="old percentile proxy")
    g50 = np.median(info["g50"])
    ax.set_xlim(xlim if xlim is not None else (g50 - 2.5, g50 + 1.0))
    ax.set_xlabel(r"$g_0$ (photometric survey)")
    ax.set_ylabel("S = fraction with a Gaia PM")
    ax.legend(fontsize=7)
    ax.set_title("stream_data selection function")
    return ax
