"""Selection function of a Gaia-PM sample (stream_data), measured against the deeper
photometric survey as the complete reference sample (Kiyan, 2026-12-06).

stream_data needs a Gaia proper motion, so its faint edge is Gaia's. Taking the
photometric survey (DES / DELVE / DR10 / PS1) as complete over that magnitude
range, the selection function is the fraction of survey stars that have a Gaia
PM, as a function of the survey's dereddened g:

    S(g, phi1) = N(has Gaia PM | g, phi1) / N(all | g, phi1),

measured on the stars inside the stream's region and hard CMD cut (so they have
stream-like colours, which fixes the g - G relation), in phi1 bins. No logistic
shape or G-band limit is assumed. It replaces the old percentile proxy (a 0.15
mag logistic at the 98th percentile of stream_data's g), which put the limit
~0.1 mag too deep and missed the gradual fall-off of Gaia's completeness.

TabulatedSelectionFunction has the interface IsochroneCMD and the contamination
CMD term use (phi1_nodes, phi2_nodes, log_S(mag, phi1, phi2)); S does not
depend on phi2 (phi2_nodes only set the Z quadrature grid).
"""
from __future__ import annotations

import jax.numpy as jnp
import numpy as np


class TabulatedSelectionFunction:
    """S(mag, phi1) tabulated on `mag_grid` at `phi1_nodes` (one row each), linear
    in phi1 between rows and flat outside; phi2-independent."""

    def __init__(self, phi1_nodes, phi2_nodes, mag_grid, table, floor=1e-6, info=None):
        self.phi1_nodes = jnp.asarray(phi1_nodes, dtype=float)
        self.phi2_nodes = jnp.asarray(phi2_nodes, dtype=float)
        self.mag_grid = jnp.asarray(mag_grid, dtype=float)
        self.table = jnp.clip(jnp.asarray(table, dtype=float), floor, 1.0)
        self.info = {} if info is None else info

    def log_S(self, mag, phi1, phi2=None):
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
    """TabulatedSelectionFunction S(g, phi1) = fraction of reference (survey) stars
    with a Gaia PM. mag, has_pm, phi1: the reference sample (survey stars inside the
    region and the hard CMD cut, before any PM cut). phi1 bins with fewer than
    `min_row_stars` reference stars use the curve of the whole sample."""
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
    """Data (points, if the reference sample is given) and the tabulated rows (lines)."""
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
