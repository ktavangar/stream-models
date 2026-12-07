"""Figure 11: as figure 7, but the bottom panel is the membership-weighted star count,
Sigma(p_stream + p_offtrack) per 0.2 x 0.1 deg pixel over all stars (members_full.fits)."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm

import paper_style as ps

XLIM, YLIM = (-23.0, 11.0), (-2.3, 3.2)


def main():
    ps.setup()
    d = ps.load_full_run()
    M = ps.load_model("base")
    x, y = d["x"], d["y"]
    ptot = d["ps"] + d["po"]
    mem = ptot > ps.P

    fig, axes = plt.subplots(2, 1, figsize=(ps.PAGE, 3.0), sharex=True)
    ax = axes[0]
    e1, e2 = M["phi1_edges"], M["phi2_edges"]
    D = M["dens_stream"] + M["dens_offtrack"]
    im = ax.pcolormesh(e1, e2, D, cmap="Greys", norm=PowerNorm(0.5, vmin=0, vmax=np.percentile(D[D > 0], 99.7)),
                       rasterized=True)
    cb = fig.colorbar(im, cax=ax.inset_axes([1.008, 0.0, 0.012, 1.0]))
    cb.set_label(r"stars deg$^{-2}$", fontsize=8)
    cb.ax.tick_params(labelsize=7, which="both", direction="in")
    cb.ax.minorticks_off()
    sp1, sp2 = float(M["spur_phi1c"]), float(M["spur_phi2c"])
    ax.annotate("spur", xy=(sp1, sp2 + 0.25), xytext=(sp1, sp2 + 1.05), ha="center", va="bottom", fontsize=7.5,
                arrowprops=dict(arrowstyle="-|>", lw=0.6, color="k", shrinkA=1, shrinkB=1, mutation_scale=6))
    ax.set_ylabel(ps.PHI2)
    ps.panel_label(ax, "a")

    ax = axes[1]
    b1, b2 = np.arange(XLIM[0], XLIM[1] + 1e-9, 0.2), np.arange(YLIM[0], YLIM[1] + 1e-9, 0.1)
    H, _, _ = np.histogram2d(x, y, bins=(b1, b2), weights=ptot)
    H = H.T
    im2 = ax.pcolormesh(b1, b2, H, cmap="Greys", norm=PowerNorm(0.5, vmin=0, vmax=np.percentile(H[H > 0], 99.7)),
                        rasterized=True)
    cb2 = fig.colorbar(im2, cax=ax.inset_axes([1.008, 0.0, 0.012, 1.0]))
    cb2.set_label(r"$\Sigma(p_{\rm stream}+p_{\rm off})$ / pixel", fontsize=6.5)
    cb2.ax.tick_params(labelsize=7, which="both", direction="in")
    cb2.ax.minorticks_off()
    ax.set_ylabel(ps.PHI2)
    ax.set_xlabel(ps.PHI1)
    ps.panel_label(ax, "b")
    for a in axes:
        a.set_xlim(*XLIM)
        a.set_ylim(*YLIM)
    print(f"fig11: total Sigma(p) in panel {H.sum():.0f}; p_stream+p_off>{ps.P}: {mem.sum()} stars; p_stream>{ps.P}: {(d['ps'] > ps.P).sum()}, "
          f"p_off>{ps.P}: {(d['po'] > ps.P).sum()}, either: {((d['ps'] > ps.P) | (d['po'] > ps.P)).sum()}; "
          f"sum of p_stream+p_off over all stars {ptot.sum():.0f}; spur centre ({sp1:.2f}, {sp2:.2f})")
    ps.save(fig, "fig11_aau_on_sky_sump")


if __name__ == "__main__":
    main()
