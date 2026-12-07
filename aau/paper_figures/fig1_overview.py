"""Figure 1: overview of AAU in Gaia DR4 + DES. (a) Stage 4 members (stream p_stream > 0.5,
off-track p_offtrack > 0.5) over the PM-selected field, with the spur (phi1 ~ +5.5) and the
kink (phi1 ~ -11) marked; (b) the model sky density, stream + off-track components, of the
same run (cache/model_base.npz)."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm

import paper_style as ps

YLIM = (-2.3, 3.2)


def mark(ax, x0, y0, text, dx=0, dy=0.6, color="k"):
    ax.annotate(text, xy=(x0, y0 + 0.3), xytext=(x0 + dx, y0 + dy + 0.3), ha="center", va="bottom", fontsize=7.5,
                color=color, arrowprops=dict(arrowstyle="-|>", lw=0.6, color=color, shrinkA=1, shrinkB=1,
                                             mutation_scale=6))


def main():
    ps.setup()
    d = ps.load_full_run()
    M = ps.load_model("base")
    x, y = d["x"], d["y"]
    sm, om = d["ps"] > ps.P, d["po"] > ps.P
    lims = (-23.0, 11.0)

    fig, axes = plt.subplots(2, 1, figsize=(ps.PAGE, 3.2), sharex=True)
    ax = axes[0]
    f = d["pm_sel"] & ~sm & ~om
    ax.scatter(x[f], y[f], s=0.8, c=ps.FIELD, lw=0, rasterized=True, alpha=0.7, label="PM-selected field")
    ax.scatter(x[sm], y[sm], s=2.2, c=ps.STREAM, lw=0, rasterized=True,
               label=rf"stream ($p_{{\rm stream}}>{ps.P}$; {sm.sum():,})")
    ax.scatter(x[om], y[om], s=5, c=ps.SPUR, lw=0, marker="D", rasterized=True,
               label=rf"off-track ($p_{{\rm off}}>{ps.P}$; {om.sum()})")
    xs = M["track_phi1"]
    ax.set_ylabel(ps.PHI2)
    ax.legend(loc="lower right", markerscale=2.5, ncol=3, columnspacing=1.0, handletextpad=0.2)
    ps.panel_label(ax, "a")

    ax = axes[1]
    e1, e2 = M["phi1_edges"], M["phi2_edges"]
    D = M["dens_stream"] + M["dens_offtrack"]
    vmax = np.percentile(D[D > 0], 99.7)
    im = ax.pcolormesh(e1, e2, D, cmap="Greys", norm=PowerNorm(0.5, vmin=0, vmax=vmax), rasterized=True)
    # off-track density alone as contours
    Do = M["dens_offtrack"]
    c1, c2 = 0.5 * (e1[1:] + e1[:-1]), 0.5 * (e2[1:] + e2[:-1])
    ax.contour(c1, c2, Do, levels=[0.25 * Do.max(), 0.6 * Do.max()], colors=ps.SPUR, linewidths=0.6)
    ax.plot(xs, M["track_phi2_med"], color=ps.STREAM, lw=0.5, ls="--", label="stream track")
    cb = fig.colorbar(im, cax=ax.inset_axes([1.008, 0.0, 0.012, 1.0]))
    cb.set_label(r"stars deg$^{-2}$", fontsize=8)
    cb.ax.tick_params(labelsize=7, which="both", direction="in")
    cb.ax.minorticks_off()
    ax.plot([], [], color=ps.SPUR, lw=0.6, label="off-track component")
    ax.legend(loc="lower right", ncol=2)
    ax.set_ylabel(ps.PHI2)
    ax.set_xlabel(ps.PHI1)
    ps.panel_label(ax, "b")

    for ax in axes:
        ax.set_xlim(*lims)
        ax.set_ylim(*YLIM)
    sp = np.median(y[d["spur_mem"]]), np.median(x[d["spur_mem"]])
    for ax in axes:
        mark(ax, sp[1], sp[0], "spur", color=ps.SPUR if ax is axes[0] else "k")
        k = om & (x > -13.5) & (x < -9.5)
        mark(ax, np.median(x[k]), np.median(y[k]), "kink", color=ps.SPUR if ax is axes[0] else "k")
    print(f"fig1: {sm.sum()} stream, {om.sum()} off-track members; spur median (phi1, phi2) = ({sp[1]:.2f}, {sp[0]:.2f}); "
          f"kink off-track members {k.sum()} at ({np.median(x[k]):.2f}, {np.median(y[k]):.2f})")
    ps.save(fig, "fig1_overview")


if __name__ == "__main__":
    main()
