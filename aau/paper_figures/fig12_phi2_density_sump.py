"""Figure 12: as figure 8, but the red histogram is the membership-weighted count
Sigma(p_stream + p_offtrack) of all stars in the same phi1 range (no threshold). Both are in stars per bin:
the model density is integrated over the phi1 window and multiplied by the bin width."""
import numpy as np
import matplotlib.pyplot as plt

import paper_style as ps

LO, HI = ps.SPUR_BOX[:2]
BW = 0.1


def main():
    ps.setup()
    d = ps.load_full_run()
    M = ps.load_model("base")
    e1, e2 = M["phi1_edges"], M["phi2_edges"]
    c1, c2 = 0.5 * (e1[1:] + e1[:-1]), 0.5 * (e2[1:] + e2[:-1])
    D = M["dens_stream"] + M["dens_offtrack"]
    trk = np.interp(c1, M["track_phi1"], M["track_phi2_med"])
    grid = np.arange(-2.0, 2.5 + 1e-9, 0.01)
    cols = np.where((c1 > LO) & (c1 < HI))[0]
    prof = sum(np.interp(grid, c2 - trk[j], D[:, j], left=0, right=0) for j in cols) * np.diff(e1)[0]  # stars / deg

    x, dy = d["x"], d["dy"]
    win = (x > LO) & (x < HI)
    w = (d["ps"] + d["po"])[win]
    bins = np.arange(-2.0, 2.5 + 1e-9, BW)

    fig, ax = plt.subplots(figsize=(ps.COL, 2.4))
    ax.hist(dy[win], bins, weights=w, histtype="stepfilled", color="#E41A1C", alpha=0.35, lw=0)
    ax.hist(dy[win], bins, weights=w, histtype="step", color="#E41A1C", lw=0.9,
            label=rf"$\Sigma(p_{{\rm stream}}+p_{{\rm off}})$ ({w.sum():.0f})")
    ax.plot(grid, prof * BW, color="k", lw=1.1, label="model")
    ax.set_xlim(bins[0], bins[-1])
    ax.set_ylim(0, None)
    ax.set_xlabel(ps.DPHI2)
    ax.set_ylabel(rf"stars or $\Sigma p$ / {BW:g} deg")
    ax.text(0.03, 0.95, rf"${LO:g}^\circ<\phi_1<{HI:g}^\circ$", transform=ax.transAxes, ha="left", va="top", fontsize=7.5)
    ax.legend(loc="upper right")
    print(f"fig12: phi1 {LO}-{HI}, {len(cols)} model columns; model integral {np.trapezoid(prof, grid):.1f} stars "
          f"(within -2..2.5), Sigma p {w.sum():.1f}; in plotted range {w[(dy[win] > bins[0]) & (dy[win] < bins[-1])].sum():.1f}")
    ps.save(fig, "fig12_phi2_density_sump")


if __name__ == "__main__":
    main()
