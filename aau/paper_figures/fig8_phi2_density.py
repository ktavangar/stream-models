"""Figure 8 (fig:phi2_density): model density (stream + off-track, cache/model_base.npz)
against phi2 - phi2_track in the spur region, with the histogram of high-probability
members (p_stream + p_offtrack > 0.5) in the same phi1 range. Both are in stars per bin:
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
    mem = (d["ps"] + d["po"] > ps.P) & (x > LO) & (x < HI)
    bins = np.arange(-2.0, 2.5 + 1e-9, BW)

    fig, ax = plt.subplots(figsize=(ps.COL, 2.4))
    ax.hist(dy[mem], bins, histtype="stepfilled", color="#E41A1C", alpha=0.35, lw=0)
    ax.hist(dy[mem], bins, histtype="step", color="#E41A1C", lw=0.9,
            label=rf"members, $p>{ps.P}$ ({mem.sum()})")
    ax.plot(grid, prof * BW, color="k", lw=1.1, label="model")
    ax.set_xlim(bins[0], bins[-1])
    ax.set_ylim(0, None)
    ax.set_xlabel(ps.DPHI2)
    ax.set_ylabel(rf"stars / {BW:g} deg")
    ax.text(0.03, 0.95, rf"${LO:g}^\circ<\phi_1<{HI:g}^\circ$", transform=ax.transAxes, ha="left", va="top", fontsize=7.5)
    ax.legend(loc="upper right")
    print(f"fig8: phi1 {LO}-{HI}, {len(cols)} model columns; model integral {np.trapezoid(prof, grid):.1f} stars "
          f"(within -2..2.5), members {mem.sum()}")
    ps.save(fig, "fig8_phi2_density")


if __name__ == "__main__":
    main()
