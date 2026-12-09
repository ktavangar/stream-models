"""Figure 7 (fig:aau_on-sky), Kiyan 2026-12-06: three panels.
(a) model sky density of AAU (stream + off-track components, cache model_base.npz);
(b) every star with total membership p_stream + p_offtrack >= P_MIN, coloured by that probability
    (no hard cut; colour bar P_MIN-1), highest probabilities drawn on top;
(c) right, full height: the former fig:cmd (fig10_cmd_absmag): (g-r)_0 vs M_g = g_0 - DM(phi1) of the
    on-stream members (p_stream > 0.5, 4.5 < phi1 < 6.8 (ps.PHI1_WIN); small black circles) and the spur members
    (larger blue diamonds), with the shifted isochrone in grey."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm, Normalize, LinearSegmentedColormap

import paper_style as ps
import aau_config as cfg

XLIM, YLIM = (-23.0, 11.0), (-4, 3.5)
P_MIN = 0.25
BROAD_PHI1 = (-1.0, 4.0)  # panel (a): phi1 range where the stream broadens (arrow at its centre)
# magma_r without its near-white end, so p = 0.25 stars stay visible on white
PCMAP = "gray_r"#LinearSegmentedColormap.from_list("magma_r_cut", plt.get_cmap("magma_r")(np.linspace(0.18, 1.0, 256)))


def cmd_panel(ax, d):
    iso, shift, sel = ps.isochrone_and_shift(d["ds"])
    Mg_iso = np.asarray(iso["abs_mag1"], float)
    col_iso = Mg_iso - np.asarray(iso["abs_mag2"], float)
    Mg = d["g"] - (sel.distmod(d["x"], iso) + shift[1])
    gr = d["gr"]
    st, sp = d["str_mem"], d["spur_mem"]
    ax.plot(col_iso + shift[0], Mg_iso, color="0.55", lw=0.9, zorder=1, label="isochrone")
    ax.scatter(gr[st & d['has']], Mg[st & d['has']], s=8, c=ps.STREAM, lw=0, rasterized=True, 
               zorder=2, label=f"stream ({(st&d['has']).sum()})")
    ax.scatter(gr[sp & d['has']], Mg[sp & d['has']], s=16, c=ps.SPUR, marker="D", lw=0.3, edgecolors="w", zorder=3,
               label=f"spur ({(sp&d['has']).sum()})")
    if sp.any():
        b = np.where(sp)[0][np.argmin(d["g"][sp])]
        # if not d["has"][b]:
        #     ax.annotate(r"no Gaia match", xy=(gr[b], Mg[b]), xytext=(gr[b] - 0.32, Mg[b] + 0.15), fontsize=6.5,
        #                 ha="left", va="center", arrowprops=dict(arrowstyle="-", lw=0.5, color="0.3", shrinkB=3))
    ax.set_xlim(-0.25, 0.95)
    ax.set_ylim(5, -0.9)
    ax.set_xlabel(r"$(g-r)_0$")
    ax.set_ylabel(r"$M_g$")
    ax.legend(loc="lower right", handletextpad=0.2)
    return st.sum(), sp.sum(), shift


def main():
    ps.setup()
    d = ps.load_full_run()
    M = ps.load_model("base")
    x, y = d["x"], d["y"]
    ptot = np.clip(d["ps"] + d["po"], 0, 1)

    fig = plt.figure(figsize=(ps.PAGE, 3.3))
    gs = fig.add_gridspec(2, 2, width_ratios=[3.15, 1])
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[1, 0], sharex=ax_a, sharey=ax_a)
    ax_c = fig.add_subplot(gs[:, 1])

    # (a) model density
    e1, e2 = M["phi1_edges"], M["phi2_edges"]
    D = M["dens_stream"] + M["dens_offtrack"]
    im = ax_a.pcolormesh(e1, e2, D, cmap="Greys", norm=PowerNorm(0.66, vmin=0, vmax=np.percentile(D[D > 0], 99.7)),
                         rasterized=True)
    cb = fig.colorbar(im, ax=ax_a, pad=0.01, aspect=12)
    cb.set_label(r"stars deg$^{-2}$", fontsize=8)
    cb.ax.tick_params(labelsize=7, which="both", direction="in")
    cb.ax.minorticks_off()
    sp1, sp2 = float(M["spur_phi1c"]), float(M["spur_phi2c"])
    ax_a.annotate("spur", xy=(sp1, sp2 + 0.25), xytext=(sp1, sp2 + 1.05), ha="center", va="bottom", fontsize=7.5,
                  arrowprops=dict(arrowstyle="-|>", lw=0.6, color="k", shrinkA=1, shrinkB=1, mutation_scale=6))
    kp1, kp2 = float(M["kink_phi1c"]), float(M["kink_phi2c"])
    ax_a.annotate("kink", xy=(kp1, kp2 + 0.25), xytext=(kp1, kp2 + 1.05), ha="center", va="bottom", fontsize=7.5,
                  arrowprops=dict(arrowstyle="-|>", lw=0.6, color="k", shrinkA=1, shrinkB=1, mutation_scale=6))
    # the broadening: arrow at the centre of BROAD_PHI1, onto the upper edge of the stream there
    b1 = 0.5 * sum(BROAD_PHI1)
    b2 = float(cfg.track_value(b1, "phi2"))
    ax_a.annotate("broadening", xy=(b1, b2 + 0.55), xytext=(b1, b2 + 1.35), ha="center", va="bottom", fontsize=7.5,
                  arrowprops=dict(arrowstyle="-|>", lw=0.6, color="k", shrinkA=1, shrinkB=1, mutation_scale=6))
    ax_a.set_ylabel(ps.PHI2)
    ax_a.tick_params(labelbottom=False)
    ps.panel_label(ax_a, "a")

    # (b) membership probability, no hard cut
    m = (ptot >= P_MIN) & d['has']
    o = np.argsort(ptot[m])
    sc = ax_b.scatter(x[m][o], y[m][o], c=ptot[m][o], s=2.5, lw=0, cmap=PCMAP, norm=Normalize(P_MIN, 1.0),
                      rasterized=True)
    cb = fig.colorbar(sc, ax=ax_b, pad=0.01, aspect=12, ticks=[0.25, 0.5, 0.75, 1.0])
    cb.set_label(r"$p_{\rm stream}+p_{\rm off}$", fontsize=8)
    cb.ax.tick_params(labelsize=7, which="both", direction="in")
    cb.ax.minorticks_off()
    ax_b.set_ylabel(ps.PHI2)
    ax_b.set_xlabel(ps.PHI1)
    ps.panel_label(ax_b, "b")
    ax_a.set_xlim(*XLIM)
    ax_a.set_ylim(*YLIM)

    # (c) colour-absolute magnitude diagram
    n_st, n_sp, shift = cmd_panel(ax_c, d)
    ps.panel_label(ax_c, "c", x=0.05)

    print(f"fig7: panel (b) {m.sum()} stars with p_stream+p_off >= {P_MIN} ({(ptot > 0.5).sum()} above 0.5); "
          f"sum of p_stream+p_off over all stars {ptot.sum():.0f}; spur centre ({sp1:.2f}, {sp2:.2f}); "
          f"panel (c) stream {n_st}, spur {n_sp}, CMD shift {shift}")
    ps.save(fig, "fig7_aau_on_sky")


if __name__ == "__main__":
    main()
