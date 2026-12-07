"""Figure 4: DES CMD of the on-track stream members at the spur's phi1 (left) and of the spur
members (right) over the field (run_data, CMD-selected, |dphi2| > 1.5 deg) in the same phi1 window, with the isochrone used
by the pipeline (notebook-2 colour/magnitude shift, distance modulus at phi1 = 5.5)."""
import numpy as np
import matplotlib.pyplot as plt

import paper_style as ps


def main():
    ps.setup()
    d = ps.load_full_run()
    iso, shift, sel = ps.isochrone_and_shift(d["ds"])
    Mg = np.asarray(iso["abs_mag1"], float)
    col = Mg - np.asarray(iso["abs_mag2"], float)
    dm = float(sel.distmod(np.array([5.5]), iso)[0]) + shift[1]
    g, gr, has = d["g"], d["gr"], d["has"]

    fig, axes = plt.subplots(1, 2, figsize=(ps.COL, 3.0), sharey=True, sharex=True)
    fld = d["win"] & (np.abs(d["dy"]) > 1.5)  # CMD-selected field stars away from the stream, same phi1
    for ax, m, c, lab, mk, s in ((axes[0], d["str_mem"], ps.STREAM, "stream", "o", 5),
                                 (axes[1], d["spur_mem"], ps.SPUR, "spur", "D", 9)):
        ax.scatter(gr[fld], g[fld], s=0.6, c=ps.FIELD, lw=0, alpha=0.5, rasterized=True)
        ax.plot(col + shift[0], Mg + dm, color="k", lw=0.7, zorder=1)
        ax.scatter(gr[m & has], g[m & has], s=s, c=c, marker=mk, lw=0, rasterized=True, label="with Gaia PM", zorder=3)
        ax.scatter(gr[m & ~has], g[m & ~has], s=s, marker=mk, facecolors="none", edgecolors=c, lw=0.5,
                   rasterized=True, label="no PM", zorder=3)
        ax.text(0.05, 0.87, rf"{lab}" "\n" rf"$N={m.sum()}$", transform=ax.transAxes, ha="left", va="top",
                color=c, fontsize=8)
        ax.set_xlabel(r"$(g-r)_0$")
        ax.legend(loc="lower left", handletextpad=0.1, borderaxespad=0.2, fontsize=6.5)
    axes[0].set_ylabel(r"$g_0$")
    axes[0].set_xlim(-0.25, 0.95)
    axes[0].set_ylim(23.6, 16.2)
    for a, l in zip(axes, "ab"):
        ps.panel_label(a, l, x=0.05)
    print(f"fig4: stream {d['str_mem'].sum()} ({np.sum(d['str_mem'] & has)} PM), spur {d['spur_mem'].sum()} "
          f"({np.sum(d['spur_mem'] & has)} PM); CMD shift {shift}; DM(5.5)+shift {dm:.2f}")
    ps.save(fig, "fig4_cmd")


if __name__ == "__main__":
    main()
