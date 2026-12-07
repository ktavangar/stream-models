"""Figure 10 (fig:cmd): high-probability members in (g-r)_0 vs M_g = g_0 - DM(phi1), with DM the
track distance modulus (isochrone fit + the data set's magnitude offset, as in fig 4). On-stream
members (p_stream > 0.5, 4.5 < phi1 < 6.8, ps.PHI1_WIN) small black circles; spur members (fig 4's definition)
larger blue diamonds; the shifted isochrone in absolute magnitude in grey."""
import numpy as np
import matplotlib.pyplot as plt

import paper_style as ps


def main():
    ps.setup()
    d = ps.load_full_run()
    iso, shift, sel = ps.isochrone_and_shift(d["ds"])
    Mg_iso = np.asarray(iso["abs_mag1"], float)
    col_iso = Mg_iso - np.asarray(iso["abs_mag2"], float)
    Mg = d["g"] - (sel.distmod(d["x"], iso) + shift[1])
    gr = d["gr"]
    st, sp = d["str_mem"], d["spur_mem"]

    fig, ax = plt.subplots(figsize=(ps.COL, 3.2))
    ax.plot(col_iso + shift[0], Mg_iso, color="0.55", lw=0.9, zorder=1, label="isochrone")
    ax.scatter(gr[st], Mg[st], s=4, c="k", lw=0, rasterized=True, zorder=2, label=f"stream ({st.sum()})")
    ax.scatter(gr[sp], Mg[sp], s=16, c=ps.STREAM, marker="D", lw=0.3, edgecolors="w", zorder=3,
               label=f"spur ({sp.sum()})")
    b = np.where(sp)[0][np.argmin(d["g"][sp])]
    if not d["has"][b]:
        ax.annotate(r"no Gaia match", xy=(gr[b], Mg[b]), xytext=(gr[b] - 0.32, Mg[b] + 0.15), fontsize=6.5,
                    ha="left", va="center", arrowprops=dict(arrowstyle="-", lw=0.5, color="0.3", shrinkB=3))
    ax.set_xlim(-0.25, 0.95)
    ax.set_ylim(7.2, -0.9)
    ax.set_xlabel(r"$(g-r)_0$")
    ax.set_ylabel(r"$M_g$")
    ax.legend(loc="lower left", handletextpad=0.2)
    print(f"fig10: stream {st.sum()}, spur {sp.sum()}; DM range in window "
          f"{(sel.distmod(np.array(ps.PHI1_WIN), iso) + shift[1]).round(2)}; shift {shift}; "
          f"brightest spur member g0 {d['g'][sp].min():.2f} (M_g {Mg[sp].min():.2f})")
    ps.save(fig, "fig10_cmd_absmag")


if __name__ == "__main__":
    main()
