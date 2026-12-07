"""Figure 9 (fig:vel_dist), Kiyan 2026-12-06: three panels.
(a, b) posterior distributions (1000 draws, model cache) of the mean proper motion of the stream (its
    spline track) and of the spur (the off-track component's node-weighted mean), both evaluated at the
    spur's phi1 (spur_phi1c ~ +5.8 deg); no radial-velocity panel.
(c) mu_phi1 vs mu_phi2 of the high-probability members with Gaia PMs: stream (p_stream > 0.5,
    4.5 < phi1 < 6.8, ps.PHI1_WIN) and spur (p_off > 0.5, same window, > 0.3 deg above the track), with 1D histograms
    on each axis. Inset: the model's mean PM and intrinsic dispersion (posterior medians) for each:
    stream = track and intrinsic width at the spur's phi1; spur = node-weighted mean and the total
    dispersion of the weighted node mixture, sqrt(sum w (sigma_k^2 + (mu_k - mean)^2))."""
import numpy as np
import matplotlib.pyplot as plt

import paper_style as ps


def main():
    ps.setup()
    M = ps.load_model("base")
    d = ps.load_full_run()
    p1c = float(M["spur_phi1c"])
    if "spur_off_pm1_disp" not in M:
        raise RuntimeError("model cache predates the dispersion draws: rerun cache_model_products.py (RECACHE = True)")

    fig = plt.figure(figsize=(ps.PAGE, 2.55))
    outer = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.35])
    ax_h = [fig.add_subplot(outer[0, i]) for i in range(2)]
    inner = outer[0, 2].subgridspec(2, 2, width_ratios=[4, 1], height_ratios=[1, 4], wspace=0.04, hspace=0.04)
    ax_c = fig.add_subplot(inner[1, 0])
    ax_top = fig.add_subplot(inner[0, 0], sharex=ax_c)
    ax_rt = fig.add_subplot(inner[1, 1], sharey=ax_c)

    med = lambda v: float(np.median(v))
    w = lambda v: 0.5 * float(np.diff(np.percentile(v, [16, 84]))[0])
    msg = f"fig9: model at phi1 = {p1c:.2f};"
    for ax, c, lab, l in ((ax_h[0], "pm1", ps.MU1, "a"), (ax_h[1], "pm2", ps.MU2, "b")):
        st, of = M[f"spur_stream_{c}"], M[f"spur_off_{c}"]
        lo, hi = np.percentile(np.r_[st, of], [0.2, 99.8])
        bins = np.linspace(lo, hi, 40)
        ax.hist(st, bins, histtype="step", color=ps.STREAM, lw=1.0, density=True, label="stream")
        ax.hist(of, bins, histtype="step", color=ps.SPUR, lw=1.0, density=True, label="spur")
        ax.set_xlabel(rf"mean {lab} {ps.MASYR}")
        ax.set_yticklabels([])
        ps.panel_label(ax, l)
        msg += f" mean {c}: stream {med(st):.3f}+-{w(st):.3f}, spur {med(of):.3f}+-{w(of):.3f};"
    ax_h[0].set_ylabel("posterior density")
    ax_h[0].legend(loc="upper right", fontsize=6.5)

    # (c) members' proper motions with marginals
    has = d["has"]
    pops = ((d["str_mem"] & has, ps.STREAM, "o", 4, "stream"), (d["spur_mem"] & has, ps.SPUR, "D", 10, "spur"))
    allm = (d["str_mem"] | d["spur_mem"]) & has
    x0, y0 = np.median(d["pm1"][allm]), np.median(d["pm2"][allm])
    hw = 0.9
    xl, yl = (x0 - hw, x0 + hw), (y0 - hw - 0.45, y0 + hw)  # room for the inset text at the bottom
    b1, b2 = np.linspace(*xl, 31), np.linspace(y0 - hw, y0 + hw, 31)
    for m, c, mk, s, nm in pops:
        ax_c.scatter(d["pm1"][m], d["pm2"][m], s=s, c=c, marker=mk, lw=0, alpha=0.85, rasterized=True,
                     label=f"{nm} ($N={m.sum()}$)")
        ax_top.hist(d["pm1"][m], b1, histtype="step", color=c, lw=0.9, density=True)
        ax_rt.hist(d["pm2"][m], b2, histtype="step", color=c, lw=0.9, density=True, orientation="horizontal")
    ax_c.set_xlim(*xl)
    ax_c.set_ylim(*yl)
    ax_c.set_xlabel(rf"{ps.MU1} {ps.MASYR}")
    ax_c.set_ylabel(rf"{ps.MU2} {ps.MASYR}")
    for a in (ax_top, ax_rt):
        a.tick_params(labelbottom=False, labelleft=False, which="both")
        a.set_yticks([]) if a is ax_top else a.set_xticks([])
        for sp in ("top", "right") if a is ax_top else ("top", "right"):
            a.spines[sp].set_visible(False)
    ax_top.tick_params(top=False, right=False, left=False, which="both")
    ax_rt.tick_params(top=False, right=False, bottom=False, which="both")
    ps.panel_label(ax_c, "c", x=0.04, y=0.97)

    txt = []
    for key, wkey, nm, col in (("stream", "_width", "stream", ps.STREAM), ("off", "_disp", "spur", ps.SPUR)):
        m1, m2 = med(M[f"spur_{key}_pm1"]), med(M[f"spur_{key}_pm2"])
        s1, s2 = med(M[f"spur_{key}_pm1{wkey}"]), med(M[f"spur_{key}_pm2{wkey}"])
        txt.append((nm, col, m1, m2, s1, s2))
        msg += f" {nm}: mean ({m1:.3f}, {m2:.3f}), dispersion ({s1:.3f}, {s2:.3f});"
    # lower right, where the members are sparse
    lines = [(r"[mas\,yr$^{-1}$, model]" if ps.USETEX else r"[mas yr$^{-1}$, model]", "0.35", 5.5)]
    for nm, col, m1, m2, s1, s2 in txt:
        lines.append((rf"{nm}: $\bar\mu=({m1:.2f},\,{m2:.2f})$, $\sigma=({s1:.3f},\,{s2:.3f})$", col, 6))
    y = 0.03
    for t, col, fs in lines:
        ax_c.text(0.97, y, t, transform=ax_c.transAxes, ha="right", va="bottom", fontsize=fs, color=col, zorder=5,
                  bbox=dict(fc="w", ec="none", alpha=0.85, pad=0.4))
        y += 0.075
    ax_c.legend(loc="upper left", fontsize=6, handletextpad=0.1, borderaxespad=0.2, markerscale=1.2,
                bbox_to_anchor=(0.1, 1.0))
    print(msg)
    ps.save(fig, "fig9_vel_dist")


if __name__ == "__main__":
    main()
