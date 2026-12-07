"""Figure 2: zoom on the spur (phi1 2-9). (a) PM-selected field stars, stream and
off-track members, fitted track and the spur box; (b) data-only phi2 profile
(relative to the fitted track) of the PM-selected stars in the spur's phi1 band vs
the same band elsewhere along the stream (scaled), as in spur_dr3_vs_dr4.py."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

import paper_style as ps


def main():
    ps.setup()
    d = ps.load_full_run()
    x, y, dy, trk = d["x"], d["y"], d["dy"], d["trk"]
    lo, hi, dlo, dhi = ps.SPUR_BOX

    fig = plt.figure(figsize=(ps.PAGE, 2.55))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.75, 1])
    ax = fig.add_subplot(gs[0])
    z = (x > 1.5) & (x < 9.5)
    f = z & d["pm_sel"] & (d["ps"] < ps.P) & (d["po"] < ps.P)
    ax.scatter(x[f], y[f], s=1.5, c=ps.FIELD, lw=0, rasterized=True, label="PM-selected stars")
    sm = z & (d["ps"] > ps.P)
    om = z & (d["po"] > ps.P)
    ax.scatter(x[sm], y[sm], s=4, c=ps.STREAM, lw=0, rasterized=True, label=r"stream, $p_{\rm stream}>0.5$")
    ax.scatter(x[om], y[om], s=9, c=ps.SPUR, lw=0, marker="D", label=r"off-track, $p_{\rm off}>0.5$")
    xs = np.linspace(1.5, 9.5, 200)
    ax.plot(xs, trk["phi2"](xs), color=ps.TRACK, lw=0.8, label="stream track")
    ax.plot(xs, trk["phi2"](xs) + 0.3, color=ps.TRACK, lw=0.5, ls=":")
    ax.plot(xs, trk["phi2"](xs) - 0.3, color=ps.TRACK, lw=0.5, ls=":")
    xb = np.linspace(lo, hi, 50)
    poly = np.r_[np.c_[xb, trk["phi2"](xb) + dlo], np.c_[xb[::-1], trk["phi2"](xb[::-1]) + dhi]]
    ax.add_patch(Polygon(poly, closed=True, fill=False, ec=ps.SPUR, lw=0.8, ls="--"))
    ax.text(0.5 * (lo + hi), trk["phi2"](0.5 * (lo + hi)) + dhi + 0.08, "spur", color=ps.SPUR,
            ha="center", va="bottom", fontsize=8)
    ax.set_xlim(1.5, 9.5)
    ax.set_ylim(-1.0, 2.6)
    ax.set_xlabel(ps.PHI1)
    ax.set_ylabel(ps.PHI2)
    ax.legend(loc="upper left", ncol=2, markerscale=1.6, columnspacing=1.0, handletextpad=0.3)
    ps.panel_label(ax, "a", x=0.955, ha="right")

    # (b) data-only profile
    ax = fig.add_subplot(gs[1])
    bins = np.arange(-2.1, 2.51, 0.2)  # spur band 0.5-1.1 = three bins, 0.3-0.5 one
    ctr = 0.5 * (bins[1:] + bins[:-1])
    s = d["pm_sel"]
    here = s & (x > lo) & (x < hi)
    L = sum(b - a for a, b in ps.CONTROL_PHI1)
    els = s & np.any([(x > a) & (x < b) for a, b in ps.CONTROL_PHI1], axis=0)
    h, _ = np.histogram(dy[here], bins)
    he, _ = np.histogram(dy[els], bins)
    he = he * (hi - lo) / L
    ax.axvspan(dlo, dhi, color=ps.SPUR, alpha=0.12, lw=0)
    ax.stairs(he, bins, color="0.35", lw=0.9, ls="--",
              label=rf"control: $\phi_1\in[{ps.CONTROL_PHI1[0][0]:g},{ps.CONTROL_PHI1[0][1]:g}]\cup[{ps.CONTROL_PHI1[1][0]:g},{ps.CONTROL_PHI1[1][1]:g}]$")
    ax.stairs(h, bins, color="k", lw=1.2, label=rf"$\phi_1\in[{lo:g},{hi:g}]$")
    ax.errorbar(ctr, h, yerr=np.sqrt(h), fmt="none", ecolor="k", lw=0.5, capsize=0)
    n = int(np.sum((dy[here] > dlo) & (dy[here] < dhi)))
    e = np.sum((dy[els] > dlo) & (dy[els] < dhi)) * (hi - lo) / L
    ax.set_xlim(bins[0], bins[-1])
    ax.set_ylim(0, h.max() * 1.45)
    ax.text(0.97, 0.6, rf"spur band: {n} stars" "\n" rf"expected {e:.1f}" "\n" rf"({(n - e) / np.sqrt(e):.1f}$\sigma$)",
            transform=ax.transAxes, ha="right", va="top", fontsize=7, color=ps.SPUR)
    ax.set_xlabel(ps.DPHI2)
    ax.set_ylabel(r"PM-selected stars / 0.2 deg")
    ax.legend(loc="upper left", fontsize=6.3, handlelength=1.3)
    ps.panel_label(ax, "b", x=0.955, ha="right")
    print(f"fig2: spur band {n} vs {e:.2f} expected ({(n - e) / np.sqrt(e):.2f} sigma); "
          f"stream members in panel {sm.sum()}, off-track {om.sum()}")
    ps.save(fig, "fig2_spur_zoom")


if __name__ == "__main__":
    main()
