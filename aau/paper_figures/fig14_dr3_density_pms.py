"""Figure 14 (Kiyan 2026-12-06): the spur in Gaia DR3.
Left: model sky density (stream + off-track components) of the same pipeline run on Gaia DR3 data
      (cache model_dr3.npz from cache_model_products.py dr3, i.e. the run in AAU_PAPER_WORK_DR3 =
      aau/dr3_run), with the DR4 spur position marked.
Right: proper motions with 1-sigma uncertainties of the high-probability spur members (the DR4 run's
      definition: p_off > 0.5, 4.5 < phi1 < 6.8 (ps.PHI1_WIN), > 0.3 deg above the track; spur_members.fits written by
      notebook 7) in Gaia DR3 (black open circles; DR3 combined table, matched on des_id) and Gaia DR4
      (red diamonds), relative to the DR4 stream track PM at each star's phi1 (dashed lines = track;
      changed from absolute PMs, Kiyan 2026-12-07). Members without a PM in a release are left out."""
import pickle

import numpy as np
import astropy.table as at
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm

import paper_style as ps

XLIM, YLIM = (-23.0, 11.0), (-4, 3.5)
DR4_COL, DR3_COL = "#16AE1E",  "#910AA5"  # caption: red diamonds (DR4), black open circles (DR3)


def main():
    ps.setup()
    M3 = ps.load_model("dr3")
    M4 = ps.load_model("base")
    spur = at.Table.read(ps.SPUR_DIR / "spur_members.fits")
    c3 = at.Table.read(ps.DR3_DATA / "aau-gaia-des-combined.fits")
    idx3 = {int(i): k for k, i in enumerate(np.asarray(c3["des_id"]))}
    ids = np.asarray(spur["des_id"])
    r3 = np.array([idx3.get(int(i), -1) for i in ids])
    S3 = c3[r3[r3 >= 0]]
    # PMs relative to the DR4 stream track at each member's phi1 (both releases use the same stars)
    trk = pickle.load(open(ps.WORK / "svi_results" / "full" / "summary_full.pkl", "rb"))["stream_track"]
    x4 = np.asarray(spur["phi1"], float)
    x3 = x4[r3 >= 0]

    fig = plt.figure(figsize=(ps.PAGE, 2.35))
    gs = fig.add_gridspec(1, 2, width_ratios=[2.6, 1])
    ax = fig.add_subplot(gs[0])
    e1, e2 = M3["phi1_edges"], M3["phi2_edges"]
    D = M3["dens_stream"] + M3["dens_offtrack"]
    im = ax.pcolormesh(e1, e2, D, cmap="Greys", norm=PowerNorm(0.75, vmin=0, vmax=np.percentile(D[D > 0], 99.7)),
                       rasterized=True)
    cb = fig.colorbar(im, ax=ax, pad=0.01, aspect=12)
    cb.set_label(r"stars deg$^{-2}$", fontsize=8)
    cb.ax.tick_params(labelsize=7, which="both", direction="in")
    cb.ax.minorticks_off()
    cb.locator = plt.MaxNLocator(5)
    cb.update_ticks()
    sp1, sp2 = float(M4["spur_phi1c"]), float(M4["spur_phi2c"])   # DR4 spur centre
    ax.annotate("DR4 spur", xy=(sp1, sp2 + 0.25), xytext=(sp1, sp2 + 1.05), ha="center", va="bottom", fontsize=7.5,
                arrowprops=dict(arrowstyle="-|>", lw=0.6, color="k", shrinkA=1, shrinkB=1, mutation_scale=6))
    ax.set_xlim(*XLIM)
    ax.set_ylim(*YLIM)
    ax.set_xlabel(ps.PHI1)
    ax.set_ylabel(ps.PHI2)
    ax.text(0.02, 0.05, "Gaia DR3", transform=ax.transAxes, ha="left", va="bottom", fontsize=8)
    ps.panel_label(ax, "a")

    ax = fig.add_subplot(gs[1])
    msg = "fig14:"
    ax.axhline(0, color='k', lw=1, ls="--", zorder=3)
    ax.axvline(0, color="k", lw=1, ls="--", zorder=3, label="DR4 stream track")
    for T, x, col, mk, fc, lab, ms in ((S3, x3, DR3_COL, "o", "none", "DR3", 3.2),
                                       (spur, x4, DR4_COL, "D", DR4_COL, "DR4", 3.0)):
        p1 = np.asarray(T["pm_phi1_cosphi2_unrefl"], float) - np.interp(x, trk["phi1"], trk["pm1"])
        p2 = np.asarray(T["pm_phi2_unrefl"], float) - np.interp(x, trk["phi1"], trk["pm2"])
        s1, s2 = np.asarray(T["pm1_error"], float), np.asarray(T["pm2_error"], float)
        ok = np.isfinite(p1) & np.isfinite(p2)
        ax.errorbar(p1[ok], p2[ok], xerr=s1[ok], yerr=s2[ok], fmt=mk, ms=ms, mfc=fc, mec=col, ecolor=col,
                    elinewidth=0.5, capsize=0, mew=0.7, alpha=0.9, label=rf"{lab}")
        msg += f" {lab}: {ok.sum()} of {len(ids)} spur members with PMs, median errors " \
               f"({np.median(s1[ok]):.3f}, {np.median(s2[ok]):.3f});"
    
    ax.set_xlim(-2.3, 2)
    ax.set_ylim(-2.4, 2)  # room for the legend below the points
    ax.set_xlabel(rf"{ps.MU1} $-$ track {ps.MASYR}")
    ax.set_ylabel(rf"{ps.MU2} $-$ track {ps.MASYR}")
    h, l = ax.get_legend_handles_labels()
    order = [i for i, t in enumerate(l) if t != "DR4 stream track"] + [l.index("DR4 stream track")]
    ax.legend([h[i] for i in order], [l[i] for i in order], loc="lower left", fontsize=6, handletextpad=0.2, borderaxespad=0.3, frameon=False,
              edgecolor="none")
    ps.panel_label(ax, "b")
    print(msg)
    ps.save(fig, "fig14_dr3_density_pms")


if __name__ == "__main__":
    main()
