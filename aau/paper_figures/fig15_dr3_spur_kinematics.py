"""Figure 15 (Kiyan, 2026-12-09): spur kinematics in the Gaia DR3 run, with each release's own spur members.
Run against a DR3 run (AAU_PAPER_WORK = aau/dr3_run_fiducial, i.e. from that run's notebook 7).
(a, b) As Fig. 3, for the DR3 run: Gaia DR3 PMs relative to the DR3 run's fitted stream track for the
on-track stream members and the spur members at 4.5 < phi1 < 6.8 (ps.PHI1_WIN), with inverse-variance
weighted means and the spur - stream offset in mas/yr and in km/s at the Li+21 distance of the spur.
(c) As the right panel of Fig. 14, but each release shows its own recovered spur members: the DR3 run's
spur members with their DR3 PMs (open circles) and the DR4 run's spur members with their DR4 PMs
(diamonds), each relative to its own run's stream track PM at the star's phi1 (in Fig. 14 both releases
showed the DR4 members). Spur and stream members as in paper_style.load_full_run
(p_stream + p_off > 0.5 in PHI1_WIN, more than / less than 0.4 deg above the fitted track); members
without a PM are left out. The DR4 run is AAU_PAPER_WORK_DR4 [aau/dr4_run_fiducial]."""
import os
import pickle
from pathlib import Path

import numpy as np
import astropy.table as at
import matplotlib.pyplot as plt

import paper_style as ps

K = 4.74047
C_STREAM, C_SPUR = "k", "#D62728"                 # panels a, b (as Fig. 3)
DR4_COL, DR3_COL = "#16AE1E", "#910AA5"           # panel c (as Fig. 14)
WORK_DR4 = Path(os.environ.get("AAU_PAPER_WORK_DR4", ps.AAU / "dr4_run_fiducial"))


def run_members(work):
    """Spur and same-phi1 stream members of a run (the load_full_run definitions), with PMs relative to
    that run's track."""
    ds = pickle.load(open(work / "data" / "aau_dataset_full.pkl", "rb"))
    run = ds["run_data"]
    mem = at.Table.read(work / "svi_results" / "full" / "members_full.fits")
    assert len(mem) == len(run) and np.all(np.asarray(mem["des_id"]) == np.asarray(run["des_id"]))
    T = pickle.load(open(work / "svi_results" / "full" / "summary_full.pkl", "rb"))["stream_track"]
    x = np.asarray(run["phi1"], float)
    dy = np.asarray(run["phi2"], float) - np.interp(x, T["phi1"], T["phi2"])
    p = np.asarray(mem["p_stream"], float) + np.asarray(mem["p_offtrack"], float)
    win = (x > ps.PHI1_WIN[0]) & (x < ps.PHI1_WIN[1])
    has = np.asarray(run["has_pm"], bool)
    return dict(
        des_id=np.asarray(run["des_id"]), has=has,
        r1=np.asarray(run["pm_phi1_cosphi2_unrefl"], float) - np.interp(x, T["phi1"], T["pm1"]),
        r2=np.asarray(run["pm_phi2_unrefl"], float) - np.interp(x, T["phi1"], T["pm2"]),
        e1=np.asarray(run["pm1_error"], float), e2=np.asarray(run["pm2_error"], float),
        spur=(p > ps.P) & win & (dy > 0.4), stream=(p > ps.P) & win & (dy < 0.4),
    )


def main():
    ps.setup()
    d = ps.load_full_run()          # the DR3 run (AAU_PAPER_WORK)
    M = ps.load_model("base")
    D3 = run_members(ps.WORK)
    D4 = run_members(WORK_DR4)
    has = d["has"]
    sm, om = d["str_mem"] & has, d["spur_mem"] & has

    iso, _, sel = ps.isochrone_and_shift(d["ds"])
    dist = float(10 ** ((sel.distmod(float(M["spur_phi1c"]), iso) + 5) / 5) / 1e3)  # Li+21, as Fig. 3
    kms = K * dist
    U = r"\,{\rm mas\,yr^{-1}}"
    V = r"\,{\rm km\,s^{-1}}"
    lines = [f"DR3 run {ps.WORK.name}, DR4 run {WORK_DR4.name}; spur distance (Li+21) {dist:.2f} kpc"]

    fig = plt.figure(figsize=(ps.PAGE, 2.3), constrained_layout=True)
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.15])
    a0 = fig.add_subplot(gs[0])
    a1 = fig.add_subplot(gs[1], sharey=a0)
    a1.tick_params(labelleft=False)
    # x range wide enough for every member (no overflow pile-up; Kiyan 2026-12-09), same for both panels
    rr = np.abs(np.concatenate([d[k][m] for k in ("r1", "r2") for m in (sm, om)]))
    lim = 2
    bins = np.arange(-lim, lim + 1e-9, 0.2 if lim <= 3 else 0.25)
    lines.append(f"panels a, b: x range +-{lim:g} mas/yr (largest |PM - track| {np.nanmax(rr):.2f})")
    for ax, r, e, lab in ((a0, d["r1"], d["e1"], ps.MU1), (a1, d["r2"], d["e2"], ps.MU2)):
        for m, c, nm in ((sm, C_STREAM, "stream"), (om, C_SPUR, "spur")):
            mu, err = ps.wmean(r[m], e[m])
            ax.hist(r[m], bins=bins, density=True, histtype="step", color=c, lw=1.1,
                    label=nm)
            ax.axvline(mu, color=c, lw=0.7, ls="--", ymax=0.85)
            lines.append(f"DR3 {nm} {lab}: {mu:+.3f} +- {err:.3f} (N={m.sum()})")
        mu_s, er_s = ps.wmean(r[sm], e[sm])
        mu_o, er_o = ps.wmean(r[om], e[om])
        dd, de = mu_o - mu_s, np.hypot(er_o, er_s)
        ax.text(0.97, 0.95, rf"$\Delta={dd:+.3f}\pm{de:.3f}{U}$", transform=ax.transAxes, ha="right", va="top",
                fontsize=6.5)
        ax.text(0.97, 0.865, rf"$({kms * dd:+.1f}\pm{kms * de:.1f}{V})$", transform=ax.transAxes, ha="right",
                va="top", fontsize=6.5)
        ax.xaxis.set_major_locator(plt.MaxNLocator(5, symmetric=True))
        ax.set_xlabel(rf"{lab} $-$ track {ps.MASYR}")
        ax.set_xlim(bins[0], bins[-1])
        lines.append(f"DR3 spur-stream {lab}: {dd:+.3f} +- {de:.3f} mas/yr ({kms * dd:+.1f} +- {kms * de:.1f} km/s)")
    a0.set_ylabel("members (norm.)")
    a0.set_ylim(0, 1.25 * a0.get_ylim()[1])
    a0.legend(loc="upper left", fontsize=6, handlelength=1.2, bbox_to_anchor=(0.0, 0.80), frameon=False)
    a0.text(0.03, 0.62, "Gaia DR3", transform=a0.transAxes, fontsize=6.5, ha="left")

    ax = fig.add_subplot(gs[2])
    ax.axhline(0, color="k", lw=1, ls="--", zorder=3)
    ax.axvline(0, color="k", lw=1, ls="--", zorder=3, label="stream track")
    pts = []
    for D, col, mk, fc, lab, ms in ((D3, DR3_COL, "o", "none", "DR3 members, DR3 PMs", 3.2),
                                    (D4, DR4_COL, "D", DR4_COL, "DR4 members, DR4 PMs", 3.0)):
        ok = D["spur"] & D["has"] & np.isfinite(D["r1"]) & np.isfinite(D["r2"])
        ax.errorbar(D["r1"][ok], D["r2"][ok], xerr=D["e1"][ok], yerr=D["e2"][ok], fmt=mk, ms=ms, mfc=fc, mec=col,
                    ecolor=col, elinewidth=0.5, capsize=0, mew=0.7, alpha=0.9, label=lab)
        lines.append(f"panel c {lab}: {ok.sum()} of {D['spur'].sum()} spur members with PMs, median errors "
                     f"({np.median(D['e1'][ok]):.3f}, {np.median(D['e2'][ok]):.3f}) mas/yr")
        pts.append(np.abs(np.r_[D["r1"][ok], D["r2"][ok]]))
    both = np.intersect1d(D3["des_id"][D3["spur"]], D4["des_id"][D4["spur"]])
    lines.append(f"spur members in both runs: {len(both)} (DR3 {D3['spur'].sum()}, DR4 {D4['spur'].sum()})")
    # limits wide enough for every member's PM (Kiyan 2026-12-09), with room below for the legend
    clim = 0.5 * np.ceil(np.max(np.concatenate(pts)) / 0.5 + 1e-9)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-1.35 * clim, clim)
    lines.append(f"panel c: limits +-{clim:g} mas/yr (largest |PM - track| {np.max(np.concatenate(pts)):.2f})")
    ax.set_xlabel(rf"{ps.MU1} $-$ track {ps.MASYR}")
    ax.set_ylabel(rf"{ps.MU2} $-$ track {ps.MASYR}")
    h, l = ax.get_legend_handles_labels()
    order = [i for i, t in enumerate(l) if t != "stream track"] + [l.index("stream track")]
    ax.legend([h[i] for i in order], [l[i] for i in order], loc="lower left", fontsize=6, handletextpad=0.2,
              borderaxespad=0.3, frameon=False)
    for a, lab in zip((a0, a1, ax), "abc"):
        ps.panel_label(a, lab, x=0.05, y=0.95) if lab != "c" else ps.panel_label(a, lab)
    print("fig15:\n  " + "\n  ".join(lines))
    ps.save(fig, "fig15_dr3_spur_kinematics")


if __name__ == "__main__":
    main()
