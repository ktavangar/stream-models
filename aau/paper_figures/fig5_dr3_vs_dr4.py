"""Figure 5: why the spur appears in DR4 and not DR3 (as in aau/_run_logs/spur_dr3_vs_dr4.py).
(a) mu_phi1 errors vs Gaia G of the DR4 spur members in DR3 and DR4; (b, c) PMs relative to
the DR4 fitted stream track for the spur members in DR3 and DR4, over the field stars at the
same phi1 (ps.PHI1_WIN, |dphi2| > 1.5 deg) of each release."""
import numpy as np
import astropy.table as at
import matplotlib.pyplot as plt

import paper_style as ps


def rows(tab, ids):
    idx = {int(i): k for k, i in enumerate(np.asarray(tab["des_id"]))}
    return np.array([idx.get(int(i), -1) for i in ids])


def main():
    ps.setup()
    d = ps.load_full_run()
    tr = d["trk"]
    spur = at.Table.read(ps.SPUR_DIR / "spur_members.fits")
    c4 = at.Table.read(ps.WORK / "data" / "aau-gaia-des-combined.fits")
    c3 = at.Table.read(ps.DR3_DATA / "aau-gaia-des-combined.fits")
    r3 = ps.load_dr3_run()
    r4 = d["run"]
    ids = np.asarray(spur["des_id"])
    i3, i4 = rows(c3, ids), rows(c4, ids)
    S3, S4 = c3[i3[i3 >= 0]], c4[i4[i4 >= 0]]
    G = {int(a): float(b) for a, b in zip(c4["des_id"], c4["phot_g_mean_mag"])}

    def resid(t):
        x = np.asarray(t["phi1"], float)
        return (np.asarray(t["pm_phi1_cosphi2_unrefl"], float) - tr["pm1"](x),
                np.asarray(t["pm_phi2_unrefl"], float) - tr["pm2"](x),
                np.asarray(t["pm1_error"], float), np.asarray(t["pm2_error"], float))

    fig, axes = plt.subplots(1, 3, figsize=(ps.PAGE, 2.45), gridspec_kw=dict(width_ratios=[1.1, 1, 1]))
    ax = axes[0]
    info = []
    for S, c, lab, mk, fc in ((S3, ps.DR3, "DR3", "s", "none"), (S4, ps.SPUR, "DR4", "D", ps.SPUR)):
        e1 = np.asarray(S["pm1_error"], float)
        ok = np.isfinite(e1)
        g = np.array([G[int(i)] for i in np.asarray(S["des_id"])])
        ax.scatter(g[ok], e1[ok], s=12, marker=mk, facecolors=fc, edgecolors=c, lw=0.7,
                   label=rf"{lab}: {ok.sum()}/{len(ids)}, median {np.median(e1[ok]):.2f}")
        info.append(f"{lab}: {ok.sum()} of {len(ids)} spur members with PMs, median mu1 error {np.median(e1[ok]):.3f}")
    ax.set_yscale("log")
    ax.set_xlabel(r"$G$ (DR4) [mag]")
    ax.set_ylabel(rf"$\sigma_{{\mu_{{\phi_1}}}}$ {ps.MASYR}")
    ax.legend(loc="upper left", fontsize=6.3, handletextpad=0.2, bbox_to_anchor=(0, 0.9))
    ps.panel_label(ax, "a")

    for ax, (S, R, c, lab, mk, fc), l in zip(axes[1:], ((S3, r3, ps.DR3, "DR3", "s", "none"),
                                                         (S4, r4, ps.SPUR, "DR4", "D", ps.SPUR)), "bc"):
        x = np.asarray(R["phi1"], float)
        dy = np.asarray(R["phi2"], float) - tr["phi2"](x)
        f = (x > ps.PHI1_WIN[0]) & (x < ps.PHI1_WIN[1]) & (np.abs(dy) > 1.5) & np.asarray(R["has_pm"], bool)
        a1, a2, _, _ = resid(R[f])
        ax.scatter(a1, a2, s=1.5, c=ps.FIELD, lw=0, rasterized=True, label=rf"field ($N={f.sum()}$)")
        b1, b2, e1, e2 = resid(S)
        ok = np.isfinite(b1)
        ax.errorbar(b1[ok], b2[ok], xerr=e1[ok], yerr=e2[ok], fmt="none", ecolor=c, lw=0.5, alpha=0.8, capsize=0)
        ax.scatter(b1[ok], b2[ok], s=12, marker=mk, facecolors=fc if fc != "none" else "white", edgecolors=c, lw=0.7,
                   zorder=3, label=rf"spur members ({ok.sum()})")
        ax.set_xlim(-2.5, 2.5)
        ax.set_ylim(-2.5, 2.5)
        ax.set_aspect("equal")
        ax.set_xlabel(rf"{ps.MU1} $-$ track {ps.MASYR}")
        ax.set_ylabel(rf"{ps.MU2} $-$ track {ps.MASYR}")
        ax.text(0.95, 0.95, f"Gaia {lab}", transform=ax.transAxes, ha="right", va="top", color=c, fontsize=8)
        ax.legend(loc="lower left", fontsize=6.3, handletextpad=0.2, markerscale=1.2, frameon=True,
                  facecolor="white", edgecolor="none", framealpha=0.85, borderpad=0.25)
        ps.panel_label(ax, l)
        info.append(f"{lab}: field stars {f.sum()}; spur members within 0.3 mas/yr of track: "
                    f"{np.sum(np.hypot(b1[ok], b2[ok]) < 0.3)} of {ok.sum()}; median |dpm| {np.median(np.hypot(b1[ok], b2[ok])):.2f}")
    print("fig5:\n  " + "\n  ".join(info))
    ps.save(fig, "fig5_dr3_vs_dr4")


if __name__ == "__main__":
    main()
