"""Figure 3: kinematics of the spur vs the stream at the same phi1, data only (Kiyan, 2026-12-08:
the model-posterior panels were removed; their code is kept commented out below).
(a, b) Gaia DR4 PMs relative to the fitted stream track for the on-track stream members and the
spur members, with inverse-variance weighted means and the spur - stream offset in mas/yr and km/s
at the spur's Li+21 distance (no fitted dm_offset). Old version with the RV panel in
_backup_paper_figures_20261206/fig3_kinematics_v1_with_rv.py."""
import numpy as np
import matplotlib.pyplot as plt

import paper_style as ps

K = 4.74047
C_STREAM, C_SPUR = "k", "#D62728"  # this figure only (Kiyan, 2026-12-07)


def main():
    ps.setup()
    d = ps.load_full_run()
    M = ps.load_model("base")
    has = d["has"]
    sm, om = d["str_mem"] & has, d["spur_mem"] & has

    fig = plt.figure(figsize=(ps.COL, 2.15), constrained_layout=True)
    # a0 = fig.add_subplot(1, 4, 1)
    # a1 = fig.add_subplot(1, 4, 2, sharey=a0)
    a0 = fig.add_subplot(1, 2, 1)
    a1 = fig.add_subplot(1, 2, 2, sharey=a0)
    axs = [a0, a1]
    a1.tick_params(labelleft=False)
    # Li+21 (galstreams) distance at the spur: the notebook-1 distance-modulus polynomial without the fitted
    # IsochroneCMD dm_offset, which is taken as an isochrone correction (Kiyan, 2026-12-08). M["spur_dist"]
    # includes that offset (+0.12 mag, ~1.1 kpc farther).
    iso, _, sel = ps.isochrone_and_shift(d["ds"])
    dist = float(10 ** ((sel.distmod(float(M["spur_phi1c"]), iso) + 5) / 5) / 1e3)
    kms = K * dist  # mas/yr -> km/s at the spur's distance
    U = r"\,{\rm mas\,yr^{-1}}"
    V = r"\,{\rm km\,s^{-1}}"
    lines = [f"spur distance (Li+21 DM at phi1 {float(M['spur_phi1c']):.2f}): {dist:.2f} kpc "
             f"(with the fitted dm_offset: {float(M['spur_dist']):.2f} kpc)"]

    bins = np.linspace(-1.0, 1.0, 21)
    for ax, r, e, lab in ((axs[0], d["r1"], d["e1"], ps.MU1), (axs[1], d["r2"], d["e2"], ps.MU2)):
        for m, c, nm in ((sm, C_STREAM, "stream"), (om, C_SPUR, "spur")):
            mu, err = ps.wmean(r[m], e[m])
            ax.hist(np.clip(r[m], bins[0], bins[-1]), bins=bins, density=True, histtype="step", color=c, lw=1.1,
                    label=nm)
            ax.axvline(mu, color=c, lw=0.7, ls="--", ymax=0.85)
            lines.append(f"data {nm} {lab}: {mu:+.3f} +- {err:.3f} (N={m.sum()})")
        mu_s, er_s = ps.wmean(r[sm], e[sm])
        mu_o, er_o = ps.wmean(r[om], e[om])
        dd, de = mu_o - mu_s, np.hypot(er_o, er_s)
        ax.text(0.97, 0.95, rf"$\Delta={dd:+.3f}\pm{de:.3f}{U}$", transform=ax.transAxes, ha="right", va="top",
                fontsize=6.5)
        ax.text(0.97, 0.865, rf"$({kms * dd:+.1f}\pm{kms * de:.1f}{V})$", transform=ax.transAxes, ha="right",
                va="top", fontsize=6.5)
        ax.set_xticks([-0.5, 0.0, 0.5])
        ax.set_xlabel(rf"{lab} $-$ track {ps.MASYR}")
        ax.set_xlim(bins[0], bins[-1])
        lines.append(f"data spur-stream {lab}: {dd:+.3f} +- {de:.3f} mas/yr ({kms * dd:+.1f} +- {kms * de:.1f} km/s)")
    axs[0].set_ylabel("members (norm.)")
    axs[0].set_ylim(0, 5)

    # for ax, c, lab in ((ax_m[0], "pm1", ps.MU1), (ax_m[1], "pm2", ps.MU2)):
    #     st, of = M[f"spur_stream_{c}"], M[f"spur_off_{c}"]
    #     ref = np.median(st)
    #     a = np.concatenate([st, of]) - ref
    #     b = np.linspace(*np.percentile(a, [0.5, 99.5]), 36)
    #     ax.hist(st - ref, bins=b, density=True, histtype="step", color=C_STREAM, lw=1.1,
    #             label=rf"stream")
    #     ax.hist(of - ref, bins=b, density=True, histtype="step", color=C_SPUR, lw=1.1, label="spur")
    #     dlt = of - st
    #     q16, q50, q84 = np.percentile(dlt, [16, 50, 84])
    #     ax.text(0.97, 0.95, rf"$\Delta={q50:+.3f}^{{{q84 - q50:+.3f}}}_{{{q16 - q50:+.3f}}}{U}$",
    #             transform=ax.transAxes, ha="right", va="top", fontsize=6.5)
    #     ax.text(0.97, 0.855, rf"$({kms * q50:+.1f}^{{{kms * (q84 - q50):+.1f}}}_{{{kms * (q16 - q50):+.1f}}}{V})$",
    #             transform=ax.transAxes, ha="right", va="top", fontsize=6.5)
    #     ax.set_xlabel(rf"{lab} $-$ track {ps.MASYR}")
    #     lines.append(f"model spur d{c}: {q50:+.3f} [{q16:+.3f}, {q84:+.3f}] mas/yr ({kms * q50:+.1f} km/s at {dist:.1f} kpc)")
    # ax_m[0].set_ylabel("Normalized posterior density")
    # ax_m[0].set_ylim(0, 60)

    for ax, l in zip(axs, "ab"):
        ps.panel_label(ax, l, x=0.05, y=0.95)
    for ax in (axs[0],):
        ax.legend(loc="upper left", fontsize=6, handlelength=1.2, bbox_to_anchor=(0.0, 0.80), frameon=False)
    print("fig3:\n  " + "\n  ".join(lines))
    ps.save(fig, "fig3_kinematics")


if __name__ == "__main__":
    main()
