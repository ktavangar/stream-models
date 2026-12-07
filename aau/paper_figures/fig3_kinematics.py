"""Figure 3: kinematics of the spur vs the stream at the same phi1.
(a, b) data: Gaia DR4 PMs relative to the fitted stream track for the on-track stream
members (p_stream > 0.5, phi1 3.5-8) and the spur members (p_offtrack > 0.5, > 0.3 deg above
the track), with inverse-variance weighted means.
(c, d) model ( Tavangar & Price-Whelan 2025 style): posterior draws of the stream track
PM at the spur's phi1 and of the off-track component's node-weighted mean PM over the spur
(nodes at phi1 4.6-7.0, 0.3-2 deg above the track; cache/model_base.npz), with the median
offset and 16-84% interval.
One row: (a, b) data, (c, d) model. Offsets are given in mas/yr and as tangential velocities at
the spur's distance. The radial-velocity panel was removed (Kiyan, 2026-12-06; no spur member has
an RV); old version in _backup_paper_figures_20261206/fig3_kinematics_v1_with_rv.py."""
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

    fig = plt.figure(figsize=(ps.PAGE, 2.15), constrained_layout=True)
    a0 = fig.add_subplot(1, 4, 1)
    a1 = fig.add_subplot(1, 4, 2, sharey=a0)
    a2 = fig.add_subplot(1, 4, 3)
    a3 = fig.add_subplot(1, 4, 4, sharey=a2)
    axs = [a0, a1, a2, a3]
    for ax in (a1, a3):
        ax.tick_params(labelleft=False)
    ax_d, ax_m = list(axs[:2]), list(axs[2:])
    dist = float(M["spur_dist"])
    kms = K * dist  # mas/yr -> km/s at the spur's distance
    U = r"\,{\rm mas\,yr^{-1}}"
    V = r"\,{\rm km\,s^{-1}}"
    lines = []

    bins = np.linspace(-1.0, 1.0, 21)
    for ax, r, e, lab in ((ax_d[0], d["r1"], d["e1"], ps.MU1), (ax_d[1], d["r2"], d["e2"], ps.MU2)):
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
    ax_d[0].set_ylabel("members (norm.)")
    a0.set_ylim(0, 5)

    for ax, c, lab in ((ax_m[0], "pm1", ps.MU1), (ax_m[1], "pm2", ps.MU2)):
        st, of = M[f"spur_stream_{c}"], M[f"spur_off_{c}"]
        ref = np.median(st)
        a = np.concatenate([st, of]) - ref
        b = np.linspace(*np.percentile(a, [0.5, 99.5]), 36)
        ax.hist(st - ref, bins=b, density=True, histtype="step", color=C_STREAM, lw=1.1,
                label=rf"stream track at $\phi_1={float(M['spur_phi1c']):.1f}$")
        ax.hist(of - ref, bins=b, density=True, histtype="step", color=C_SPUR, lw=1.1, label="off-track, spur")
        dlt = of - st
        q16, q50, q84 = np.percentile(dlt, [16, 50, 84])
        ax.text(0.97, 0.95, rf"$\Delta={q50:+.3f}^{{{q84 - q50:+.3f}}}_{{{q16 - q50:+.3f}}}{U}$",
                transform=ax.transAxes, ha="right", va="top", fontsize=6.5)
        ax.text(0.97, 0.855, rf"$({kms * q50:+.1f}^{{{kms * (q84 - q50):+.1f}}}_{{{kms * (q16 - q50):+.1f}}}{V})$",
                transform=ax.transAxes, ha="right", va="top", fontsize=6.5)
        ax.set_xlabel(rf"{lab} $-$ track {ps.MASYR}")
        lines.append(f"model spur d{c}: {q50:+.3f} [{q16:+.3f}, {q84:+.3f}] mas/yr ({kms * q50:+.1f} km/s at {dist:.1f} kpc)")
    ax_m[0].set_ylabel("Normalized posterior density")
    a2.set_ylim(0, 60)

    for ax, l in zip(axs, "abcd"):
        ps.panel_label(ax, l, x=0.05, y=0.95)
    for ax in (ax_d[0],):
        ax.legend(loc="upper left", fontsize=6, handlelength=1.2, bbox_to_anchor=(0.0, 0.80), frameon=False)
    print("fig3:\n  " + "\n  ".join(lines))
    ps.save(fig, "fig3_kinematics")


if __name__ == "__main__":
    main()
