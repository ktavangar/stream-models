"""Figure 6 (appendix): robustness of the spur.
(a, b) Model off-track density around the spur from the base (977-node) and dense (2,178-node,
1.5x finer lattice) full-DES runs, with each run's off-track nodes and p_offtrack > 0.5 members,
and the summed p_offtrack / members in the spur box (ps.SPUR_BOX: phi1 4.5-6.8, 0.4-1.2 deg above the base
run's fitted track; aau/_run_logs/spur_dense_compare.py).
(c, d) Simple cuts with no model and no spatial cut (aau/_run_logs/spur_simple_cuts.py): Li+21
(galstreams) PM track +/- 0.5 mas/yr in both components and the shifted CMD cut, in DR4 and DR3;
counts in the spur box (ps.SPUR_BOX, relative to the DR4 fitted track) vs the same band at ps.CONTROL_PHI1."""
import pickle

import numpy as np
import astropy.table as at
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
from matplotlib.patches import Polygon

import paper_style as ps

XL, YL = (1.0, 10.0), (-1.0, 2.6)
PMW = 0.5


def box_poly(trk, lo, hi, dlo, dhi):
    xb = np.linspace(lo, hi, 50)
    return np.r_[np.c_[xb, trk(xb) + dlo], np.c_[xb[::-1], trk(xb[::-1]) + dhi]]


def simple_cut(path, cfg, sel, iso, shift):
    t = at.Table.read(path)
    x = np.asarray(t["phi1"], float)
    with np.errstate(invalid="ignore"):
        pm = (np.asarray(t["has_pm"], bool)
              & (np.abs(np.asarray(t["pm_phi1_cosphi2_unrefl"], float) - cfg.track_value(x, "pm1")) < PMW)
              & (np.abs(np.asarray(t["pm_phi2_unrefl"], float) - cfg.track_value(x, "pm2")) < PMW))
    cmd = sel.cmd_mask(t, iso, maxmag=cfg.MAXMAG_FULL, shift=shift) | \
        (sel.bhb_mask(t, iso, shift=shift) & (np.asarray(t["g_0"]) < cfg.MAXMAG_FULL))
    keep = np.asarray(sel.region_mask(t), bool) & pm & cmd
    return t[keep]


def main():
    ps.setup()
    d = ps.load_full_run()
    trk = d["trk"]["phi2"]
    lo, hi, dlo, dhi = ps.SPUR_BOX
    iso, shift, sel = ps.isochrone_and_shift(d["ds"])
    import aau_config as cfg

    fig, axes = plt.subplots(2, 2, figsize=(ps.PAGE, 4.0), sharex=True, sharey=True)
    info = []
    ims = []
    for ax, run, wd, lab, l in ((axes[0, 0], "base", ps.WORK, "base grid", "a"),
                                (axes[0, 1], "dense", ps.WORK_DENSE, r"dense grid ($1.5\times$)", "b")):
        M = ps.load_model(run)
        m = at.Table.read(wd / "svi_results" / "full" / "members_full.fits")
        e1, e2 = M["phi1_edges"], M["phi2_edges"]
        D = M["dens_offtrack"]
        ims.append(ax.pcolormesh(e1, e2, D, cmap="Greys", norm=PowerNorm(0.5, vmin=0, vmax=115), rasterized=True))
        L = M["offtrack_locs"]
        z = (L[:, 0] > XL[0] - 0.5) & (L[:, 0] < XL[1] + 0.5)
        ax.scatter(L[z, 0], L[z, 1], marker="+", s=6, c="0.45", lw=0.35, rasterized=True)
        x = np.asarray(m["phi1"], float)
        dy = np.asarray(m["phi2"], float) - trk(x)
        po = np.asarray(m["p_offtrack"], float)
        o = po > ps.P
        ax.scatter(x[o], np.asarray(m["phi2"])[o], s=8, marker="D", c=ps.SPUR, lw=0, zorder=3)
        xs = np.linspace(*XL, 200)
        ax.plot(xs, trk(xs), color=ps.STREAM, lw=0.6, ls="--")
        ax.add_patch(Polygon(box_poly(trk, lo, hi, dlo, dhi), closed=True, fill=False, ec=ps.SPUR, lw=0.7))
        box = (x > lo) & (x < hi) & (dy > dlo) & (dy < dhi)
        ax.text(0.97, 0.06, f"{lab}: {len(L):,} nodes" "\n" rf"box: $\sum p_{{\rm off}}={po[box].sum():.0f}$, "
                rf"{np.sum(box & o)} with $p_{{\rm off}}>{ps.P}$",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=7,
                bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.5))
        ps.panel_label(ax, l)
        info.append(f"{run}: {len(L)} nodes; spur box sum p_off {po[box].sum():.1f}, p_off>0.5 {np.sum(box & o)}; "
                    f"spur kinematics dpm1 {np.median(M['spur_off_pm1'] - M['spur_stream_pm1']):+.3f}, "
                    f"dpm2 {np.median(M['spur_off_pm2'] - M['spur_stream_pm2']):+.3f}")
    cb = fig.colorbar(ims[1], cax=axes[0, 1].inset_axes([1.02, 0.0, 0.025, 1.0]))
    cb.set_label(r"off-track stars deg$^{-2}$", fontsize=7.5)
    cb.ax.tick_params(labelsize=7, direction="in")
    cb.ax.minorticks_off()

    for ax, path, lab, l, c in ((axes[1, 0], ps.WORK / "data" / "aau-gaia-des-combined.fits", "DR4", "c", ps.SPUR),
                                (axes[1, 1], ps.DR3_DATA / "aau-gaia-des-combined.fits", "DR3", "d", ps.DR3)):
        r = simple_cut(path, cfg, sel, iso, shift)
        x = np.asarray(r["phi1"], float)
        y = np.asarray(r["phi2"], float)
        dy = y - trk(x)  # spur box relative to the DR4 fitted track, as in (a, b) and Fig. 2
        band = (dy > dlo) & (dy < dhi)
        inb = band & (x > lo) & (x < hi)
        n = int(inb.sum())
        Lc = sum(b - a for a, b in ps.CONTROL_PHI1)
        e = np.sum(band & np.any([(x > a) & (x < b) for a, b in ps.CONTROL_PHI1], axis=0)) * (hi - lo) / Lc
        sig = (n - e) / np.sqrt(max(e, 1))
        zz = (x > XL[0]) & (x < XL[1])
        ax.scatter(x[zz & ~inb], y[zz & ~inb], s=3, c="0.25", lw=0, rasterized=True)
        ax.scatter(x[inb], y[inb], s=9, c=c, marker="D" if lab == "DR4" else "s", lw=0, zorder=3)
        xs = np.linspace(*XL, 200)
        ax.plot(xs, trk(xs), color=ps.STREAM, lw=0.6, ls="--")
        ax.add_patch(Polygon(box_poly(trk, lo, hi, dlo, dhi), closed=True,
                             fill=False, ec=c, lw=0.7))
        ax.text(0.97, 0.06, rf"Gaia {lab}, PM $\pm{PMW}$ + CMD cut" "\n" rf"box: {n} vs {e:.1f} expected ({sig:.1f}$\sigma$)",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=7,
                bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.5))
        ps.panel_label(ax, l)
        info.append(f"simple cut {lab}: {len(r)} stars pass; band {n} vs {e:.2f} expected ({sig:.2f} sigma)")
    for ax in axes[1]:
        ax.set_xlabel(ps.PHI1)
    for ax in axes[:, 0]:
        ax.set_ylabel(ps.PHI2)
    axes[0, 0].set_xlim(*XL)
    axes[0, 0].set_ylim(*YL)
    print("fig6:\n  " + "\n  ".join(info))
    ps.save(fig, "fig6_robustness")


if __name__ == "__main__":
    main()
