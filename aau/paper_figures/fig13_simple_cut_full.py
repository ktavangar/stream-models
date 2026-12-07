"""Figure 13: the simple, model-free selection of Fig. 6c, with the PM window narrowed to +-0.25 mas/yr, over the whole AAU footprint (Gaia DR4 + DES).
Cuts: PM within +-0.25 mas/yr of the Li+21 (galstreams) track in both components, and the shifted
isochrone CMD cut or the BHB box; no spatial cut. (a) phi1-phi2 of the stars passing all cuts, with the
Li+21 track (top row). (b, c) mu_phi1, mu_phi2 vs phi1 of CMD-selected stars with the +-0.25
band; (d) CMD in absolute magnitude, M_g = g0 - DM(phi1), of PM-selected stars with the cut region."""
import numpy as np
import astropy.table as at
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon

import paper_style as ps

import os
PMW = float(os.environ.get('FIG13_PMW', 0.25))
XL, YL = (-23.0, 11.0), (-4, 3.5)


def main():
    ps.setup()
    d = ps.load_full_run()
    iso, shift, sel = ps.isochrone_and_shift(d["ds"])
    import aau_config as cfg

    t = at.Table.read(ps.WORK / "data" / "aau-gaia-des-combined.fits")
    t = t[np.asarray(sel.region_mask(t), bool)]
    x = np.asarray(t["phi1"], float)
    y = np.asarray(t["phi2"], float)
    g = np.asarray(t["g_0"], float)
    gr = g - np.asarray(t["r_0"], float)
    pm1 = np.asarray(t["pm_phi1_cosphi2_unrefl"], float)
    pm2 = np.asarray(t["pm_phi2_unrefl"], float)
    has = np.asarray(t["has_pm"], bool)
    with np.errstate(invalid="ignore"):
        r1, r2 = pm1 - cfg.track_value(x, "pm1"), pm2 - cfg.track_value(x, "pm2")
        pm = has & (np.abs(r1) < PMW) & (np.abs(r2) < PMW)
    cmd = np.asarray(sel.cmd_mask(t, iso, maxmag=cfg.MAXMAG_FULL, shift=shift), bool) | \
        (np.asarray(sel.bhb_mask(t, iso, shift=shift), bool) & (g < cfg.MAXMAG_FULL))
    keep = pm & cmd
    Mg = g - (sel.distmod(x, iso) + shift[1])

    fig = plt.figure(figsize=(ps.PAGE, 3.75))
    gs = fig.add_gridspec(2, 3, height_ratios=[0.75, 1])
    ax = fig.add_subplot(gs[0, :])
    ax.scatter(x[keep], y[keep], s=5, c="k", lw=0, rasterized=True)
    xs = np.linspace(*XL, 400)
    ax.plot(xs, cfg.track_value(xs, "phi2"), color=ps.STREAM, lw=1.3, ls="--", label="Li et al. (2021) track")

    trk = d["trk"]
    lo, hi, dlo, dhi = ps.SPUR_BOX
    xb = np.linspace(lo, hi, 50)
    poly = np.r_[np.c_[xb, trk["phi2"](xb) + dlo], np.c_[xb[::-1], trk["phi2"](xb[::-1]) + dhi]]
    ax.add_patch(Polygon(poly, closed=True, fill=False, ec=ps.SPUR, lw=0.8, ls="--"))
    ax.text(0.5 * (lo + hi), trk["phi2"](0.5 * (lo + hi)) + dhi + 0.08, "spur", color=ps.SPUR,
            ha="center", va="bottom", fontsize=8)
    dy = y - cfg.track_value(x, "phi2")  # relative to Li+21 (field / kink estimates below)
    dfit = y - trk["phi2"](x)  # spur box (ps.SPUR_BOX) is relative to the fitted track, as drawn
    band = keep & (dfit > dlo) & (dfit < dhi)
    n = int(np.sum(band & (x > lo) & (x < hi)))
    L = sum(b - a for a, b in ps.CONTROL_PHI1)
    e = np.sum(band & np.any([(x > a) & (x < b) for a, b in ps.CONTROL_PHI1], axis=0)) * (hi - lo) / L
    ax.set_xlim(*XL)
    ax.set_ylim(*YL)
    ax.set_xlabel(ps.PHI1)
    ax.set_ylabel(ps.PHI2)
    ax.legend(loc="upper right", borderaxespad=0.3, frameon=True, framealpha=0.85, edgecolor="none")
    ps.panel_label(ax, "a", bbox=dict(fc="white", ec="none", alpha=0.85, pad=1))

    # PM cuts: CMD-selected stars with PMs
    rng = np.random.default_rng(1)
    f = cmd & has & ~keep
    fi = np.where(f)[0]
    fi = fi if len(fi) < 60000 else rng.choice(fi, 60000, replace=False)
    for k, (c, v, lab, l) in enumerate((("pm1", pm1, ps.MU1, "b"), ("pm2", pm2, ps.MU2, "c"))):
        a = fig.add_subplot(gs[1, k])
        a.scatter(x[fi], v[fi], s=0.3, c=ps.FIELD, lw=0, alpha=0.5, rasterized=True)
        a.scatter(x[keep], v[keep], s=0.8, c=ps.STREAM, lw=0, rasterized=True)
        tr = cfg.track_value(xs, c)
        a.fill_between(xs, tr - PMW, tr + PMW, color=ps.STREAM, alpha=0.18, lw=0)
        a.plot(xs, tr - PMW, color=ps.STREAM, lw=0.5)
        a.plot(xs, tr + PMW, color=ps.STREAM, lw=0.5)
        a.set_xlim(*XL)
        a.set_ylim(tr.min() - 2.5, tr.max() + 2.5)
        a.set_ylabel(lab + " " + ps.MASYR, fontsize=7.5)
        a.set_xlabel(ps.PHI1)
        ps.panel_label(a, l, x=0.05, y=0.95)

    # CMD cut: PM-selected stars in absolute magnitude
    a = fig.add_subplot(gs[1, 2])
    p = pm & ~keep
    a.scatter(gr[p], Mg[p], s=0.6, c=ps.FIELD, lw=0, alpha=0.6, rasterized=True)
    a.scatter(gr[keep], Mg[keep], s=1.2, c=ps.STREAM, lw=0, rasterized=True)
    Mi = np.asarray(iso["abs_mag1"], float)
    ci = Mi - np.asarray(iso["abs_mag2"], float) + shift[0]
    for s in (-1, 1):
        a.plot(ci + s * cfg.CMD_BASE_TOL, Mi, color=ps.STREAM, lw=0.6)
    bx, by = cfg.BHB_COLOR, cfg.BHB_ABS_G
    a.add_patch(Rectangle((bx[0] + shift[0], by[0]), bx[1] - bx[0], by[1] - by[0], fill=False, ec=ps.STREAM, lw=0.6))
    a.text(bx[0] + shift[0] + 0.02, by[0] - 0.1, "BHB", fontsize=6.5, color=ps.STREAM, va="bottom")
    a.set_xlim(-0.45, 1.0)
    a.set_ylim(5.0, -1.0)
    a.set_xlabel(r"$(g-r)_0$")
    a.set_ylabel(r"$M_g = g_0 - {\rm DM}(\phi_1)$", fontsize=7.5)
    ps.panel_label(a, "d", x=0.95, ha="right")

    kink = keep & (x > -13) & (x < -9.5) & (dy > 0.6) & (dy < 2.0)
    kc = keep & (((x > -16.5) & (x < -13)) | ((x > -9.5) & (x < -6))) & (dy > 0.6) & (dy < 2.0)
    # contamination: density of passing stars far from the track (|dphi2| > 1.5) scaled to the |dphi2| < 0.5 strip
    gx, gy = np.meshgrid(np.linspace(*cfg.PHI1_LIM, 681), np.linspace(*cfg.PHI2_LIM, 301))
    gdy = np.abs(gy - cfg.track_value(gx, "phi2"))
    cell = np.diff(cfg.PHI1_LIM)[0] * np.diff(cfg.PHI2_LIM)[0] / gx.size
    a_off, a_on = np.sum(gdy > 1.5) * cell, np.sum(gdy < 0.5) * cell
    n_off, n_on = np.sum(keep & (np.abs(dy) > 1.5)), np.sum(keep & (np.abs(dy) < 0.5))
    bkg = n_off / a_off
    print(f"fig13 PMW={PMW}: field {bkg:.2f} stars/deg2 ({n_off} in {a_off:.0f} deg2); |dphi2|<0.5 strip: {n_on} stars, "
          f"expected field {bkg * a_on:.0f}, excess {n_on - bkg * a_on:.0f} (purity {(n_on - bkg * a_on) / n_on:.2f})")
    print(f"fig13: region {len(t)} stars; PM-selected {pm.sum()}, CMD-selected {cmd.sum()}, both {keep.sum()}; "
          f"spur box {n} vs {e:.2f} expected ({(n - e) / np.sqrt(e):.2f} sigma); "
          f"kink area (-13<phi1<-9.5, 0.6-2.0 above Li track) {kink.sum()} vs {kc.sum() * 3.5 / 7:.1f} from neighbours")
    if os.environ.get("FIG13_NOSAVE"):
        return
    ps.save(fig, "fig13_simple_cut_full" + ("" if PMW == 0.25 else f"_pm{PMW:g}".replace(".", "p")))


if __name__ == "__main__":
    main()
