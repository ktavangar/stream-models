"""Figure gd1_aau (fig:gd1_aau): high-probability members of AAU (top) and GD-1 (bottom) near
each stream's spur, on the same physical scale.

AAU: Stage 4 full-DES base run (Gaia DR4 + DES), members_full.fits, p_stream + p_off > 0.5;
spur members (paper_style spur_mem: p_stream + p_off > 0.5 in the spur region,
PHI1_WIN and phi2 - track > 0.4 deg; with PMs, like the plotted members) in the spur colour. GD-1: Tavangar & Price-Whelan (2025)
catalog, <repo>/data/gd1_tbl_with_memb_prob.fits, memb_prob > 0.5.
Physical scale: each stream is projected at a single distance, its distance at the spur centre
(AAU: the Li+21 distance modulus at the spur centre, without the fitted dm_offset, as in Fig. 3; GD-1: the Valluri+24 distance-modulus polynomial at
phi1 = -30). x = (phi1 - phi1_spur) d, y = phi2 d (small-angle), with equal kpc/inch in x and y
and the same kpc spans in both panels; phi1 is the top axis of each panel."""
import sys

import numpy as np
import astropy.table as at
import matplotlib.pyplot as plt

import paper_style as ps

DEG = np.pi / 180
XSPAN = (-2.5, 2.1)          # kpc along the stream from the spur centre
YSPAN = 1.25                # kpc, total height of each panel
AAU_SPUR, GD1_SPUR = 5.8, -33.0
GD1_CAT = ps.ROOT / "data" / "gd1_tbl_with_memb_prob.fits"


def gd1_distance(phi1):
    import gd1_reference as g
    a, b, c = g.DISTMOD_COEFFS
    return 10 ** ((a * phi1**2 + b * phi1 + c) / 5 - 2), g


def panel(ax, x, y, phi1c, d, trk, ylim_c, name, letter, spur=None, sub=None, lift=0.04):
    k = d * DEG
    X, Y = (x - phi1c) * k, y * k
    w = (X > XSPAN[0] - 0.2) & (X < XSPAN[1] + 0.2)
    ax.scatter(X[w], Y[w], s=4, c="k", lw=0, rasterized=True)
    if sub is not None:
        ax.scatter(X[w & sub], Y[w & sub], s=9, c=ps.SPUR, marker="D", lw=0, zorder=3,
                   label="spur members")
    xs = np.linspace(phi1c + XSPAN[0] / k - 1, phi1c + XSPAN[1] / k + 1, 300)
    ax.plot((xs - phi1c) * k, trk(xs) * k, color=ps.STREAM, lw=0.8, ls="--", zorder=1)
    ax.set_xlim(*XSPAN)
    ax.set_ylim(ylim_c - YSPAN / 2, ylim_c + YSPAN / 2)
    # ax.set_aspect("equal")
    ax.tick_params(axis="x", which="both", top=False)  # top axis shows phi1 only, no mirrored kpc ticks (Kiyan 2026-12-09)
    sec = ax.secondary_xaxis("top", functions=(lambda u: u / k + phi1c, lambda p: (p - phi1c) * k))
    sec.set_xlabel(ps.PHI1, fontsize=8, labelpad=2)
    sec.tick_params(labelsize=7, direction="in")
    ax.text(0.985, 0.06, f"{name}, $d={d+1e-2:.1f}$ kpc", transform=ax.transAxes, ha="right", va="bottom", fontsize=8,
            bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.5))
    ps.panel_label(ax, letter, y=0.92)
    if spur is not None:
        x0, y0 = (spur[0] - phi1c) * k, spur[1] * k
        # ax.annotate("spur", xy=(x0, y0 + lift), xytext=(x0, y0 + lift + 0.15), ha="center", va="bottom", fontsize=7.5,
                    # arrowprops=dict(arrowstyle="-|>", lw=0.6, color="k", shrinkA=1, shrinkB=1, mutation_scale=6))
    ax.set_ylabel(r"$\phi_2\,d$ [kpc]")
    return int(np.sum((X > XSPAN[0]) & (X < XSPAN[1]) & (Y > ylim_c - YSPAN / 2) & (Y < ylim_c + YSPAN / 2)))


def main():
    ps.setup()
    d = ps.load_full_run()
    ps._import_aau()
    import aau_config as cfg
    xa, ya = d["x"], d["y"]
    pa = d["ps"] + d["po"]
    ma, oa = (pa > ps.P) & d['has'], d["spur_mem"] & d['has']  # p_stream + p_off > 0.5 in the spur region (Kiyan 2026-12-09)
    # Li+21 distance at the spur centre: the notebook-1 distance-modulus polynomial without the fitted
    # IsochroneCMD dm_offset, which is taken as an isochrone correction (as Fig. 3; Kiyan, 2026-12-09).
    # ps.load_model("base")["spur_dist"] includes that offset (~1.1 kpc farther).
    M = ps.load_model("base")
    iso, _, sel = ps.isochrone_and_shift(d["ds"])
    da = float(10 ** ((sel.distmod(float(M["spur_phi1c"]), iso) + 5) / 5) / 1e3)

    dg, g = gd1_distance(GD1_SPUR)
    t = at.Table.read(GD1_CAT)
    mg = np.asarray(t["memb_prob"], float) > 0.5
    gd1_sp = (np.asarray(t["memb_prob"], float) > 0.5) & (t['phi2'] > 0.75) & (t['phi1'] > -42)
    xg, yg = np.asarray(t["phi1"], float)[mg], np.asarray(t["phi2"], float)[mg]
    xgd1_sp, ygd1_sp = np.asarray(t["phi1"], float)[gd1_sp], np.asarray(t["phi2"], float)[gd1_sp]

    fig, axes = plt.subplots(1, 2, figsize=(ps.PAGE, 1.5))
    sp_a = (AAU_SPUR, float(np.median(ya[oa & (xa > ps.PHI1_WIN[0]) & (xa < ps.PHI1_WIN[1])])))
    na = panel(axes[0], xa[ma], ya[ma], AAU_SPUR, da, d["trk"]["phi2"], 0.30,
               "AAU", "a", spur=sp_a, sub=oa[ma], lift=0.15)
    axes[0].legend(loc="upper right", fontsize=7, handletextpad=0.2, borderaxespad=0.3)
    axes[0].set_xlabel(r"$(\phi_1-\phi_{1,{\rm spur}})\,d$ [kpc]")
    sp_g = (-33.0, float(np.median(yg[(xg > -42) & (xg < -25) & (yg - g.track_value(xg, "phi2") > 0.75)])))
    ng = panel(axes[1], xg, yg, GD1_SPUR, dg, lambda q: g.track_value(q, "phi2"), 0.05,
               "GD-1", "b", spur=sp_g, sub=gd1_sp[mg], lift=0.1)
    axes[1].set_ylim(-0.4, 0.4)
    axes[1].set_xlabel(r"$(\phi_1-\phi_{1,{\rm spur}})\,d$ [kpc]")
    fig.subplots_adjust(hspace=0.7)
    ka, kg = da * DEG, dg * DEG
    print(f"gd1_aau: AAU d={da:.2f} kpc ({ka*1e3:.0f} pc/deg), phi1 window {AAU_SPUR+XSPAN[0]/ka:.1f}..{AAU_SPUR+XSPAN[1]/ka:.1f}, "
          f"{na} members shown ({ma.sum()} total, {oa.sum()} off-track); spur centre {sp_a}")
    print(f"gd1_aau: GD-1 d={dg:.2f} kpc ({kg*1e3:.0f} pc/deg), phi1 window {GD1_SPUR+XSPAN[0]/kg:.1f}..{GD1_SPUR+XSPAN[1]/kg:.1f}, "
          f"{ng} members shown ({mg.sum()} total); spur marker {sp_g}")
    ps.save(fig, "gd1_aau")


if __name__ == "__main__":
    main()
