"""
Sample selection for the two AAU data sets.

This replaces the CATS steps used for GD-1 (pawprint, rough_pm_poly,
Isochrone.simpleSln, ProperMotionSelection). CATS has no AAU entry, its
galstreams pawprint comes out with zero width for the Li+21 tracks (their
stored track widths are ~1e-15 deg), and it can only use one galstreams track
while AAU needs two (ATLAS + Aliqa Uma, with the kink). The logic below is the
same idea, written out explicitly:

* on-sky corridor: |phi2 - track(phi1)| < ON_SKY_HALF_WIDTH
* rough PM box: galstreams PM track range +/- PM_BOX_BUFFER (like rough_pm_poly)
* stream PM selection: |pm - track(phi1)| < sqrt(PM_TOL^2 + (PM_NSIG err)^2)
* CMD: isochrone ridge line at the track distance modulus, with tolerance
  sqrt(CMD_BASE_TOL^2 + (CMD_SCALE_ERR sigma_gr)^2) (like simpleSln), plus a
  BHB box. As in CATS (and the Jhelum / Phoenix / Pal 5 / Jet pipelines), the
  isochrone is first shifted in colour and magnitude to match the stream
  (measure_cmd_shift_aau; CMD_SHIFT_MODE in aau_config).

``build_dataset(tbl, "gaia20p5")`` / ``build_dataset(tbl, "full")`` return the
run/bkg/stream tables used by the SVI notebooks.
"""

from __future__ import annotations

import json
import pickle

import numpy as np
from scipy.interpolate import interp1d

import aau_config as cfg


# -----------------------------------------------------------------------------
# Isochrone + distance modulus
# -----------------------------------------------------------------------------
def load_isochrone(path=None):
    path = cfg.ISOCHRONE_FILE if path is None else path  # read cfg at call time (notebook autoreload)
    with open(path) as f:
        meta = json.load(f)
    return meta


def distmod(phi1, iso_meta):
    return np.polyval(iso_meta["distmod_coeffs"], np.asarray(phi1, dtype=float))


def iso_color_at(abs_g, iso_meta):
    """Ridge-line (g-r)_0 at absolute g, NaN outside the track."""
    M = np.asarray(iso_meta["abs_mag1"])
    col = M - np.asarray(iso_meta["abs_mag2"])
    f = interp1d(M, col, bounds_error=False, fill_value=np.nan)
    return f(np.asarray(abs_g, dtype=float))


# -----------------------------------------------------------------------------
# Masks
# -----------------------------------------------------------------------------
def object_mask(tbl, objects=None):
    """False within the mask radius of any object in cfg.MASK_OBJECTS."""
    objects = cfg.MASK_OBJECTS if objects is None else objects
    ra = np.deg2rad(np.asarray(tbl["ra"], dtype=float))
    dec = np.deg2rad(np.asarray(tbl["dec"], dtype=float))
    keep = np.ones(len(ra), dtype=bool)
    for ra0, dec0, rad in objects.values():
        r0, d0 = np.deg2rad(ra0), np.deg2rad(dec0)
        cos_sep = np.sin(dec) * np.sin(d0) + np.cos(dec) * np.cos(d0) * np.cos(ra - r0)
        keep &= cos_sep < np.cos(np.deg2rad(rad))
    return keep


def region_mask(tbl):
    return (
        (tbl["phi1"] > cfg.PHI1_LIM[0]) & (tbl["phi1"] < cfg.PHI1_LIM[1])
        & (tbl["phi2"] > cfg.PHI2_LIM[0]) & (tbl["phi2"] < cfg.PHI2_LIM[1])
        & object_mask(tbl)
    )


def on_sky_mask(tbl, half_width=None):
    half_width = cfg.ON_SKY_HALF_WIDTH if half_width is None else half_width  # read cfg at call time (notebook autoreload)
    dphi2 = np.asarray(tbl["phi2"]) - cfg.track_value(tbl["phi1"], "phi2")
    return np.abs(dphi2) < half_width


def pm_box():
    seg = cfg.TRACK["segments"]
    pm1 = np.concatenate([seg["ATLAS"]["pm1"], seg["AliqaUma"]["pm1"]])
    pm2 = np.concatenate([seg["ATLAS"]["pm2"], seg["AliqaUma"]["pm2"]])
    b = cfg.PM_BOX_BUFFER
    return (pm1.min() - b, pm1.max() + b), (pm2.min() - b, pm2.max() + b)


def has_pm_mask(tbl):
    return np.isfinite(np.asarray(tbl["pm_phi1_cosphi2_unrefl"], dtype=float)) & np.isfinite(
        np.asarray(tbl["pm_phi2_unrefl"], dtype=float)
    )


def pm_box_mask(tbl):
    (a1, b1), (a2, b2) = pm_box()
    pm1 = np.asarray(tbl["pm_phi1_cosphi2_unrefl"], dtype=float)
    pm2 = np.asarray(tbl["pm_phi2_unrefl"], dtype=float)
    with np.errstate(invalid="ignore"):
        return (pm1 > a1) & (pm1 < b1) & (pm2 > a2) & (pm2 < b2)


def pm_track_half_width(err, tol=None, nsig=None):
    """Half width of the per-star PM-track selection, sqrt(tol^2 + (nsig err)^2)."""
    tol = cfg.PM_TOL if tol is None else tol  # read cfg at call time (notebook autoreload)
    nsig = cfg.PM_NSIG if nsig is None else nsig  # read cfg at call time (notebook autoreload)
    return np.sqrt(tol**2 + (nsig * np.asarray(err, dtype=float)) ** 2)


def pm_track_mask(tbl, tol=None, nsig=None):
    tol = cfg.PM_TOL if tol is None else tol  # read cfg at call time (notebook autoreload)
    nsig = cfg.PM_NSIG if nsig is None else nsig  # read cfg at call time (notebook autoreload)
    phi1 = np.asarray(tbl["phi1"])
    out = np.ones(len(tbl), dtype=bool)
    for col, err, key in [("pm_phi1_cosphi2_unrefl", "pm1_error", "pm1"),
                          ("pm_phi2_unrefl", "pm2_error", "pm2")]:
        d = np.asarray(tbl[col], dtype=float) - cfg.track_value(phi1, key)
        with np.errstate(invalid="ignore"):
            out &= np.abs(d) < pm_track_half_width(tbl[err], tol, nsig)
    return out


def cmd_mask(tbl, iso_meta, maxmag, minmag=None,
             base_tol=None, scale_err=None, shift=(0.0, 0.0)):
    """Hard isochrone cut. shift = (dcolor, dmag): the isochrone is moved by
    dcolor in (g-r)_0 and by dmag in distance modulus (IsochroneCMD's
    color_offset / dm_offset convention)."""
    minmag = cfg.CMD_MINMAG if minmag is None else minmag  # read cfg at call time (notebook autoreload)
    base_tol = cfg.CMD_BASE_TOL if base_tol is None else base_tol  # read cfg at call time (notebook autoreload)
    scale_err = cfg.CMD_SCALE_ERR if scale_err is None else scale_err  # read cfg at call time (notebook autoreload)
    dcol, dmag = (float(v) for v in shift)
    g0 = np.asarray(tbl["g_0"], dtype=float)
    gr = g0 - np.asarray(tbl["r_0"], dtype=float)
    sig_gr = np.hypot(np.asarray(tbl["g_0_err"], dtype=float), np.asarray(tbl["r_0_err"], dtype=float))
    sig_gr = np.nan_to_num(sig_gr, nan=0.1)
    dm = distmod(tbl["phi1"], iso_meta) + dmag
    iso_gr = iso_color_at(g0 - dm, iso_meta) + dcol
    tol = np.sqrt(base_tol**2 + (scale_err * sig_gr) ** 2)
    with np.errstate(invalid="ignore"):
        return (np.abs(gr - iso_gr) < tol) & (g0 > minmag) & (g0 < maxmag)


def bhb_mask(tbl, iso_meta, shift=(0.0, 0.0)):
    """BHB box in absolute g / colour, moved by the same (dcolor, dmag) shift."""
    dcol, dmag = (float(v) for v in shift)
    g0 = np.asarray(tbl["g_0"], dtype=float)
    gr = g0 - np.asarray(tbl["r_0"], dtype=float) - dcol
    Mg = g0 - distmod(tbl["phi1"], iso_meta) - dmag
    return (Mg > cfg.BHB_ABS_G[0]) & (Mg < cfg.BHB_ABS_G[1]) & (gr > cfg.BHB_COLOR[0]) & (gr < cfg.BHB_COLOR[1])


# Isochrone shift before the hard cut (the CATS correct_isochrone step).
# Ported 2026-12-02 from jet/jet_select.py (= Jhelum's Gaussian-kernel version
# plus the Pal 5 / Jet additions: distance-corrected Hess diagrams for the plot,
# grid-edge check, rounding). AAU has no progenitor: core_mask selects nothing.
# -----------------------------------------------------------------------------
def _net_median(x_on, x_side, w_side, half=0.2, step=0.005):
    """Background-subtracted median of x within +-half: the point where the
    cumulative (on - weighted sideband) histogram reaches half its total."""
    edges = np.arange(-half, half + step / 2, step)
    h = np.histogram(x_on, edges)[0] - np.histogram(x_side, edges, weights=w_side)[0]
    c = np.cumsum(np.clip(h, 0, None))
    if c[-1] <= 0:
        return np.nan
    return float(np.interp(0.5 * c[-1], c, edges[1:]))


def core_mask(tbl, radius=None):
    """AAU has no progenitor: no star is in a "core" (kept so the AAU code
    path of measure_cmd_shift(exclude_core=True) still runs)."""
    return np.zeros(len(tbl), dtype=bool)


def measure_cmd_shift(tbl, iso_meta, exclude_core=False, subtract_background=True, verbose=True, n_boot=None,
                      seed=1):
    """
    Measure the (dcolor, dmag) shift of the isochrone that best matches the
    stream stars, before any CMD cut (cats.CMD.Isochrone.correct_isochrone,
    background-subtracted and on a finer grid). Same method as
    jhelum_select.measure_cmd_shift:

    Sample: stars with Gaia PMs inside the region and object masks (and, with
    exclude_core, outside CMD_SHIFT_CORE_RADIUS of the cluster), with g0 in
    CMD_SHIFT_G_RANGE, within CMD_SHIFT_PM_WINDOW of the Li+21 PM track in
    each PM coordinate (a box; no re-centring, see the comments in the code). On-track: |phi2 - track| < CMD_SHIFT_ONTRACK_HW.
    Background: the same cuts in the CONTAM_SIDEBAND sidebands, each star
    weighted by the on/sideband unmasked area of its 2-deg phi1 bin.

    Statistic: for every (dcolor, dmag) on the CMD_SHIFT_COLOR_GRID x
    CMD_SHIFT_MAG_GRID grid, each star adds
    w exp(-0.5 ((g-r)_0 - [iso(g_0 - DM(phi1) - dmag) + dcolor])^2 / s^2), with
    s = sqrt(sigma_gr^2 + CMD_SHIFT_KERNEL_FLOOR^2), w = +1 on-track and
    -(area ratio) in the sidebands. DM(phi1) is the per-star distance modulus
    from the isochrone polynomial, so the AAU distance gradient is taken out.
    The shift is the grid maximum; a bootstrap gives the spread.

    subtract_background: False sets every sideband weight to 0, i.e. the score uses
    the on-track stars only (no background subtraction). For AAU this gives the same
    shift as the sideband-subtracted measurement (checked 2026-12-06), so
    measure_cmd_shift_aau uses False.

    Raises ValueError if |dcolor| > CMD_SHIFT_MAX[0] or |dmag| > CMD_SHIFT_MAX[1].
    """
    n_boot = cfg.CMD_SHIFT_N_BOOT if n_boot is None else n_boot
    reg = np.asarray(region_mask(tbl), dtype=bool) & has_pm_mask(tbl)
    if exclude_core:
        reg &= ~core_mask(tbl)
    p1 = np.asarray(tbl["phi1"], dtype=float)
    g = np.asarray(tbl["g_0"], dtype=float)
    gr = g - np.asarray(tbl["r_0"], dtype=float)
    dphi2 = np.asarray(tbl["phi2"], dtype=float) - cfg.track_value(p1, "phi2")
    r1 = np.asarray(tbl["pm_phi1_cosphi2_unrefl"], dtype=float) - cfg.track_value(p1, "pm1")
    r2 = np.asarray(tbl["pm_phi2_unrefl"], dtype=float) - cfg.track_value(p1, "pm2")
    hw, sb, R = cfg.CMD_SHIFT_ONTRACK_HW, cfg.CONTAM_SIDEBAND, cfg.CMD_SHIFT_PM_WINDOW
    glo, ghi = cfg.CMD_SHIFT_G_RANGE
    with np.errstate(invalid="ignore"):
        base = reg & (g > glo) & (g < ghi)
        on_sky = np.abs(dphi2) < hw
        side_sky = (np.abs(dphi2) > sb[0]) & (np.abs(dphi2) < sb[1])
        # PM window centred on the Li+21 PM track.
        # Box window: within R of the track in each PM coordinate separately.
        # (A circular window, np.hypot(r1, r2) < R, is the other way to do this.)
        win = (np.abs(r1) < R) & (np.abs(r2) < R)
    on = base & win & on_sky
    side = base & win & side_sky

    if subtract_background:
        edges = np.arange(cfg.PHI1_LIM[0], cfg.PHI1_LIM[1] + 2.0 - 1e-9, 2.0)
        edges[-1] = min(edges[-1], cfg.PHI1_LIM[1])
        a_on = unmasked_area(edges, -hw, hw)
        a_side = unmasked_area(edges, sb[0], sb[1]) + unmasked_area(edges, -sb[1], -sb[0])
        ratio = np.where(a_side > 0, a_on / np.where(a_side > 0, a_side, 1.0), 0.0)
        ib = np.clip(np.searchsorted(edges, p1[side], side="right") - 1, 0, len(ratio) - 1)
        w_side = ratio[ib]
    else: w_side = np.zeros(int(side.sum()))

    cgrid = np.arange(cfg.CMD_SHIFT_COLOR_GRID[0], cfg.CMD_SHIFT_COLOR_GRID[1] + 1e-9, cfg.CMD_SHIFT_COLOR_GRID[2])
    mgrid = np.arange(cfg.CMD_SHIFT_MAG_GRID[0], cfg.CMD_SHIFT_MAG_GRID[1] + 1e-9, cfg.CMD_SHIFT_MAG_GRID[2])
    dm_all = distmod(p1, iso_meta)
    dm_on, dm_side = dm_all[on], dm_all[side]
    # get residual of each star relative to the theoretical isochrone in g-r
    res_on = [gr[on] - iso_color_at(g[on] - dm_on - m, iso_meta) for m in mgrid]
    res_side = [gr[side] - iso_color_at(g[side] - dm_side - m, iso_meta) for m in mgrid]

    # set the width of each stars Gaussian kernel in the color direction
    sig = np.nan_to_num(np.hypot(np.asarray(tbl["g_0_err"], dtype=float),
                                 np.asarray(tbl["r_0_err"], dtype=float)), nan=0.1)
    # set a floor for the kernel width if you don't want bright stars to count too much
    s_on = np.hypot(sig[on], cfg.CMD_SHIFT_KERNEL_FLOOR)
    s_side = np.hypot(sig[side], cfg.CMD_SHIFT_KERNEL_FLOOR)

    def _score(idx_on=None, idx_side=None):
        io = slice(None) if idx_on is None else idx_on
        isd = slice(None) if idx_side is None else idx_side
        so, ss, ws = s_on[io], s_side[isd], w_side[isd]
        S = np.zeros((len(mgrid), len(cgrid)))
        for j in range(len(mgrid)):
            xo, xs = res_on[j][io], res_side[j][isd]
            # cut stars whose absolute magnitude lies outside isochrone limits after shift
            fo, fs = np.isfinite(xo), np.isfinite(xs) 
            ko = np.exp(-0.5 * ((xo[fo, None] - cgrid[None, :]) / so[fo, None]) ** 2).sum(axis=0)
            ks = (ws[fs, None] * np.exp(-0.5 * ((xs[fs, None] - cgrid[None, :]) / ss[fs, None]) ** 2)).sum(axis=0)
            S[j] = ko - ks
            # when background_subtraction=False, w_side is 0, which propagates through to make ks=0
        return S

    S = _score()
    jm, ic = np.unravel_index(np.argmax(S), S.shape)
    dcol, dmag = round(float(cgrid[ic]), 6) + 0.0, round(float(mgrid[jm]), 6) + 0.0
    j0 = int(np.argmin(np.abs(mgrid)))
    dcol_at0 = float(cgrid[np.argmax(S[j0])])

    # bootstrapping to get uncertainties on the shift
    rng = np.random.default_rng(seed)
    boots = []
    n_on, n_sd = int(on.sum()), int(side.sum())
    for _ in range(n_boot):
        Sb = _score(rng.integers(0, n_on, n_on), rng.integers(0, n_sd, n_sd))
        jb, cb = np.unravel_index(np.argmax(Sb), Sb.shape)
        boots.append((cgrid[cb], mgrid[jb]))
    boots = np.asarray(boots) if boots else np.zeros((0, 2))

    # diagnostic that splits the sample into magnitude bins and checks color offset in each one

    gbins = np.arange(glo, ghi + 1e-9, 0.5)
    per_bin = []
    for lo, hi in zip(gbins[:-1], gbins[1:]):
        a = (g[on] >= lo) & (g[on] < hi)
        b = (g[side] >= lo) & (g[side] < hi)
        per_bin.append((0.5 * (lo + hi), int(a.sum()), float(w_side[b].sum()),
                        _net_median(res_on[j0][a], res_side[j0][b], w_side[b]),
                        _net_median(res_on[jm][a] - dcol, res_side[jm][b] - dcol, w_side[b]) + dcol))
    per_bin = np.array(per_bin)

    # Hess diagrams for the plot, in distance-corrected g0 (moved to the cluster's
    # distance modulus dm_ref), so stars along the gradient line up
    dm_ref = float(distmod(np.array([cfg.CMD_SHIFT_REF_PHI1]), iso_meta)[0])
    cbins = np.arange(-0.5, 1.3 + 1e-9, 0.02)
    mbins = np.arange(glo - 1.0, ghi + 0.5 + 1e-9, 0.1)
    gcorr = g - dm_all + dm_ref
    h_on, _, _ = np.histogram2d(gr[on], gcorr[on], [cbins, mbins])
    h_side, _, _ = np.histogram2d(gr[side], gcorr[side], [cbins, mbins], weights=w_side)

    out = {
        "color_shift": dcol, "mag_shift": dmag,
        "color_shift_std": float(np.std(boots[:, 0])) if len(boots) else np.nan,
        "mag_shift_std": float(np.std(boots[:, 1])) if len(boots) else np.nan,
        "color_shift_at_dmag0": dcol_at0,
        "score_best": float(S[jm, ic]), "score_unshifted": float(S[j0, np.argmin(np.abs(cgrid))]),
        "n_on": n_on, "n_side": n_sd, "n_bkg_expected": float(w_side.sum()),
        "exclude_core": bool(exclude_core),
        "score": S, "color_grid": cgrid, "mag_grid": mgrid, "boot": boots,
        "per_g_bin": per_bin,  # columns: g0 centre, N on, expected bkg, offset (dmag=0), offset (best dmag)
        "hess_on": h_on, "hess_side_scaled": h_side, "hess_bins": (cbins, mbins), "dm_ref": dm_ref,
    }
    if verbose:
        tag = "without the cluster core" if exclude_core else "whole sample"
        print(f"CMD shift ({tag}): {n_on} on-track, {n_sd} sideband (expected bkg {w_side.sum():.0f}, "
              f"net {n_on - w_side.sum():.0f}); PM window centred on the Li+21 track")
        print(f"  best shift: dcolor = {dcol:+.3f} +- {out['color_shift_std']:.3f}, "
              f"dmag = {dmag:+.2f} +- {out['mag_shift_std']:.2f} "
              f"(kernel score {S[jm, ic]:.1f} vs {out['score_unshifted']:.1f} unshifted); "
              f"colour-only shift at dmag = 0: {dcol_at0:+.3f}")
        print("   g0     N_on   bkg   offset(dmag=0)  offset(best dmag)")
        for r in per_bin:
            print(f"   {r[0]:5.2f} {int(r[1]):5d} {r[2]:6.1f}   {r[3]:+.3f}           {r[4]:+.3f}")
    if abs(dcol) > cfg.CMD_SHIFT_MAX[0] or abs(dmag) > cfg.CMD_SHIFT_MAX[1] \
            or abs(dcol) >= cgrid.max() - 1e-9 or (len(mgrid) > 1 and abs(dmag) >= mgrid.max() - 1e-9):
        msg = (f"measured CMD shift (dcolor {dcol:+.3f}, dmag {dmag:+.2f}) is at/beyond CMD_SHIFT_MAX "
               f"{cfg.CMD_SHIFT_MAX}; check the isochrone / sample, or set CMD_SHIFT_MODE = 'fixed'")
        raise ValueError(msg)
    return out


def measure_cmd_shift_aau(tbl, iso_meta, verbose=True):
    """measure_cmd_shift on the whole sample (AAU has no cluster core). Returns
    the measurement with the same keys as pal5_select.measure_cmd_shift_pal5
    ("with_core" / "without_core" both hold it, "choice" says why), so the
    notebook-2 plot works unchanged."""
    full = measure_cmd_shift(tbl, iso_meta, exclude_core=False, subtract_background=False, verbose=verbose)
    out = dict(full)
    out.update(with_core=full, without_core=full,
               choice="whole sample (AAU has no known progenitor); no sideband subtraction")
    return out


def resolve_cmd_shift(tbl=None, iso_meta=None, measurement=None, mode=None, verbose=True):
    """(dcolor, dmag) for the hard cut, following CMD_SHIFT_MODE. For "measure",
    pass the result of measure_cmd_shift_aau (or tbl to measure here)."""
    mode = cfg.CMD_SHIFT_MODE if mode is None else mode
    if mode == "none":
        return (0.0, 0.0)
    if mode == "fixed":
        return (float(cfg.CMD_COLOR_SHIFT), float(cfg.CMD_MAG_SHIFT))
    if mode == "measure":
        if measurement is None:
            if tbl is None:
                raise ValueError("CMD_SHIFT_MODE = 'measure' needs the combined table")
            measurement = measure_cmd_shift_aau(tbl, load_isochrone() if iso_meta is None else iso_meta,
                                                 verbose=verbose)
        return (float(measurement["color_shift"]), float(measurement["mag_shift"]))
    raise ValueError(f"unknown CMD_SHIFT_MODE {mode!r} (use 'measure', 'fixed' or 'none')")


def dataset_cmd_shift(ds):
    """(cmd_color_shift, cmd_mag_shift) a data set was built with (0, 0 for older files)."""
    c = ds.get("config", {})
    return float(c.get("cmd_color_shift", 0.0)), float(c.get("cmd_mag_shift", 0.0))


# -----------------------------------------------------------------------------
# Data sets
# -----------------------------------------------------------------------------
def apply_rv_window(tbl, max_dev=None):
    """Copy of `tbl` with radial velocities more than `max_dev` km/s from the
    Li+21 track RV (at each star's phi1) set to NaN. The stars themselves are kept."""
    max_dev = cfg.RV_MAX_DEV if max_dev is None else max_dev
    tbl = tbl.copy(copy_data=False)
    if max_dev is None or "radial_velocity" not in tbl.colnames:
        return tbl
    rv = np.array(tbl["radial_velocity"], dtype=float)
    with np.errstate(invalid="ignore"):
        bad = np.isfinite(rv) & (np.abs(rv - cfg.track_value(tbl["phi1"], "rv")) > max_dev)
    rv[bad] = np.nan
    tbl["radial_velocity"] = rv
    if "radial_velocity_error" in tbl.colnames:
        e = np.array(tbl["radial_velocity_error"], dtype=float)
        e[bad] = np.nan
        tbl["radial_velocity_error"] = e
    print(f"RV window +-{max_dev:g} km/s around the Li+21 track: dropped {int(bad.sum())} of "
          f"{int(np.isfinite(rv).sum() + bad.sum())} RVs")
    return tbl


def flow_exclude_mask(tbl, path=None):
    """Stars inside the sky regions excluded from the CMD flow's training sample:
    cfg.FLOW_EXCLUDE_FILE, an npz with phi1_edges, phi2_edges and a boolean `mask`
    (n_phi1, n_phi2) in this pipeline's (phi1, phi2). All False if no file is set."""
    path = getattr(cfg, "FLOW_EXCLUDE_FILE", None) if path is None else path
    out = np.zeros(len(tbl), dtype=bool)
    if not path:
        return out
    f = np.load(path)
    e1, e2, m = f["phi1_edges"], f["phi2_edges"], np.asarray(f["mask"], bool)
    x, y = np.asarray(tbl["phi1"], float), np.asarray(tbl["phi2"], float)
    i = np.searchsorted(e1, x) - 1
    j = np.searchsorted(e2, y) - 1
    ok = (i >= 0) & (i < m.shape[0]) & (j >= 0) & (j < m.shape[1])
    out[ok] = m[i[ok], j[ok]]
    return out


def build_dataset(tbl, which, iso_meta=None, cmd_shift=None, qso_prob_max="config", qso_cache_file="config",
                  qso_cut="config", verbose=True):
    """
    which="gaia20p5": Gaia (DR4) stars with G < GAIA_GMAX (and a DES match), with PMs,
        inside the rough PM box and the CMD selection. This mirrors the 2025
        (Tavangar & Price-Whelan 2025) GD-1 setup.
    which="full": all DES stars with g0 < MAXMAG_FULL inside the CMD selection;
        stars with Gaia PMs must also be inside the rough PM box, stars without
        PMs are kept (missing PMs are handled by the ragged-data model).

    For both: bkg_data = run_data off the on-sky corridor; stream_data = run_data
    on the corridor, with PMs, passing the tighter PM-track selection.

    cmd_shift: (dcolor, dmag) of the isochrone for the CMD cut and the BHB box
    (from resolve_cmd_shift); None = resolve it here from cfg.CMD_SHIFT_MODE
    (which measures it again for "measure"). Pass the same value for both data sets.

    qso_prob_max: drop stars whose Gaia DR4 quasar probability (qso_candidates,
    classprob_dsc_combmod_quasar; aau_data.query_qso_prob) is above this value.
    The archive is queried only for the Gaia stars that pass every other cut, and the
    result is cached in qso_cache_file. "config" = cfg.QSO_PROB_MAX / cfg.QSO_CACHE_FILE;
    None = no query and no cut. Every output table gets a `qso_prob` column (NaN for
    stars without a Gaia source_id or when the cut is off; 0 for Gaia stars not in the
    candidate table).

    qso_cut: which quasar cut removes stars from run_data. "crf4": stars within
    cfg.XMATCH_RADIUS_ARCSEC of a Gaia DR4 CRF4 source (aau_data.load_crf4, matched by
    position); "dsc": qso_prob > qso_prob_max; None: no cut. "config" = cfg.QSO_CUT.
    Every output table gets an `in_crf4` column when the CRF4 list is used.
    """
    if qso_cut == "config":
        qso_cut = getattr(cfg, "QSO_CUT", "dsc")
    if qso_prob_max == "config":
        qso_prob_max = getattr(cfg, "QSO_PROB_MAX", None)
    if qso_cache_file == "config":
        qso_cache_file = getattr(cfg, "QSO_CACHE_FILE", None)
    if iso_meta is None:
        iso_meta = load_isochrone()
    if cmd_shift is None:
        cmd_shift = resolve_cmd_shift(tbl, iso_meta)
    dcolor, dmag = (float(x) for x in cmd_shift)
    tbl = apply_rv_window(tbl)
    reg = region_mask(tbl)
    has_pm = has_pm_mask(tbl)
    sky = on_sky_mask(tbl)

    if which == "gaia20p5":
        G = np.asarray(tbl["phot_g_mean_mag"], dtype=float)
        with np.errstate(invalid="ignore"):
            base = np.asarray(tbl["in_gaia"], dtype=bool) & (G < cfg.GAIA_GMAX) & has_pm
        maxmag = 30.0  # the Gaia G limit is the magnitude limit here
        pm_ok = pm_box_mask(tbl)
    elif which == "full":
        base = np.ones(len(tbl), dtype=bool)
        maxmag = cfg.MAXMAG_FULL
        pm_ok = pm_box_mask(tbl) | ~has_pm
    else:
        raise ValueError(f"unknown data set {which!r}")

    phot = (cmd_mask(tbl, iso_meta, maxmag=maxmag, shift=(dcolor, dmag))
            | (bhb_mask(tbl, iso_meta, shift=(dcolor, dmag)) & (np.asarray(tbl["g_0"]) < maxmag)))
    run = reg & base & pm_ok & phot

    # Gaia DR4 quasar candidates: query only the Gaia stars that passed the cuts above
    qso_prob = np.full(len(tbl), np.nan)
    n_qso = 0
    if qso_prob_max is not None:
        import aau_data
        sid = np.asarray(tbl["source_id"], dtype=np.int64)
        cand = run & (sid > 0)
        q = aau_data.query_qso_prob(sid[cand], cache_file=qso_cache_file, verbose=verbose)
        lookup = dict(zip(np.asarray(q["source_id"], dtype=np.int64), np.asarray(q["qso_prob"], dtype=float)))
        qso_prob[cand] = [lookup.get(x, 0.0) for x in sid[cand]]
        if qso_cut == "dsc":
            with np.errstate(invalid="ignore"):
                is_qso = qso_prob > qso_prob_max
            n_qso = int(np.sum(run & is_qso))
            run &= ~is_qso
    tbl["qso_prob"] = qso_prob
    if qso_cut == "crf4":
        import aau_data
        in_crf4 = np.zeros(len(tbl), dtype=bool)
        in_crf4[run] = aau_data.crf4_match(np.asarray(tbl["ra"])[run], np.asarray(tbl["dec"])[run],
                                           aau_data.load_crf4(verbose=verbose))
        tbl["in_crf4"] = in_crf4
        n_qso = int(np.sum(in_crf4))
        run &= ~in_crf4
    elif qso_cut not in ("dsc", None):
        raise ValueError(f"unknown qso_cut {qso_cut!r}")

    bkg = run & ~sky
    stream = run & sky & has_pm & pm_track_mask(tbl)
    # training sample of the background CMD flow (notebook 3): bkg_data minus the sky
    # regions in cfg.FLOW_EXCLUDE_FILE (stream overdensities off the corridor), if set
    flow = bkg & ~flow_exclude_mask(tbl) if which == "full" else bkg

    out = {
        "which": which,
        "run_data": tbl[run],
        "bkg_data": tbl[bkg],
        "flow_data": tbl[flow],
        "stream_data": tbl[stream],
        "config": {
            "PHI1_LIM": cfg.PHI1_LIM, "PHI2_LIM": cfg.PHI2_LIM, "RV_MAX_DEV": cfg.RV_MAX_DEV,
            "ON_SKY_HALF_WIDTH": cfg.ON_SKY_HALF_WIDTH, "PM_BOX": pm_box(),
            "maxmag": maxmag, "GAIA_GMAX": cfg.GAIA_GMAX,
            "CMD_SHIFT_MODE": cfg.CMD_SHIFT_MODE, "cmd_color_shift": dcolor, "cmd_mag_shift": dmag,
            "QSO_CUT": qso_cut, "QSO_PROB_MAX": qso_prob_max, "n_qso_removed": n_qso,
            "iso_age_gyr": iso_meta.get("age_gyr"), "iso_feh": iso_meta.get("feh"),
            "distmod_coeffs": list(iso_meta["distmod_coeffs"]),
        },
    }
    if verbose:
        r = out["run_data"]
        print(f"[{which}] run: {run.sum()} ({np.sum(has_pm[run])} with PMs, "
              f"{np.isfinite(np.asarray(r['radial_velocity'], dtype=float)).sum()} with RVs) | "
              f"bkg: {bkg.sum()} | stream: {stream.sum()} | CMD shift colour {dcolor:+.3f}, mag {dmag:+.2f}"
              + ({"crf4": f" | quasar cut (CRF4) removed {n_qso}",
                  "dsc": f" | quasar cut (DSC P > {qso_prob_max}) removed {n_qso}"}.get(qso_cut, "")))
    return out


# -----------------------------------------------------------------------------
# Contamination estimate from sidebands (starting value for Stage 2)
# -----------------------------------------------------------------------------
def unmasked_area(phi1_edges, dphi2_lo, dphi2_hi, step=0.02):
    """Area (deg^2) in each phi1 bin between track + dphi2_lo and track + dphi2_hi
    that is inside PHI2_LIM and outside the MASK_OBJECTS holes (phi1-phi2 plane,
    no cos(phi2) factor, same as the corridor/sideband counts)."""
    import astropy.coordinates as coord
    import astropy.units as u

    fr = cfg.get_stream_frame()
    out = []
    for a, b in zip(phi1_edges[:-1], phi1_edges[1:]):
        x = np.arange(a + step / 2, b, step)
        dy = np.arange(dphi2_lo + step / 2, dphi2_hi, step)
        X, DY = np.meshgrid(x, dy)
        Y = cfg.track_value(X, "phi2") + DY
        ok = (Y > cfg.PHI2_LIM[0]) & (Y < cfg.PHI2_LIM[1])
        if cfg.MASK_OBJECTS:
            c = coord.SkyCoord(phi1=X.ravel() * u.deg, phi2=(cfg.PHI2_SIGN * Y).ravel() * u.deg,
                               frame=fr).icrs
            ok &= object_mask({"ra": c.ra.deg, "dec": c.dec.deg}).reshape(X.shape)
        out.append(ok.sum() * step**2)
    return np.asarray(out)


def sideband_contamination(ds, sideband=None, phi1_bin=5.0, verbose=True):
    """Expected number of background stars in stream_data: run_data stars with
    PMs that pass the same PM-track selection but sit in the phi2 sidebands
    (sideband[0] < |phi2 - track| < sideband[1]), scaled by the corridor /
    sideband area in each phi1 bin (region edges and object masks included)."""
    sb = cfg.CONTAM_SIDEBAND if sideband is None else sideband
    run = ds["run_data"]
    hw = cfg.ON_SKY_HALF_WIDTH
    p1 = np.asarray(run["phi1"], dtype=float)
    d = np.asarray(run["phi2"], dtype=float) - cfg.track_value(p1, "phi2")
    side = has_pm_mask(run) & pm_track_mask(run) & (np.abs(d) > sb[0]) & (np.abs(d) < sb[1])
    edges = np.arange(cfg.PHI1_LIM[0], cfg.PHI1_LIM[1] + phi1_bin - 1e-9, phi1_bin)
    edges[-1] = min(edges[-1], cfg.PHI1_LIM[1])
    a_corr = unmasked_area(edges, -hw, hw)
    a_side = unmasked_area(edges, sb[0], sb[1]) + unmasked_area(edges, -sb[1], -sb[0])
    n_side = np.histogram(p1[side], edges)[0]
    with np.errstate(invalid="ignore", divide="ignore"):
        n_exp = np.where(a_side > 0, n_side * a_corr / a_side, np.nan)
    n_stream = len(ds["stream_data"])
    total = float(np.nansum(n_exp))
    frac = total / max(n_stream, 1)
    if verbose:
        print(f"sideband estimate: ~{total:.0f} background stars in stream_data "
              f"({100 * frac:.1f}% of {n_stream})")
    return {"phi1_edges": edges, "n_expected": n_exp, "total": total, "fraction": frac, "sideband": sb}


def save_dataset(ds, path=None):
    path = cfg.DATASET_FILES[ds["which"]] if path is None else path
    with open(path, "wb") as f:
        pickle.dump(ds, f)
    print(f"wrote {path}")


def load_dataset(which, path=None):
    path = cfg.DATASET_FILES[which] if path is None else path
    with open(path, "rb") as f:
        return pickle.load(f)
