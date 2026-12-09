"""
Mock AAU data for an end-to-end smoke test of the notebooks (no network).

Writes raw "Gaia" and "DES" FITS files with the same columns the real queries
return (into cfg.RAW_DIR) and a rough isochrone json (cfg.ISOCHRONE_FILE), so
notebooks 2 -> 5 can run unchanged. Point it at a scratch folder:

    AAU_WORK_DIR=/tmp/aau_mock python tests/make_mock_aau.py
    AAU_WORK_DIR=/tmp/aau_mock AAU_SMOKE_TEST=1 jupyter nbconvert --execute ...

The mock is a uniform-ish background with two broad color populations, a
stream along the Li+21 track (with the kink) drawn from the mock isochrone, and
a small off-track spur. It is only meant to exercise the code, not to look like
AAU in detail.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import astropy.coordinates as coord  # noqa: E402
import astropy.table as at  # noqa: E402
import astropy.units as u  # noqa: E402
import numpy as np  # noqa: E402

import aau_config as cfg  # noqa: E402
import aau_isochrone as aiso  # noqa: E402

rng = np.random.default_rng(1234)


def mag_err(m, m5=24.0):
    return 0.004 + 0.06 * 10 ** (0.4 * (m - m5))


def gaia_pm_err(G):
    return 0.02 * 10 ** (0.28 * (G - 15.0))


def sample_background(n):
    # the download box, in the Li+21 frame (QUERY_* limits are in the flipped frame)
    phi1 = rng.uniform(-cfg.QUERY_PHI1_LIM[1], -cfg.QUERY_PHI1_LIM[0], n)
    phi2 = rng.uniform(*cfg.QUERY_PHI2_LIM, n)  # query frame phi2 -> -phi2, then PHI2_SIGN = -1
    # g: number counts rising towards faint mags, 16 < g < 24.2
    u_ = rng.uniform(size=n)
    a = 0.3 * np.log(10)
    lo, hi = 16.0, 24.2
    g = np.log(np.exp(a * lo) + u_ * (np.exp(a * hi) - np.exp(a * lo))) / a
    halo = rng.uniform(size=n) < 0.4
    gr = np.where(halo, rng.normal(0.32, 0.08, n), rng.normal(0.9, 0.3, n))
    # proper motions in the stream frame (two broad populations, with a gradient)
    pm1 = np.where(halo, rng.normal(0.5, 1.5, n), rng.normal(2.0 + 0.03 * phi1, 2.5, n))
    pm2 = np.where(halo, rng.normal(-0.3, 1.5, n), rng.normal(-1.5, 2.5, n))
    return dict(phi1=phi1, phi2=phi2, g=g, r=g - gr, pm1=pm1, pm2=pm2)


def sample_stream(n, spur=False):
    mass_lo, mass_hi = 0.35, 0.82
    # Kroupa-like (alpha = 2.3) masses
    a = -1.3
    u_ = rng.uniform(size=n)
    mass = (mass_lo**a + u_ * (mass_hi**a - mass_lo**a)) ** (1 / a)
    tm, tM1, tM2 = aiso.mock_track()
    Mg = np.interp(mass, tm, tM1)
    Mr = np.interp(mass, tm, tM2)
    if spur:
        phi1 = rng.normal(-5.0, 1.0, n)
        phi2 = cfg.track_value(phi1, "phi2") + 1.0 + rng.normal(0, 0.15, n)
    else:
        phi1 = rng.uniform(-20.5, 12.5, n)
        phi2 = cfg.track_value(phi1, "phi2") + rng.normal(0, 0.2, n)
    dm = 5 * np.log10(cfg.track_value(phi1, "distance_kpc") * 1e3) - 5
    pm1 = cfg.track_value(phi1, "pm1") + rng.normal(0, 0.04, n)
    pm2 = cfg.track_value(phi1, "pm2") + rng.normal(0, 0.04, n)
    return dict(phi1=phi1, phi2=phi2, g=Mg + dm, r=Mr + dm, pm1=pm1, pm2=pm2)


def main(n_bkg=150_000, n_stream=8_000, n_spur=600):
    bkg = sample_background(n_bkg)
    st = sample_stream(n_stream)
    sp = sample_stream(n_spur, spur=True)
    d = {k: np.concatenate([bkg[k], st[k], sp[k]]) for k in bkg}
    is_stream = np.concatenate([np.zeros(n_bkg, bool), np.ones(n_stream + n_spur, bool)])
    n = len(d["g"])

    ebv = rng.uniform(0.01, 0.04, n)
    g_obs = d["g"] + cfg.DES_R_G * ebv
    r_obs = d["r"] + cfg.DES_R_R * ebv
    eg, er = mag_err(g_obs), mag_err(r_obs, 23.8)
    g_obs = g_obs + rng.normal(0, eg)
    r_obs = r_obs + rng.normal(0, er)
    keep = g_obs < cfg.MAXMAG_FULL + 0.7
    print(f"mock: {keep.sum()} DES stars ({(keep & is_stream).sum()} stream)")

    fr = cfg.get_stream_frame()
    c = coord.SkyCoord(
        # PHI2_SIGN undoes the phi2 reflection (see aau_config) before going to the sky
        phi1=d["phi1"] * u.deg, phi2=cfg.PHI2_SIGN * d["phi2"] * u.deg, distance=10 * u.kpc,
        pm_phi1_cosphi2=d["pm1"] * u.mas / u.yr, pm_phi2=cfg.PHI2_SIGN * d["pm2"] * u.mas / u.yr,
        radial_velocity=0 * u.km / u.s, frame=fr,
    ).transform_to(coord.ICRS())

    des = at.Table()
    des["coadd_object_id"] = np.arange(n, dtype=np.int64)
    des["ra"] = c.ra.deg
    des["dec"] = c.dec.deg
    des["wavg_mag_psf_g"] = g_obs
    des["wavg_mag_psf_r"] = r_obs
    des["wavg_magerr_psf_g"] = eg
    des["wavg_magerr_psf_r"] = er
    des["mag_auto_g"] = g_obs
    des["mag_auto_r"] = r_obs
    des["magerr_auto_g"] = eg
    des["magerr_auto_r"] = er
    des["extended_class_coadd"] = np.zeros(n, dtype=np.int16)
    des["ebv_sfd98"] = ebv
    des["flags_g"] = np.zeros(n, dtype=np.int16)
    des["flags_r"] = np.zeros(n, dtype=np.int16)
    # every 50th object: no PSF mag (tests the MAG_AUTO fallback)
    des["wavg_mag_psf_g"][::50] = -99.0
    des = des[keep]

    # "Gaia": DES stars with G < 21 (G ~ r + 0.2 for these colors)
    G = d["r"] + 0.2 + 0.8 * 2.140 * ebv
    in_gaia = G < 21.0
    idx = np.flatnonzero(in_gaia & keep)
    gaia = at.Table()
    gaia["source_id"] = 10_000_000 + idx.astype(np.int64)
    off = rng.normal(0, 0.1 / 3600, (2, len(idx)))  # 0.1" astrometric offsets
    gaia["ra"] = c.ra.deg[idx] + off[0] / np.cos(np.deg2rad(c.dec.deg[idx]))
    gaia["dec"] = c.dec.deg[idx] + off[1]
    gaia["parallax"] = rng.normal(0.05, 0.2, len(idx))
    near = rng.random(len(idx)) < 0.02  # a few nearby (parallax > 1 mas) sources for the post-crossmatch cut
    gaia["parallax"][near] = rng.uniform(1.5, 10.0, near.sum())
    gaia["parallax_error"] = np.full(len(idx), 0.2)
    pe = gaia_pm_err(G[idx])
    gaia["pmra"] = c.pm_ra_cosdec.to_value(u.mas / u.yr)[idx] + rng.normal(0, pe)
    gaia["pmra_error"] = pe
    gaia["pmdec"] = c.pm_dec.to_value(u.mas / u.yr)[idx] + rng.normal(0, pe)
    gaia["pmdec_error"] = pe
    gaia["pmra_pmdec_corr"] = rng.uniform(-0.3, 0.3, len(idx))
    rv = np.full(len(idx), np.nan)
    bright = G[idx] < 15.5
    rv[bright] = rng.normal(0, 100, bright.sum())
    gaia["radial_velocity"] = rv
    gaia["radial_velocity_error"] = np.where(bright, 2.0, np.nan)
    gaia["phot_g_mean_mag"] = G[idx]
    gaia["phot_g_mean_flux_over_error"] = 1 / pe
    gaia["phot_bp_mean_mag"] = G[idx] + 0.3
    gaia["phot_rp_mean_mag"] = G[idx] - 0.5
    gaia["ruwe"] = np.ones(len(idx))

    (cfg.RAW_DIR / "gaia").mkdir(parents=True, exist_ok=True)
    (cfg.RAW_DIR / "des").mkdir(parents=True, exist_ok=True)
    gaia.write(cfg.RAW_DIR / "gaia" / "aau_gaia_mock.fits", overwrite=True)
    des.write(cfg.RAW_DIR / "des" / "aau_des_mock.fits", overwrite=True)
    print(f"wrote {len(gaia)} mock Gaia sources and {len(des)} mock DES stars to {cfg.RAW_DIR}")

    coeffs, *_ = aiso.fit_distmod_coeffs()
    mass, M1, M2 = aiso.mock_track()
    aiso.write_isochrone_json(mass, M1, M2, coeffs, source="mock")


if __name__ == "__main__":
    main()
