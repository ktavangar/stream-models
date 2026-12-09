"""
Stream isochrone (DECam g, r) for the IsochroneCMD term and the hard CMD cut.

Writes ``cfg.ISOCHRONE_FILE`` in the same json layout that
``initialize_stream.load_stream_isochrone`` reads for GD-1:

    abs_mag1, abs_mag2, initial_mass   (DECam g, r absolute mags; Msun)
    distmod_coeffs                     (apparent distance modulus vs phi1,
                                        highest power first, numpy.poly1d style)
plus some metadata (age_gyr, feh, bands, source).

``cfg.ISOCHRONE_MODEL`` picks the track: "dotter" (default; the ugali Dotter
grid in DES bands, built as gd1_pipeline/gd1_select.py::dotter_isochrone does
for GD-1) or "mist" (MIST through the ``isochrones`` package; first use
downloads the MIST grids, so it needs normal internet access).

The GD-1 script (scripts/generate_stream_isochrone.py) is not imported here
because it pulls in the GD-1 cats inputs at import time.
"""

from __future__ import annotations

import json

import re
from pathlib import Path

import numpy as np

import aau_config as cfg


def generate_mist(age_gyr=cfg.ISO_AGE_GYR, feh=cfg.ISO_FEH, bands=("DECam_g", "DECam_r")):
    from isochrones.mist import MIST_Isochrone

    mist = MIST_Isochrone(bands=list(bands))
    df = mist.isochrone(np.log10(age_gyr * 1e9), feh)
    mass_col = "initial_mass" if "initial_mass" in df.columns else "mass"
    order = np.argsort(df[mass_col].to_numpy())

    def col(b):
        name = b if b in df.columns else f"{b}_mag"
        return df[name].to_numpy()[order]

    return df[mass_col].to_numpy()[order], col(bands[0]), col(bands[1])


def generate_ugali(age_gyr=cfg.ISO_AGE_GYR, feh=cfg.ISO_FEH):
    """Fallback: Dotter+2008 isochrone in DES bands via ugali."""
    from ugali.isochrone import factory

    z = 0.0152 * 10**feh  # rough [Fe/H] -> Z (solar Z = 0.0152)
    iso = factory("Dotter2008", survey="des", age=age_gyr, z=z, band_1="g", band_2="r")
    order = np.argsort(iso.mass_init)
    return iso.mass_init[order], iso.mag_1[order], iso.mag_2[order]


def generate_dotter(age_gyr=cfg.ISO_AGE_GYR, feh=cfg.ISO_FEH, alpha=cfg.ISO_ALPHA, dist_mod=None):
    """ugali Dotter isochrone in DES g, r, as gd1_select.dotter_isochrone builds
    it (CATS [Fe/H] -> z relation, 400 mass steps), without the GD-1 mass cut
    and horizontal-branch cut (restrict_to_monotonic_branch is applied after).

    ugali needs a distance modulus in [10, 30]; the AAU mean DM is passed, and
    iso.sample() still returns absolute magnitudes."""
    from ugali.analysis.isochrone import factory as isochrone_factory

    y_p, c, zx_solar = 0.245, 1.54, 0.0229  # as in cats.CMD / gd1_select
    z = (1 - y_p) / ((1 + c) + (1 / zx_solar) * 10 ** (-feh))
    if dist_mod is None:
        coeffs, _, _ = fit_distmod_coeffs()
        dist_mod = float(np.mean(np.polyval(coeffs, np.linspace(*cfg.PHI1_LIM, 200))))
    iso = isochrone_factory("Dotter", survey="des", age=age_gyr, distance_modulus=dist_mod, z=z,
                            band_1="g", band_2="r")
    iso.afe = alpha
    initial_mass, _, actual_mass, mag_1, mag_2 = (np.asarray(a, dtype=float) for a in iso.sample(mass_steps=4e2))
    print(f"ugali Dotter: age={age_gyr} Gyr, [Fe/H]={feh}, z={z:.3e}, alpha={alpha}, "
          f"DM passed to ugali={dist_mod:.3f}, {len(mag_1)} points")
    # ugali does not interpolate: it uses the nearest file of its (age, z) grid
    fn = Path(getattr(iso, "filename", "") or "").name
    m = re.match(r"iso_a([0-9.]+)_z([0-9.]+)\.dat", fn)
    if m:
        zg = float(m.group(2))
        feh_g = -np.log10(((1 - y_p) / zg - (1 + c)) * zx_solar)
        print(f"  ugali grid file used: {fn} -> age {float(m.group(1))} Gyr, z {zg:g} ([Fe/H] = {feh_g:.2f})")
    order = np.argsort(initial_mass, kind="stable")
    return initial_mass[order], mag_1[order], mag_2[order]


def generate(model=cfg.ISOCHRONE_MODEL, age_gyr=cfg.ISO_AGE_GYR, feh=cfg.ISO_FEH):
    """(initial_mass, abs g, abs r, source) for cfg.ISOCHRONE_MODEL."""
    model = model.lower()
    if model == "dotter":
        return (*generate_dotter(age_gyr, feh), "ugali-Dotter")
    if model == "mist":
        return (*generate_mist(age_gyr, feh), "MIST")
    raise ValueError(f"unknown ISOCHRONE_MODEL {model!r} (use 'dotter' or 'mist')")


def restrict_to_monotonic_branch(mass, m1, m2, brightest=-3.0):
    """Keep the leading part of the track (ordered by mass) over which the
    absolute g magnitude keeps decreasing: MS, turnoff, subgiant branch and the
    RGB (up to ``brightest``). IsochroneCMD needs color as a single-valued
    function of abs. magnitude. For AAU (DM ~ 16.9-17.4) the Gaia G<20.5 stars
    are subgiants and giants, so the RGB has to stay in."""
    d = np.diff(m1)
    turn = np.flatnonzero(d >= 0)
    stop = (turn[0] + 1) if turn.size else len(m1)
    mass, m1, m2 = mass[:stop], m1[:stop], m2[:stop]
    keep = m1 > brightest
    return mass[keep], m1[keep], m2[keep]


def fit_distmod_coeffs(deg=cfg.DISTMOD_POLY_DEG):
    """Polynomial fit of the Li+21 (galstreams) distance-modulus track vs phi1."""
    seg = cfg.TRACK["segments"]
    phi1 = np.concatenate([seg["ATLAS"]["phi1"], seg["AliqaUma"]["phi1"]])
    d_kpc = np.concatenate([seg["ATLAS"]["distance_kpc"], seg["AliqaUma"]["distance_kpc"]])
    dm = 5 * np.log10(d_kpc * 1e3) - 5
    coeffs = np.polyfit(phi1, dm, deg)
    resid = dm - np.polyval(coeffs, phi1)
    print(f"distance-modulus fit (deg {deg}): coeffs = {np.round(coeffs, 6).tolist()}, "
          f"max |resid| = {np.abs(resid).max():.3f} mag")
    return coeffs, phi1, dm


def write_isochrone_json(mass, m1, m2, coeffs, path=cfg.ISOCHRONE_FILE, source="MIST",
                         age_gyr=cfg.ISO_AGE_GYR, feh=cfg.ISO_FEH):
    meta = {
        "abs_mag1": np.asarray(m1, dtype=float).tolist(),
        "abs_mag2": np.asarray(m2, dtype=float).tolist(),
        "initial_mass": np.asarray(mass, dtype=float).tolist(),
        "distmod_coeffs": np.asarray(coeffs, dtype=float).tolist(),
        "age_gyr": float(age_gyr),
        "feh": float(feh),
        "bands": ["DECam_g", "DECam_r"],
        "source": source,
    }
    with open(path, "w") as f:
        json.dump(meta, f, indent=1)
    print(f"wrote {path} ({len(meta['abs_mag1'])} points, source={source})")
    return meta


def mock_track(n=200):
    """A rough old metal-poor track in (g, r), only for the mock-data test."""
    mass = np.linspace(0.35, 0.82, n)
    Mg = np.interp(mass, [0.35, 0.70, 0.78, 0.80, 0.82], [9.0, 4.2, 3.6, 2.6, -2.5])
    gr = np.interp(Mg, [-2.5, 2.6, 3.6, 4.2, 9.0], [0.85, 0.45, 0.25, 0.22, 1.0])
    return mass, Mg, Mg - gr
