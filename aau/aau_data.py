"""
Data download and assembly for the AAU pipeline.

Steps (see notebooks/0-download_data.ipynb and 2-combine_and_select.ipynb):

1. ``query_gaia_chunks``: Gaia (cfg.GAIA_RELEASE) astrometry + photometry in phi1 chunks of the
   AAU frame (astroquery, same columns as GD-1). No parallax cut in the query: the
   cut is applied after the crossmatch (step 3), so a DES star whose Gaia
   counterpart is a nearby (parallax > 1 mas) source is removed instead of being
   left unmatched, or matched to a fainter neighbour.
2. ``query_des_chunks``: DES DR2 photometry in the same chunks (NOIRLab Astro
   Data Lab ``queryClient``, which you already use for DESI).
3. ``build_combined_table``: DES star selection, dereddening, Gaia-DES
   crossmatch, the Gaia parallax cut (cfg.GAIA_PARALLAX_MAX/NSIG), stream-frame
   coordinates and proper motions (with errors), and
   optional RVs. DES is the parent catalog: every star has (g0, r0); stars
   without Gaia astrometry get NaN proper motions, which the model treats as
   missing (ragged) data.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import astropy.coordinates as coord
import astropy.table as at
import astropy.units as u
import numpy as np

import aau_config as cfg

GAIA_COLUMNS = [
    "source_id", "ra", "dec", "parallax", "parallax_error",
    "pmra", "pmra_error", "pmdec", "pmdec_error", "pmra_pmdec_corr",
    "radial_velocity", "radial_velocity_error",
    "phot_g_mean_mag", "phot_g_mean_flux_over_error",
    "phot_bp_mean_mag", "phot_rp_mean_mag", "ruwe",
]


# -----------------------------------------------------------------------------
# Query footprints
# -----------------------------------------------------------------------------
def chunk_corners(phi1_lo, phi1_hi, phi2_lim=cfg.QUERY_PHI2_LIM):
    """ICRS corners (SkyCoord, 4 points) of a phi1 chunk of the download frame
    (cfg.get_query_frame: the galstreams pole, i.e. the Li+21 frame flipped)."""
    fr = cfg.get_query_frame()
    c = coord.SkyCoord(
        phi1=[phi1_lo, phi1_lo, phi1_hi, phi1_hi] * u.deg,
        phi2=[phi2_lim[0], phi2_lim[1], phi2_lim[1], phi2_lim[0]] * u.deg,
        frame=fr,
    )
    return c.transform_to(coord.ICRS())


def iter_chunks(step=cfg.QUERY_PHI1_STEP, phi1_lim=cfg.QUERY_PHI1_LIM):
    for lo in np.arange(phi1_lim[0], phi1_lim[1], step):
        yield float(lo), float(min(lo + step, phi1_lim[1]))


def _poly_string(c):
    return ", ".join(f"{ra:.6f}, {dec:.6f}" for ra, dec in zip(c.ra.deg, c.dec.deg))


# -----------------------------------------------------------------------------
# Gaia source table of this run (cfg.GAIA_SOURCE_TABLE: gaiadr4 in dr4_run, gaiadr3 in dr3_run).
# The DR4 chunks in dr4_run/data/raw/gaia came from the Flatiron binder.
# -----------------------------------------------------------------------------
GAIA_QUERY = """
SELECT {cols}
FROM {table}
WHERE CONTAINS(POINT('ICRS', ra, dec), POLYGON('ICRS', {poly})) = 1
"""


def query_gaia_chunks(out_dir=cfg.RAW_DIR / "gaia", login_file="~/.gaia/archive.login"):
    """Launch one async Gaia archive job per phi1 chunk and write FITS files.
    Skips chunks that already exist, so it is safe to re-run."""
    from astroquery.gaia import Gaia

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    login_file = Path(login_file).expanduser()
    if login_file.exists():  # TAP-only login (Gaia.login also logs in to the data server, which 401s)
        from astroquery.utils.tap.core import TapPlus
        user, password = login_file.read_text().split()[:2]
        TapPlus.login(Gaia, user=user, password=password)

    jobs = {}
    for lo, hi in iter_chunks():
        fn = out_dir / f"aau_gaia_{lo:+05.1f}_{hi:+05.1f}.fits"
        if fn.exists():
            print(f"{fn.name} exists, skipping")
            continue
        q = GAIA_QUERY.format(
            cols=", ".join(GAIA_COLUMNS), table=cfg.GAIA_SOURCE_TABLE,
            poly=_poly_string(chunk_corners(lo, hi)),
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            jobs[fn] = Gaia.launch_job_async(q, name=f"AAU_{lo:+05.1f}", background=True)
        print(f"launched {fn.name}")

    for fn, job in jobs.items():
        tbl = job.get_results()
        tbl.write(fn, overwrite=True)
        print(f"wrote {fn.name}: {len(tbl)} rows")


# -----------------------------------------------------------------------------
# DES DR2 (Astro Data Lab)
# -----------------------------------------------------------------------------
def des_query(lo, hi, maxmag=cfg.MAXMAG_FULL + 0.7):
    c = chunk_corners(lo, hi)
    col = cfg.DES_COLUMNS
    cols = ", ".join(dict.fromkeys(col.values()))
    # The spatial cut runs in a subquery ("OFFSET 0" keeps Postgres from
    # merging it): with the star / magnitude cuts in the same WHERE, Data Lab
    # skipped the q3c index and even a 0.2 deg chunk timed out.
    return f"""
SELECT {cols}
FROM (
  SELECT {cols}
  FROM {cfg.DES_TABLE}
  WHERE q3c_poly_query({col['ra']}, {col['dec']}, ARRAY[{_poly_string(c)}])
  OFFSET 0
) AS s
WHERE {col['ext_class']} <= {cfg.DES_MAX_EXT_CLASS}
  AND {col['g_auto']} < {maxmag}
"""


def query_des_chunks(out_dir=cfg.RAW_DIR / "des", step=1.0, timeout=600):
    """One synchronous Data Lab query per phi1 chunk (1 deg wide by default to
    stay under the sync row/time limits). Skips existing files."""
    from dl import queryClient as qc

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for lo, hi in iter_chunks(step=step):
        fn = out_dir / f"aau_des_{lo:+05.1f}_{hi:+05.1f}.fits"
        if fn.exists():
            print(f"{fn.name} exists, skipping")
            continue
        try:
            qc.query(sql=des_query(lo, hi), fmt="fits", out=str(fn), timeout=timeout)
            print(f"wrote {fn.name}")
        except Exception as exc:  # noqa: BLE001
            print(f"FAILED {fn.name}: {exc!r}  (try a smaller step, or async_=True)")


def _read_stack(files, unique_key):
    tbls = [at.Table.read(f) for f in sorted(files)]
    tbls = [t for t in tbls if len(t)]
    tbl = at.vstack(tbls, metadata_conflicts="silent")
    for c in tbl.colnames:  # Data Lab returns upper/lower case depending on fmt
        if c != c.lower():
            tbl.rename_column(c, c.lower())
    return at.unique(tbl, keys=unique_key.lower())


# -----------------------------------------------------------------------------
# Assembly
# -----------------------------------------------------------------------------
def _good_mag(m):
    m = np.asarray(m, dtype=float)
    return np.isfinite(m) & (m > 0) & (m < 40)


def clean_des(des):
    """Pick PSF magnitudes (fall back to MAG_AUTO where the weighted-average PSF
    magnitude is missing), deredden with DES DR2 coefficients."""
    col = {k: v.lower() for k, v in cfg.DES_COLUMNS.items()}
    out = at.Table()
    out["des_id"] = des[col["id"]]
    out["ra"] = np.asarray(des[col["ra"]], dtype=float)
    out["dec"] = np.asarray(des[col["dec"]], dtype=float)
    for b in ("g", "r"):
        psf = np.asarray(des[col[b]], dtype=float)
        psf_e = np.asarray(des[col[f"{b}_err"]], dtype=float)
        auto = np.asarray(des[col[f"{b}_auto"]], dtype=float)
        auto_e = np.asarray(des[col[f"{b}_auto_err"]], dtype=float)
        use_psf = _good_mag(psf)
        out[f"{b}_des"] = np.where(use_psf, psf, auto)
        out[f"{b}_des_err"] = np.where(use_psf, psf_e, auto_e)
        out[f"{b}_is_psf"] = use_psf
    ebv = np.asarray(des[col["ebv"]], dtype=float)
    out["ebv"] = ebv
    out["g_0"] = out["g_des"] - cfg.DES_R_G * ebv
    out["r_0"] = out["r_des"] - cfg.DES_R_R * ebv
    out["g_0_err"] = out["g_des_err"]
    out["r_0_err"] = out["r_des_err"]
    out["ext_class"] = des[col["ext_class"]]
    good = _good_mag(out["g_des"]) & _good_mag(out["r_des"])
    if col["flags_g"] in des.colnames:
        good &= (np.asarray(des[col["flags_g"]]) < 4) & (np.asarray(des[col["flags_r"]]) < 4)
    return out[good]


def add_stream_coords(tbl, has_pm):
    """phi1, phi2 for every row, and stream-frame proper motions + errors for
    rows with Gaia astrometry (NaN elsewhere). Proper motions are NOT reflex
    corrected (same "_unrefl" convention as GD-1)."""
    import gala.coordinates as gc

    fr = cfg.get_stream_frame()
    c = coord.SkyCoord(ra=tbl["ra"] * u.deg, dec=tbl["dec"] * u.deg)
    cs = c.transform_to(fr)
    tbl["phi1"] = cs.phi1.wrap_at(180 * u.deg).deg
    tbl["phi2"] = cfg.PHI2_SIGN * cs.phi2.deg
    tbl.meta["PHI2SIGN"] = cfg.PHI2_SIGN

    n = len(tbl)
    for name in ("pm_phi1_cosphi2_unrefl", "pm_phi2_unrefl", "pm1_error", "pm2_error"):
        tbl[name] = np.full(n, np.nan)
    idx = np.flatnonzero(has_pm)
    if len(idx) == 0:
        return tbl
    sub = tbl[idx]
    cpm = coord.SkyCoord(
        ra=sub["gaia_ra"] * u.deg, dec=sub["gaia_dec"] * u.deg,
        pm_ra_cosdec=sub["pmra"] * u.mas / u.yr, pm_dec=sub["pmdec"] * u.mas / u.yr,
    )
    cpm_s = cpm.transform_to(fr)
    tbl["pm_phi1_cosphi2_unrefl"][idx] = cpm_s.pm_phi1_cosphi2.to_value(u.mas / u.yr)
    tbl["pm_phi2_unrefl"][idx] = cfg.PHI2_SIGN * cpm_s.pm_phi2.to_value(u.mas / u.yr)

    corr = np.nan_to_num(np.asarray(sub["pmra_pmdec_corr"], dtype=float))
    ea = np.asarray(sub["pmra_error"], dtype=float)
    ed = np.asarray(sub["pmdec_error"], dtype=float)
    cov = np.zeros((len(idx), 2, 2))
    cov[:, 0, 0] = ea**2
    cov[:, 1, 1] = ed**2
    cov[:, 0, 1] = cov[:, 1, 0] = corr * ea * ed
    cov_s = gc.transform_pm_cov(c=cpm, cov=cov, to_frame=fr)
    tbl["pm1_error"][idx] = np.sqrt(cov_s[:, 0, 0])
    tbl["pm2_error"][idx] = np.sqrt(cov_s[:, 1, 1])
    return tbl


def apply_phi2_convention(tbl):
    """Flip phi2 and pm2 of a table built with a different PHI2_SIGN (tables
    from before the flag existed count as +1), so an existing combined table
    does not have to be rebuilt. The sky region is the same either way."""
    old = int(tbl.meta.get("PHI2SIGN", 1))
    if old != cfg.PHI2_SIGN:
        tbl["phi2"] = -np.asarray(tbl["phi2"])
        tbl["pm_phi2_unrefl"] = -np.asarray(tbl["pm_phi2_unrefl"])
        tbl.meta["PHI2SIGN"] = cfg.PHI2_SIGN
        print(f"flipped phi2 and pm2 to PHI2_SIGN = {cfg.PHI2_SIGN}")
    return tbl


def load_combined_table(path=None):
    """Read the combined table, in the current phi2 convention."""
    path = cfg.COMBINED_FILE if path is None else path
    tbl = at.Table.read(path)
    print(f"read {path}: {len(tbl)} stars")
    return apply_phi2_convention(tbl)


def crossmatch_gaia(des, gaia, radius_arcsec=cfg.XMATCH_RADIUS_ARCSEC):
    """Attach the nearest Gaia source (within radius) to each DES star.
    Each Gaia source is used at most once (closest DES star wins)."""
    cd = coord.SkyCoord(ra=des["ra"] * u.deg, dec=des["dec"] * u.deg)
    cg = coord.SkyCoord(ra=np.asarray(gaia["ra"]) * u.deg, dec=np.asarray(gaia["dec"]) * u.deg)
    idx, sep, _ = cd.match_to_catalog_sky(cg)
    ok = sep.arcsec < radius_arcsec
    # resolve duplicates: keep the closest DES match for each Gaia index
    order = np.argsort(sep.arcsec)
    seen = set()
    keep = np.zeros(len(des), dtype=bool)
    for i in order:
        if not ok[i]:
            break
        if idx[i] in seen:
            continue
        seen.add(idx[i])
        keep[i] = True

    out = des.copy()
    n = len(out)
    out["source_id"] = np.full(n, -1, dtype=np.int64)
    out["source_id"][keep] = np.asarray(gaia["source_id"])[idx[keep]]
    float_cols = [c for c in GAIA_COLUMNS if c not in ("source_id",)]
    for c in float_cols:
        name = {"ra": "gaia_ra", "dec": "gaia_dec"}.get(c, c)
        col = np.full(n, np.nan)
        vals = np.asarray(np.ma.filled(gaia[c], np.nan) if hasattr(gaia[c], "mask") else gaia[c], dtype=float)
        col[keep] = vals[idx[keep]]
        out[name] = col
    out["in_gaia"] = keep
    out["xmatch_sep_arcsec"] = np.where(keep, sep.arcsec, np.nan)
    print(f"crossmatch: {keep.sum()} of {len(gaia)} Gaia sources matched to {n} DES stars")
    return out


def apply_parallax_cut(tbl, gaia, plx_max=cfg.GAIA_PARALLAX_MAX, nsig=cfg.GAIA_PARALLAX_NSIG):
    """Remove DES stars whose matched Gaia source has parallax - nsig * parallax_error > plx_max (mas),
    i.e. a parallax significantly above plx_max.

    Stars without a Gaia match, or whose match has no parallax (2-parameter
    solutions), are kept. The Gaia chunks must have been downloaded WITHOUT a
    parallax cut (the query in GAIA_QUERY): older chunks made with
    ``parallax < 1`` in the query have no nearby sources to match, so their DES
    counterparts would survive as unmatched stars. That case is caught here."""
    plx_all = np.asarray(np.ma.filled(gaia["parallax"], np.nan) if hasattr(gaia["parallax"], "mask")
                         else gaia["parallax"], dtype=float)
    if not np.any(plx_all >= 1.0):
        raise RuntimeError(
            f"no Gaia source in {cfg.RAW_DIR / 'gaia'} has parallax >= 1 mas: these chunks look like "
            "they were downloaded with the old `parallax < 1` query cut. Move that folder aside and re-run "
            "the Gaia download (notebook 0), which no longer cuts on parallax.")
    plx = np.asarray(tbl["parallax"], dtype=float)
    plx_err = np.asarray(tbl["parallax_error"], dtype=float)
    bad = (np.asarray(tbl["in_gaia"], dtype=bool) & np.isfinite(plx) & np.isfinite(plx_err)
           & (plx - nsig * plx_err > plx_max))
    print(f"parallax cut: removed {bad.sum()} DES stars matched to Gaia sources with parallax - {nsig:g} sigma "
          f"> {plx_max} mas ({np.isfinite(plx).sum() - bad.sum()} matched stars with a parallax kept)")
    return tbl[~bad]


def add_rvs(tbl, rv_file=cfg.RV_FILE, radius_arcsec=1.0):
    """Optional: attach external RVs (e.g. S5). Gaia DR3 RVs are used where no
    external RV exists (very few AAU stars are bright enough)."""
    n = len(tbl)
    rv = np.asarray(tbl["radial_velocity"], dtype=float) if "radial_velocity" in tbl.colnames else np.full(n, np.nan)
    rv_err = np.asarray(tbl["radial_velocity_error"], dtype=float) if "radial_velocity_error" in tbl.colnames else np.full(n, np.nan)
    if rv_file is not None and Path(rv_file).exists():
        ext = at.Table.read(rv_file)
        colmap = cfg.RV_COLUMNS
        ce = coord.SkyCoord(ra=np.asarray(ext[colmap["ra"]]) * u.deg, dec=np.asarray(ext[colmap["dec"]]) * u.deg)
        ct = coord.SkyCoord(ra=tbl["ra"] * u.deg, dec=tbl["dec"] * u.deg)
        idx, sep, _ = ce.match_to_catalog_sky(ct)
        ok = sep.arcsec < radius_arcsec
        rv[idx[ok]] = np.asarray(ext[colmap["rv"]], dtype=float)[ok]
        rv_err[idx[ok]] = np.asarray(ext[colmap["rv_err"]], dtype=float)[ok]
        print(f"attached {ok.sum()} external RVs from {rv_file}")
    bad = ~(np.isfinite(rv) & np.isfinite(rv_err) & (rv_err > 0))
    rv[bad] = np.nan
    rv_err[bad] = np.nan
    tbl["radial_velocity"] = rv
    tbl["radial_velocity_error"] = rv_err
    return tbl


def build_combined_table(gaia_dir=cfg.RAW_DIR / "gaia", des_dir=cfg.RAW_DIR / "des",
                         out_file=cfg.COMBINED_FILE, rv_file=cfg.RV_FILE):
    gaia = _read_stack(Path(gaia_dir).glob("*.fits"), "source_id")
    des_raw = _read_stack(Path(des_dir).glob("*.fits"), cfg.DES_COLUMNS["id"])
    print(f"Gaia: {len(gaia)} unique sources; DES: {len(des_raw)} unique objects")

    des = clean_des(des_raw)
    print(f"DES after photometry cleaning: {len(des)}")
    tbl = crossmatch_gaia(des, gaia)
    tbl = apply_parallax_cut(tbl, gaia)

    has_pm = tbl["in_gaia"] & np.isfinite(tbl["pmra"]) & np.isfinite(tbl["pmdec"])
    tbl = add_stream_coords(tbl, has_pm)
    tbl["has_pm"] = np.asarray(has_pm)
    tbl = add_rvs(tbl, rv_file=rv_file)

    region = (
        (tbl["phi1"] > cfg.PHI1_LIM[0]) & (tbl["phi1"] < cfg.PHI1_LIM[1])
        & (tbl["phi2"] > cfg.PHI2_LIM[0]) & (tbl["phi2"] < cfg.PHI2_LIM[1])
    )
    tbl = tbl[region]
    tbl.write(out_file, overwrite=True)
    print(f"wrote {out_file}: {len(tbl)} stars, {tbl['has_pm'].sum()} with Gaia PMs, "
          f"{np.isfinite(tbl['radial_velocity']).sum()} with RVs")
    return tbl


# -----------------------------------------------------------------------------
# Gaia quasar-candidate probabilities (added 2026-12-06, Kiyan's request; release = cfg.GAIA_RELEASE)
# -----------------------------------------------------------------------------
QSO_TABLE = cfg.GAIA_QSO_TABLE
QSO_COLUMN = "classprob_dsc_combmod_quasar"


def query_qso_prob(source_ids, cache_file=None, login_file="~/.gaia/archive.login", chunk=50_000,
                   table=QSO_TABLE, column=QSO_COLUMN, verbose=True):
    """Gaia (cfg.GAIA_RELEASE) quasar probability for each source_id, from the ESA Gaia archive.

    Uploads the (unique, valid) source_ids and joins them to `table` on source_id,
    so only these stars are queried. Returns an astropy Table (source_id, qso_prob,
    in_qso_table): `qso_prob` is `column` for sources in `table` (NaN if the table
    has the row but no probability) and 0 for sources not in the candidate table
    (not a quasar candidate). With `cache_file`, the result is read from / written
    to that FITS file, and only ids missing from it are queried.
    """
    from astroquery.gaia import Gaia

    ids = np.unique(np.asarray(source_ids, dtype=np.int64))
    ids = ids[ids > 0]
    cached = None
    if cache_file is not None and Path(cache_file).exists():
        cached = at.Table.read(cache_file)
        todo = ids[~np.isin(ids, np.asarray(cached["source_id"]))]
    else:
        todo = ids
    if verbose:
        print(f"query_qso_prob: {len(ids)} source_ids, {len(ids) - len(todo)} cached, {len(todo)} to query")

    rows = []
    if len(todo):
        login_file = Path(login_file).expanduser()
        if login_file.exists():
            # TAP-only login: Gaia.login() also logs into the data server and, if that is
            # down (503), logs out of TAP too, so the upload query fails with 401.
            from astroquery.utils.tap.core import TapPlus
            user, password = login_file.read_text().split()[:2]
            TapPlus.login(Gaia, user=user, password=password)
        for i in range(0, len(todo), chunk):
            up = at.Table({"source_id": todo[i:i + chunk]})
            q = (f"SELECT u.source_id, q.{column} AS qso_prob FROM tap_upload.ids AS u "
                 f"JOIN {table} AS q ON q.source_id = u.source_id")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                job = Gaia.launch_job_async(q, upload_resource=up, upload_table_name="ids", verbose=False)
            res = job.get_results()
            if verbose:
                print(f"  chunk {i // chunk + 1}: {len(up)} ids -> {len(res)} in {table}")
            rows.append(res)
    found = at.vstack(rows) if rows else at.Table(names=("source_id", "qso_prob"), dtype=("i8", "f8"))
    new = at.Table({"source_id": todo})
    hit = dict(zip(np.asarray(found["source_id"], dtype=np.int64),
                   np.asarray(np.ma.filled(found["qso_prob"], np.nan), dtype=float)))
    new["in_qso_table"] = np.array([s in hit for s in todo], dtype=bool)
    new["qso_prob"] = np.array([hit.get(s, 0.0) for s in todo], dtype=float)
    out = at.vstack([cached, new]) if cached is not None else new
    if cache_file is not None:
        out.write(cache_file, overwrite=True)
    return out[np.isin(np.asarray(out["source_id"]), ids)]


# -----------------------------------------------------------------------------
# Gaia DR4 celestial reference frame (CRF4) quasars (added 2026-12-08). Matched by position,
# so the DR3 run uses the same list (DR3 and DR4 source_ids are not guaranteed to agree).
# -----------------------------------------------------------------------------
CRF4_TABLE = "gaiadr4.gaia_crf4"
CRF4_POS_TABLE = "gaiadr4.gaia_source"


def query_crf4(out_file=cfg.CRF4_FILE, login_file="~/.gaia/archive.login", verbose=True):
    """All CRF4 sources (in_crf4 true) in the AAU footprint, with their DR4 positions,
    one query per phi1 chunk. Written to `out_file` (FITS); returns the table."""
    from astroquery.gaia import Gaia

    login_file = Path(login_file).expanduser()
    if login_file.exists():
        from astroquery.utils.tap.core import TapPlus
        user, password = login_file.read_text().split()[:2]
        TapPlus.login(Gaia, user=user, password=password)
    rows = []
    for lo, hi in iter_chunks():
        q = (f"SELECT c.source_id, g.ra, g.dec, g.phot_g_mean_mag, c.source_category, c.in_crf3 "
             f"FROM {CRF4_TABLE} AS c JOIN {CRF4_POS_TABLE} AS g ON g.source_id = c.source_id "
             f"WHERE c.in_crf4 = 'true' AND "
             f"CONTAINS(POINT('ICRS', g.ra, g.dec), POLYGON('ICRS', {_poly_string(chunk_corners(lo, hi))})) = 1")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = Gaia.launch_job_async(q, verbose=False).get_results()
        if verbose:
            print(f"  CRF4 chunk {lo:+05.1f}..{hi:+05.1f}: {len(res)} sources")
        rows.append(res)
    out = at.unique(at.vstack(rows, metadata_conflicts="silent"), keys="source_id")
    Path(out_file).parent.mkdir(parents=True, exist_ok=True)
    out.write(out_file, overwrite=True)
    if verbose:
        print(f"wrote {out_file}: {len(out)} CRF4 sources")
    return out


def load_crf4(crf4_file=cfg.CRF4_FILE, verbose=True):
    """The CRF4 table of query_crf4, downloaded on first use."""
    if not Path(crf4_file).exists():
        return query_crf4(crf4_file, verbose=verbose)
    return at.Table.read(crf4_file)


def crf4_match(ra, dec, crf4, radius_arcsec=cfg.XMATCH_RADIUS_ARCSEC):
    """True where (ra, dec) [deg] lies within radius_arcsec of a CRF4 source."""
    ra = np.asarray(ra, dtype=float)
    out = np.zeros(len(ra), dtype=bool)
    if len(ra) == 0 or len(crf4) == 0:
        return out
    c = coord.SkyCoord(ra=ra * u.deg, dec=np.asarray(dec, dtype=float) * u.deg)
    q = coord.SkyCoord(ra=np.asarray(crf4["ra"], dtype=float) * u.deg, dec=np.asarray(crf4["dec"], dtype=float) * u.deg)
    _, sep, _ = c.match_to_catalog_sky(q)
    return sep.arcsec < radius_arcsec


def attach_qso_prob(datasets, qso, verbose=True):
    """Add `qso_prob` / `in_qso_table` columns to every table of every data set
    (run_data, bkg_data, stream_data), matched on source_id. Stars without a Gaia
    source_id get NaN / False. Modifies the data sets in place."""
    sid = np.asarray(qso["source_id"], dtype=np.int64)
    prob = dict(zip(sid, np.asarray(qso["qso_prob"], dtype=float)))
    intab = dict(zip(sid, np.asarray(qso["in_qso_table"], dtype=bool)))
    for which, ds in datasets.items():
        for key in ("run_data", "bkg_data", "stream_data"):
            t = ds[key]
            s = np.asarray(t["source_id"], dtype=np.int64)
            t["qso_prob"] = np.array([prob.get(x, np.nan) if x > 0 else np.nan for x in s])
            t["in_qso_table"] = np.array([intab.get(x, False) if x > 0 else False for x in s])
        if verbose:
            r = ds["run_data"]
            p = np.asarray(r["qso_prob"], dtype=float)
            print(f"[{which}] run_data {len(r)}: in {QSO_TABLE} {int(np.sum(r['in_qso_table']))}, "
                  f"{QSO_COLUMN} > 0.5: {int(np.sum(p > 0.5))}, > 0.9: {int(np.sum(p > 0.9))}")
    return datasets
