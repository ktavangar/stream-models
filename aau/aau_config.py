"""
Configuration for the ATLAS-Aliqa Uma (AAU) stream-membership pipeline.

Everything AAU-specific lives here, so the notebooks and helper modules stay
generic. Edit the paths block first (ROOT_DIR / DATA_DIR), then check the
"literature inputs" block against your own preferred values.

Two data sets are built and fit with the same model code:

  DATASET = "gaia20p5"  -> "2025-style" run: only stars in Gaia (GAIA_RELEASE) with
                           G < 20.5 (DES photometry used for the hard CMD cut),
                           no photometric modeling, no selection function.
  DATASET = "full"      -> all DES stars to g0 < MAXMAG_FULL (Gaia astrometry
                           where available), with the background CMD flow,
                           the stream isochrone CMD term and a selection
                           function.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

# -----------------------------------------------------------------------------
# Paths
# -----------------------------------------------------------------------------
# This file lives in <stream-models>/aau/. The shared stream-modeling helpers
# (initialize_stream, svi_helpers, ...) are imported from <stream-models>/scripts.
AAU_DIR = Path(__file__).resolve().parent
REPO_ROOT = AAU_DIR.parent
GD1_ROOT = REPO_ROOT  # old name, kept for compatibility
SCRIPTS_DIR = REPO_ROOT / "scripts"

# Run folders (2026-12-06): aau/dr4_run and aau/dr3_run each hold a full pipeline run
# (notebooks/, data/, svi_results/, figures/). The notebooks set AAU_WORK_DIR to their
# own run folder before importing this module; scripts default to dr4_run. Set
# AAU_WORK_DIR to put a run anywhere else (e.g. a mock-data test run).
WORK_DIR = Path(os.environ.get("AAU_WORK_DIR", AAU_DIR / "dr4_run")).expanduser()
# Gaia data release of this run: "dr3" if the work folder's name starts with "dr3",
# else "dr4"; AAU_GAIA_RELEASE overrides. Sets the Gaia source and quasar tables queried
# (aau_data) and the quasar cache file.
GAIA_RELEASE = (os.environ.get("AAU_GAIA_RELEASE") or ("dr3" if WORK_DIR.name.lower().startswith("dr3") else "dr4")).lower()
assert GAIA_RELEASE in ("dr3", "dr4"), GAIA_RELEASE
GAIA_SOURCE_TABLE = f"gaia{GAIA_RELEASE}.gaia_source"
GAIA_QSO_TABLE = f"gaia{GAIA_RELEASE}.qso_candidates"
# DES photometry and S5 spectroscopy do not depend on the Gaia release: one copy in
# aau/shared_raw, linked into each run's data/raw
SHARED_RAW_DIR = AAU_DIR / "shared_raw"
DATA_DIR = WORK_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
SVI_RESULTS_DIR = WORK_DIR / "svi_results"
FIG_DIR = WORK_DIR / "figures"
STATIC_DIR = AAU_DIR / "static"

COMBINED_FILE = DATA_DIR / "aau-gaia-des-combined.fits"
DATASET_FILES = {
    "gaia20p5": DATA_DIR / "aau_dataset_gaia20p5.pkl",
    "full": DATA_DIR / "aau_dataset_full.pkl",
}
ISOCHRONE_FILE = DATA_DIR / "aau_isochrone_decam.json"
CMD_FLOW_PREFIX = DATA_DIR / "flow" / "aau_bkg_cmd_flow"

for _d in (DATA_DIR, RAW_DIR, SVI_RESULTS_DIR, FIG_DIR, CMD_FLOW_PREFIX.parent):
    _d.mkdir(parents=True, exist_ok=True)

# -----------------------------------------------------------------------------
# Coordinate frame and track (Li et al. 2021, via galstreams)
# -----------------------------------------------------------------------------
# Li+21 convention: phi1 increases from Aliqa Uma (phi1 ~ -20.5, 31 kpc) to the
# end of ATLAS (phi1 ~ +12.25, 19 kpc), with the ATLAS / Aliqa Uma "kink" (a
# ~0.75 deg jump in phi2) at phi1 ~ -11. The track values come from the
# galstreams AAU-ATLAS-L21 and AAU-AliqaUma-L21 tracks; galstreams stores them
# with the opposite pole (phi1 running the other way), so the json holds them
# transformed to this frame (phi1, phi2, pm1, pm2 all change sign).
TRACK_FILE = STATIC_DIR / "aau_track_li21.json"
with open(TRACK_FILE) as _f:
    TRACK = json.load(_f)
FRAME_POLE = (TRACK["frame"]["pole_ra"], TRACK["frame"]["pole_dec"])
FRAME_ORIGIN = (TRACK["frame"]["origin_ra"], TRACK["frame"]["origin_dec"])
KINK_PHI1 = -11.1  # deg, boundary between the Aliqa Uma (below) and ATLAS (above) segments

# Li+21 plot phi2 with the opposite sign to the gala frame above (reversing phi1
# while keeping phi2 is a reflection, which no rotation can do). So every phi2
# and pm2 coming out of get_stream_frame() is multiplied by PHI2_SIGN, and the
# track json is stored with that sign applied. To go back to sky coordinates,
# multiply phi2 / pm2 by PHI2_SIGN again before building a SkyCoord.
PHI2_SIGN = int(TRACK["frame"].get("phi2_sign", 1))


def get_stream_frame():
    """gala GreatCircleICRSFrame for AAU (Li+21 convention)."""
    import astropy.coordinates as coord
    import astropy.units as u
    import gala.coordinates as gc

    pole = coord.SkyCoord(ra=FRAME_POLE[0] * u.deg, dec=FRAME_POLE[1] * u.deg)
    origin = coord.SkyCoord(ra=FRAME_ORIGIN[0] * u.deg, dec=FRAME_ORIGIN[1] * u.deg)
    return gc.GreatCircleICRSFrame(pole=pole, origin=origin)


def track_value(phi1, key):
    """Piecewise-linear Li+21 track value (phi2, pm1, pm2, distance_kpc, rv) at
    phi1, using the Aliqa Uma segment below KINK_PHI1 and ATLAS above it.
    Constant extrapolation past the ends."""
    phi1 = np.asarray(phi1, dtype=float)
    a = TRACK["segments"]["ATLAS"]
    b = TRACK["segments"]["AliqaUma"]
    va = np.interp(phi1, a["phi1"], a[key])
    vb = np.interp(phi1, b["phi1"], b[key])
    return np.where(phi1 < KINK_PHI1, vb, va)


# -----------------------------------------------------------------------------
# Region
# -----------------------------------------------------------------------------
# DES ends at phi1 ~ +13 (just past the ATLAS end; the DES query returned no
# stars for phi1 > 13 in this frame). The last ~2 deg before that edge sit on the
# ragged DES footprint boundary and distort the background fit, so for now the
# region stops at phi1 = 11 (set back to 13.0 to include them; the combined table
# already covers it, so only notebook 2 onward needs rerunning).
PHI1_LIM = (-23.0, 11.0)
PHI2_LIM = (-4.0, 3.5)  # stream sits at phi2 ~ -1.4 ... +0.75

# Known objects inside the region that would otherwise leak into the sample
# (name: (ra, dec, mask radius in deg)). Fornax sits at (phi1, phi2) ~ (-18.4, +2.1)
# with a proper motion close to AAU's, so without this mask it dominates the
# PM-selected Gaia stars between phi1 = -19 and -16. NGC 288 is at ~ (5.5, -2.4).
MASK_OBJECTS = {
    "Fornax": (39.997, -34.449, 1.5),
    "NGC 288": (13.188, -26.583, 0.4),
}

# Background aware of the MASK_OBJECTS holes (2026-12-06). True: the background's (phi1, phi2)
# density is normalized over the unmasked area only (LinearGradientSplineWithGap mask_circles,
# global normalization): the phi1 GMM describes the sky without holes, and the drop in counts
# across a hole comes from the hole's geometry. False = previous behaviour (holes ignored).
# Env AAU_BKG_MASK_RENORMALIZE=1/0 overrides.
BKG_MASK_RENORMALIZE = True


def mask_circles_phi12(objects=None):
    """MASK_OBJECTS as (phi1, phi2, radius) rows in the stream frame (phi2 with PHI2_SIGN applied)."""
    import astropy.coordinates as coord
    import astropy.units as u
    objects = MASK_OBJECTS if objects is None else objects
    if not objects:
        return np.zeros((0, 3))
    ra, dec, r = np.array(list(objects.values()), dtype=float).T
    c = coord.SkyCoord(ra=ra * u.deg, dec=dec * u.deg).transform_to(get_stream_frame())
    return np.column_stack([c.phi1.wrap_at(180 * u.deg).deg, PHI2_SIGN * c.phi2.deg, r])

# Download footprint. The query chunks are defined in the ORIGINAL (galstreams)
# frame, i.e. phi1 -> -phi1 and phi2 -> -phi2 relative to the frame above, so
# that files downloaded before the switch to the Li+21 convention keep their
# names and are not fetched again. On the sky this box covers phi1 in
# [-23, 15] and phi2 in [-4.5, 4] of the Li+21 frame (after PHI2_SIGN).
QUERY_POLE = ((FRAME_POLE[0] + 180.0) % 360.0, -FRAME_POLE[1])
QUERY_PHI1_LIM = (-15.0, 23.0)
QUERY_PHI2_LIM = (-4.5, 4.0)
QUERY_PHI1_STEP = 2.0  # deg per Gaia / DES query chunk


def get_query_frame():
    """Frame used only to cut the sky into download chunks (see above)."""
    import astropy.coordinates as coord
    import astropy.units as u
    import gala.coordinates as gc

    pole = coord.SkyCoord(ra=QUERY_POLE[0] * u.deg, dec=QUERY_POLE[1] * u.deg)
    origin = coord.SkyCoord(ra=FRAME_ORIGIN[0] * u.deg, dec=FRAME_ORIGIN[1] * u.deg)
    return gc.GreatCircleICRSFrame(pole=pole, origin=origin)

# -----------------------------------------------------------------------------
# Literature inputs (check these!)
# -----------------------------------------------------------------------------
# [Fe/H] from S5 spectroscopy (Li et al. 2021: ATLAS -2.22, Aliqa Uma -2.30).
# Age: old, metal-poor population; 12.5 Gyr is an assumption, not a fit.
ISO_FEH = -2.2
ISO_AGE_GYR = 12.5
# Isochrone model for 1-generate_isochrone.ipynb: "dotter" (ugali Dotter grid in
# DES bands, as gd1_pipeline/gd1_select.py::dotter_isochrone) or "mist" (MIST
# through the isochrones package).
ISOCHRONE_MODEL = "dotter"
# [alpha/Fe] passed to the Dotter isochrone
ISO_ALPHA = 0.0
# Distances come from the galstreams (Li+21) track; IsochroneCMD uses a
# polynomial in phi1 for the apparent distance modulus, fit in
# 1-generate_isochrone.ipynb (degree below).
DISTMOD_POLY_DEG = 2

# On-sky half width of the "stream" corridor used for (a) the background gap
# and (b) the initial stream_data selection. Li+21 width is sigma ~ 0.25 deg.
ON_SKY_HALF_WIDTH = 0.5  # deg

# Rough proper-motion box around the galstreams PM track (like cats.rough_pm_poly).
PM_BOX_BUFFER = 2.0  # mas/yr

# Tighter PM selection for the stream-only (Stage 2) training sample:
# |pm - track(phi1)| < sqrt(PM_TOL**2 + (PM_NSIG * err)**2)
PM_TOL = 0.5  # mas/yr
PM_NSIG = 2.0

# Hard CMD (isochrone) cut, mirroring cats.CMD.Isochrone.simpleSln:
# |(g-r)_0 - iso(g_0 - DM(phi1))| < sqrt(CMD_BASE_TOL**2 + (CMD_SCALE_ERR * sigma_gr)**2)
CMD_BASE_TOL = 0.075
CMD_SCALE_ERR = 2.0
CMD_MINMAG = 16.0
# Blue horizontal branch box in absolute g / dereddened color (kept in addition
# to the isochrone selection, like the GD-1 hb_mask).
BHB_ABS_G = (0.0, 1.2)
BHB_COLOR = (-0.4, 0.0)

# Isochrone shift before the hard CMD cut (the CATS correct_isochrone step),
# ported 2026-12-02 from the Jhelum / Pal 5 / Jet pipelines (AAU was built before
# that step existed). "measure": fit (dcolor, dmag) from the data in notebook 2;
# "fixed": use CMD_COLOR_SHIFT / CMD_MAG_SHIFT; "none": (0, 0), the pre-port cut.
CMD_SHIFT_MODE = "measure"
CMD_COLOR_SHIFT = 0.0  # mag, used for "fixed"
CMD_MAG_SHIFT = 0.0  # mag, used for "fixed"
# Measurement settings (aau_select.measure_cmd_shift, same method as Jhelum / Pal 5 / Jet).
# AAU has no progenitor, so the shift is measured once on the whole sample.
CMD_SHIFT_ONTRACK_HW = 0.5  # deg, on-track half width (Pal 5 / Jet value)
CMD_SHIFT_PM_WINDOW = 1.0  # mas/yr around the PM track + median offset
CMD_SHIFT_G_RANGE = (19, 21)
CMD_SHIFT_COLOR_GRID = (-0.2, 0.2, 0.005)  # min, max, step (mag)
CMD_SHIFT_MAG_GRID = (-0.5, 0.5, 0.01)  # min, max, step (mag)
CMD_SHIFT_KERNEL_FLOOR = 0.00  # mag
CMD_SHIFT_MAX = (0.2, 0.5)  # |dcolor|, |dmag|: measure_cmd_shift raises beyond these
CMD_SHIFT_N_BOOT = 0 # bootstrap the CMD shift using measurement uncertainties
CMD_SHIFT_REF_PHI1 = 0.0  # deg: distance-corrected Hess diagram of the plot is moved to DM(phi1 = this)

# Magnitude limits for the two data sets
GAIA_GMAX = 20.5  # dataset 1: Gaia G < 20.5
MAXMAG_FULL = 23.5  # dataset 2: DES g0 < 23.5 (star/galaxy separation degrades fainter)

# DES photometry. "des_dr2" = public DES DR2 via NOIRLab Astro Data Lab.
# Column names below are DES DR2's; run the schema check in 0-download_data.ipynb
# and edit if your table differs (e.g. if you use Y6 Gold).
DES_TABLE = "des_dr2.main"
DES_COLUMNS = {
    "id": "coadd_object_id",
    "ra": "ra",
    "dec": "dec",
    "g": "wavg_mag_psf_g",
    "r": "wavg_mag_psf_r",
    "g_err": "wavg_magerr_psf_g",
    "r_err": "wavg_magerr_psf_r",
    "g_auto": "mag_auto_g",
    "r_auto": "mag_auto_r",
    "g_auto_err": "magerr_auto_g",
    "r_auto_err": "magerr_auto_r",
    "ext_class": "extended_class_coadd",
    "ebv": "ebv_sfd98",
    "flags_g": "flags_g",
    "flags_r": "flags_r",
}
# DES DR2 (Abbott et al. 2021) extinction coefficients, A_b = R_b * E(B-V)_SFD
DES_R_G = 3.186
DES_R_R = 2.140
# Stars: extended_class_coadd in {0, 1} (high-confidence + likely stars)
DES_MAX_EXT_CLASS = 1
XMATCH_RADIUS_ARCSEC = 1.0

# Gaia query (same columns as the GD-1 pipeline)
GAIA_PARALLAX_MAX = 1.0  # mas, same as GD-1 "parallax < 1"

# Optional radial velocities (e.g. S5). A FITS/CSV table with ra, dec, rv, rv_err
# columns; set to None to skip. The RV coordinate is dropped from the model
# automatically if too few stars have RVs (see MIN_RV_* below).
RV_FILE = RAW_DIR / "s5_clean.fits"  # set to None to skip external RVs
RV_COLUMNS = {"ra": "ra", "dec": "dec", "rv": "vel_calib", "rv_err": "vel_calib_std"}
# RVs further than this from the Li+21 track RV at the star's phi1 are dropped
# (the star is kept, its RV set to NaN). S5 has a handful of failed fits at
# |v| ~ 1000-1800 km/s that otherwise set the RV range the model must cover.
RV_MAX_DEV = 200.0  # km/s; None = keep every RV
# Gaia quasar cut in build_dataset (2026-12-06): stars whose GAIA_QSO_TABLE (qso_candidates of this run's release)
# classprob_dsc_combmod_quasar exceeds QSO_PROB_MAX are dropped from run_data (and so from
# bkg_data / stream_data). None = no query and no cut. Stars not in the candidate table count as 0.
QSO_PROB_MAX = 0.5
QSO_CACHE_FILE = DATA_DIR / f"gaia{GAIA_RELEASE}_qso_prob.fits"  # query results, reused on reruns
MIN_RV_RUN = 50
MIN_RV_STREAM = 10

# -----------------------------------------------------------------------------
# Model settings (per data set; the defaults are the same for both so the
# comparison is apples to apples)
# -----------------------------------------------------------------------------
# GD-1 used [10, 5, 20, 20, 20] / [5, 10, 10, 10, 10] over 100 deg. AAU is
# ~35 deg long, so everything is ~3x finer.
BKG_KNOT_SPACINGS = [10, 10, 10, 10, 10]  # phi1, phi2, pm1, pm2, rv
STREAM_KNOT_SPACINGS = [3, 3, 6, 6, 6]  # phi1, phi2, pm1, pm2, rv
N_MIXTURE = 2  # background pm1/pm2/rv mixture components
STREAM_PHI2_SPLINE_K = 1  # set to 1 to let the phi2 track bend sharply at the kink

OFFTRACK_DX = [1.25, 0.33]  # [phi1, phi2] spacing (deg) of the diamond lattice
OFFTRACK_DX_BASE = list(OFFTRACK_DX)
OFFTRACK_DENSITY = float(os.environ.get("AAU_OFFTRACK_DENSITY", "1"))
OFFTRACK_DX = [d / OFFTRACK_DENSITY for d in OFFTRACK_DX_BASE]
# Same off-track setup as the GD-1 notebook (svi_runs_streamlined). weight_prior:
# "gp" (GP-correlated node log-weights), "softmax" (iid log-weights) or "dirichlet".
OFFTRACK_OPTS = dict(
    lattice="diamond",
    fixed_scales=True,
    sigma_frac=1.0,
    weight_prior="gp",
    logit_scale=2.0,                 # also the GP amplitude
    gp_length_scale=OFFTRACK_DX_BASE,  # GP correlation length (deg) along (phi1, phi2); base spacing
    kinematics_gp=True,              # smooth pm/rv offsets between nodes, same +-3 sigma window
)
if OFFTRACK_OPTS["weight_prior"] != "gp":  # GP-only options
    for _k in ("gp_length_scale", "kinematics_gp"):
        OFFTRACK_OPTS.pop(_k, None)
# Keep only nodes within this many degrees in phi2 of the Li+21 track (None = all).
OFFTRACK_MAX_TRACK_DPHI2 = 3.0
TRACK_MIN_SIGMA = {"pm1": 0.05, "pm2": 0.05, "radial_velocity": 2.0}
# Off-track kinematic window: each node's pm/RV centre stays within the stream
# track +/- OFFTRACK_N_SIGMA x the stream dispersion (floored at TRACK_MIN_SIGMA),
# and its dispersion below OFFTRACK_TRACK_SCALE_MAX_FACTOR x that dispersion
# (None = no upper bound). Raise these if the Stage 2 dispersions come out very
# small (e.g. with the contamination component), which narrows the window.
OFFTRACK_N_SIGMA = 3.0
OFFTRACK_TRACK_SCALE_MAX_FACTOR = 3.0

# Contamination component (Stage 2; scripts/contamination.py, as for GD-1).
# stream_data still holds background stars that pass the corridor + PM-track
# selection. Stage 2 fits (1 - f) stream + f contamination, where the
# contamination is uniform inside the selection windows (phi2 corridor, the
# per-star PM-track window, the RV window), follows its own phi1 density
# (started from the Stage 1 background) and, for the full data set, the
# background CMD flow. Only Stage 2 uses it; Stages 3/4 take the stream part.
USE_CONTAMINATION = True
# Dirichlet prior on [stream, contamination]. GD-1 uses (20, 1), i.e.
# f ~ Beta(1, 20) with mean ~5%, but the AAU sideband estimate is ~50-60% of
# stream_data (wide PM windows for faint Gaia stars), so a flat prior is used here.
CONTAM_PRIOR = (1.0, 1.0)
# phi2 sidebands (deg from the track, outside the corridor) for the starting value of f
CONTAM_SIDEBAND = (1.5, 3.5)

NUM_STEPS = dict(bkg=5_000, stream=20_000, bkg_stream=1_000, full=10_000)
# Stage 3: False = only mixture-probs free (component parameters frozen at their
# Stage 1/2 fits); True = everything free, started from Stages 1/2. With
# everything free, raise NUM_STEPS["bkg_stream"] to ~5-10k and check the loss.
STAGE3_FREE_ALL = False

# Selection function for dataset 2 (stream IsochroneCMD term)
SELFN_MODE = "empirical"  # "empirical" (2D quantile of the data) or "hard_cut"
SELFN_PHI1_BIN = 3.0
SELFN_PHI2_BIN = 2.5
SELFN_QUANTILE = 0.98
SELFN_WIDTH = 0.15  # mag
# Stage 2 (stream_data) selection function. "gaia_completeness": the fraction of photometric-
# survey stars (region + hard CMD cut, before any PM cut) that have a Gaia PM, vs g0, in phi1
# bins of SELFN_STREAM_PHI1_BIN deg; the survey is the complete reference sample
# (scripts/gaia_completeness.py, 2026-12-06). Anything else: the old percentile proxy above.
SELFN_STREAM_MODE = "gaia_completeness"
SELFN_STREAM_PHI1_BIN = 6.0  # deg
