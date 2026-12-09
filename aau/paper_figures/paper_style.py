"""Shared style and data loading for the AAU spur paper figures (AAS / ApJ).

Widths: COL = 3.5 in (single column), PAGE = 7.1 in (two columns).
Colours (Okabe & Ito colour-blind safe, used the same way in every figure):
  STREAM  on-track stream members (blue)
  SPUR    off-track / spur members (vermillion)
  FIELD   field / all stars (grey)
  DR3     Gaia DR3 quantities (reddish purple); DR4 uses SPUR or STREAM by population.
All data come from existing outputs: no fit is rerun.
"""
import os
import pickle
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
AAU = HERE.parent
ROOT = AAU.parent
# Inputs and outputs (2026-12-06: set by environment variables so a run folder's notebook 7
# can make every figure from its own run; defaults = aau/dr4_run_fiducial):
#   AAU_PAPER_WORK        the DR4 full-DES run (data/, svi_results/)          [aau/dr4_run_fiducial]
#   AAU_PAPER_DR3_DATA    data/ of the DR3 run (Fig. 5, 6, 14)                   [aau/dr3_run_fiducial/data]
#   AAU_PAPER_WORK_DR3    the DR3 full-DES run, for its model density (Fig. 14)  [aau/dr3_run_fiducial]
#   AAU_PAPER_SPUR_DIR    spur_members.fits etc.                                [WORK/figures/paper/spur]
#   AAU_PAPER_OUT         where the figures go                                 [WORK/figures/paper]
#   AAU_PAPER_CACHE       model products (cache_model_products.py)              [OUT/cache]
_env = lambda k, d: Path(os.environ[k]).expanduser() if os.environ.get(k) else d
WORK = _env("AAU_PAPER_WORK", AAU / "dr4_run_fiducial")
DR3_DATA = _env("AAU_PAPER_DR3_DATA", AAU / "dr3_run_fiducial" / "data")
WORK_DR3 = _env("AAU_PAPER_WORK_DR3", AAU / "dr3_run_fiducial")
OUT = _env("AAU_PAPER_OUT", WORK / "figures" / "paper")
SPUR_DIR = _env("AAU_PAPER_SPUR_DIR", OUT / "spur")
CACHE = _env("AAU_PAPER_CACHE", OUT / "cache")
OUT.mkdir(parents=True, exist_ok=True)

COL, PAGE = 3.5, 7.1
STREAM = "#303F48"
SPUR = "#D83646"
FIELD = "0.62"
DR3 = "#910AA5"
TRACK = "k"
P = 0.5

# analysis windows (aau/_run_logs/spur_phi1_5p5.py, spur_counts.py)
PHI1_WIN = (4.5, 7)           # phi1 window for spur / same-phi1 stream members
SPUR_BOX = (4.5, 7, 0.4, 1.2)  # phi1 lo, hi, dphi2 lo, hi (above the fitted track)
CONTROL_PHI1 = ((-1.0, 4.5), (7.0, 11.0))
KINK = (-11.0, 1.5)

PHI1 = r"$\phi_1$ [deg]"
PHI2 = r"$\phi_2$ [deg]"
DPHI2 = r"$\phi_2 - \phi_2^{\rm track}$ [deg]"
MU1 = r"$\mu_{\phi_1}$"
MU2 = r"$\mu_{\phi_2}$"
MASYR = r"[mas\,yr$^{-1}$]"


def _latex_ok():
    if shutil.which("latex") is None or shutil.which("dvipng") is None:
        return False
    try:
        with plt.rc_context({"text.usetex": True}):
            fig = plt.figure(figsize=(1, 1))
            fig.text(0.5, 0.5, r"$\phi_1$ test \textbf{x}")
            with tempfile.TemporaryDirectory() as d:
                fig.savefig(Path(d) / "t.pdf")
            plt.close(fig)
        return True
    except Exception:
        return False


USETEX = os.environ.get("PAPER_USETEX", "auto")
USETEX = _latex_ok() if USETEX == "auto" else USETEX == "1"


def setup():
    rc = {
        "font.size": 8.5, "axes.labelsize": 9, "axes.titlesize": 8.5, "legend.fontsize": 7,
        "xtick.labelsize": 8, "ytick.labelsize": 8,
        "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
        "xtick.minor.visible": True, "ytick.minor.visible": True,
        "xtick.major.size": 3.5, "ytick.major.size": 3.5, "xtick.minor.size": 2, "ytick.minor.size": 2,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.minor.width": 0.5, "ytick.minor.width": 0.5,
        "axes.linewidth": 0.6, "lines.linewidth": 1.0, "patch.linewidth": 0.6,
        "legend.frameon": False, "legend.handlelength": 1.5, "legend.borderaxespad": 0.4,
        "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42, "ps.fonttype": 42, "image.interpolation": "nearest",
        "figure.constrained_layout.use": True,
        "figure.constrained_layout.h_pad": 0.02, "figure.constrained_layout.w_pad": 0.02,
    }
    if USETEX:
        rc.update({"text.usetex": True, "font.family": "serif", "font.serif": ["Times"],
                   "text.latex.preamble": r"\usepackage{newtxtext,newtxmath}" if _has_newtx() else r"\usepackage{mathptmx}"})
    else:
        rc.update({"text.usetex": False, "font.family": "serif", "font.serif": ["STIXGeneral", "Times New Roman", "Times"],
                   "mathtext.fontset": "stix"})
    plt.rcParams.update(rc)


def _has_newtx():
    k = shutil.which("kpsewhich")
    if k is None:
        return False
    r = subprocess.run([k, "newtxmath.sty"], capture_output=True, text=True)
    return bool(r.stdout.strip())


def save(fig, name):
    """Vector PDF (dense layers rasterized at 300 dpi by the caller via rasterized=True) + 200 dpi PNG."""
    fig.savefig(OUT / f"{name}.pdf", dpi=300)
    fig.savefig(OUT / f"{name}.png", dpi=200)
    plt.close(fig)
    for ext in ("pdf", "png"):
        f = OUT / f"{name}.{ext}"
        print(f"wrote {f} ({f.stat().st_size / 1024:.0f} kB)")


def panel_label(ax, s, x=0.025, y=0.95, ha="left", **kw):
    ax.text(x, y, f"({s})", transform=ax.transAxes, ha=ha, va="top", fontsize=8.5, **kw)


# --------------------------------------------------------------------------- data
def _import_aau(work=WORK):
    os.environ.setdefault("AAU_WORK_DIR", str(work))
    for p in (str(AAU), str(ROOT / "scripts")):
        if p not in sys.path:
            sys.path.insert(0, p)


def load_full_run():
    """DR4 full-DES run: run_data + Stage 4 memberships + fitted track (as in spur_phi1_5p5.py)."""
    import astropy.table as at
    ds = pickle.load(open(WORK / "data" / "aau_dataset_full.pkl", "rb"))
    run = ds["run_data"]
    mem = at.Table.read(WORK / "svi_results" / "full" / "members_full.fits")
    assert len(mem) == len(run) and np.all(np.asarray(mem["des_id"]) == np.asarray(run["des_id"]))
    summ = pickle.load(open(WORK / "svi_results" / "full" / "summary_full.pkl", "rb"))
    T = summ["stream_track"]
    trk = {k: (lambda x, k=k: np.interp(x, T["phi1"], T[k])) for k in
           ("phi2", "phi2_width", "pm1", "pm1_width", "pm2", "pm2_width", "radial_velocity", "radial_velocity_width")}
    d = dict(ds=ds, run=run, mem=mem, summ=summ, trk=trk)
    x = np.asarray(run["phi1"], float)
    y = np.asarray(run["phi2"], float)
    d.update(
        x=x, y=y, dy=y - trk["phi2"](x), g=np.asarray(run["g_0"], float),
        gr=np.asarray(run["g_0"], float) - np.asarray(run["r_0"], float),
        pm1=np.asarray(run["pm_phi1_cosphi2_unrefl"], float), pm2=np.asarray(run["pm_phi2_unrefl"], float),
        e1=np.asarray(run["pm1_error"], float), e2=np.asarray(run["pm2_error"], float),
        has=np.asarray(run["has_pm"], bool), ps=np.asarray(mem["p_stream"], float), po=np.asarray(mem["p_offtrack"], float),
        rv=np.asarray(run["radial_velocity"], float), rve=np.asarray(run["radial_velocity_error"], float),
    )
    d["r1"] = d["pm1"] - trk["pm1"](x)
    d["r2"] = d["pm2"] - trk["pm2"](x)
    d["pm_sel"] = d["has"] & (np.abs(d["r1"]) < 2 * np.hypot(trk["pm1_width"](x), d["e1"]) + 0.1) & \
        (np.abs(d["r2"]) < 2 * np.hypot(trk["pm2_width"](x), d["e2"]) + 0.1)
    win = (x > PHI1_WIN[0]) & (x < PHI1_WIN[1])
    d["win"] = win
    d["spur_mem"] = (d["po"]+d["ps"] > P) & win & (d["dy"] > 0.4)
    d["str_mem"] = (d["po"]+d["ps"] > P) & win & (d["dy"] < 0.4)
    return d


def load_dr3_run():
    """DR3 full-DES data set (DR3_DATA), same columns."""
    ds = pickle.load(open(DR3_DATA / "aau_dataset_full.pkl", "rb"))
    return ds["run_data"]


RUN_DIRS = {"base": lambda: WORK, "dr3": lambda: WORK_DR3}


def run_fingerprint(work):
    """Identifies a finished full run: path, size and modification time of its summary_full.pkl and of
    the Stage 4 fit file the summary points to. Rerunning notebook 4b changes it."""
    res = Path(work) / "svi_results" / "full"
    summ = res / "summary_full.pkl"
    if not summ.exists():
        return ""
    files = [summ]
    try:
        full = Path(pickle.load(open(summ, "rb"))["files"]["full"])
        files.append(res / full.name if (res / full.name).exists() else full)
    except Exception:
        pass
    return ";".join(f"{f.resolve()}:{f.stat().st_size}:{f.stat().st_mtime_ns}" for f in files if f.exists())


def load_model(run="base", verbose=True):
    """Model products of `run`, (re)made by cache_model_products.py whenever the cache is missing, predates
    the current outputs of that run (fingerprint mismatch: notebook 4b was rerun), or was made without
    a fingerprint."""
    f = CACHE / f"model_{run}.npz"
    fp = run_fingerprint(RUN_DIRS[run]())
    if f.exists():
        z = np.load(f)
        old = str(z["run_fingerprint"]) if "run_fingerprint" in z.files else None
        if old == fp:
            return dict(z)
        if verbose:
            print(f"model cache {f.name} is {'from an older run' if old else 'unversioned'}: remaking it")
    subprocess.run([sys.executable, str(HERE / "cache_model_products.py"), run], check=True, cwd=HERE)
    return dict(np.load(f))


def isochrone_and_shift(ds):
    _import_aau()
    import aau_select as sel
    iso = sel.load_isochrone()
    return iso, sel.dataset_cmd_shift(ds), sel


def wmean(v, e):
    w = 1 / e ** 2
    return np.sum(w * v) / np.sum(w), 1 / np.sqrt(np.sum(w))
