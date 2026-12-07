"""GD-1 reference quantities for the AAU vs GD-1 comparison figure (gd1_aau.py).

Copied from the GD-1 pipeline config (gd1-dr3/gd1/gd1_config.py) so this repository does not
need the GD-1 pipeline: the reference track (galstreams PB18 for phi2 and the PMs, extended past
its end with the shifted Ibata+24 track, constant beyond that) in the GD1Koposov10 frame, from
aau/static/gd1_track.json, and the Valluri+24 distance-modulus polynomial."""
import json
from pathlib import Path

import numpy as np

TRACK_FILE = Path(__file__).resolve().parents[1] / "static" / "gd1_track.json"
with open(TRACK_FILE) as _f:
    TRACK = json.load(_f)

TRACK_SOURCES = {"phi2": "PB18", "pm1": "PB18", "pm2": "PB18", "rv": "I24", "distance_kpc": "I21"}
TRACK_EXTENSION = "I24"

# Apparent distance modulus vs phi1 (Valluri+24, as in cats.CMD.Isochrone): DM = a phi1^2 + b phi1 + c
DISTMOD_COEFFS = (1 / 64**2, 100 / 64**2, (50 / 64) ** 2 + 18.82 - 4.45)


def _segment_arrays(name, key):
    seg = TRACK["segments"][name]
    x = np.asarray(seg["phi1"], dtype=float)
    y = np.array([np.nan if v is None else v for v in seg[key]], dtype=float)
    ok = np.isfinite(y)
    return x[ok], y[ok]


def track_value(phi1, key, source=None):
    """Reference track (phi2, pm1, pm2, rv, distance_kpc) at phi1, from TRACK_SOURCES[key]
    (or `source`), extended with the shifted TRACK_EXTENSION past its ends, constant beyond."""
    phi1 = np.asarray(phi1, dtype=float)
    src = TRACK_SOURCES[key] if source is None else source
    x, y = _segment_arrays(src, key)
    out = np.interp(phi1, x, y)
    ext = TRACK_EXTENSION
    if ext is not None and ext != src:
        xe, ye = _segment_arrays(ext, key)
        if len(xe) > 1:
            for edge, side in ((x[0], phi1 < x[0]), (x[-1], phi1 > x[-1])):
                if not np.any(side):
                    continue
                shift = np.interp(edge, x, y) - np.interp(edge, xe, ye)
                out = np.where(side, np.interp(phi1, xe, ye) + shift, out)
    return out
