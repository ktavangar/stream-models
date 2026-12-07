"""
Plot helpers for the AAU SVI notebooks.

All of the plotting lives in the shared, stream-agnostic scripts/svi_plots.py.
This module only puts scripts/ on the path and fills in the AAU-specific
defaults (the CMD magnitude range of the full DES data set), so the AAU
notebooks can keep calling `ap.plot_dmr(...)` etc.
"""

from __future__ import annotations

import sys

import aau_config as cfg

if str(cfg.SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(cfg.SCRIPTS_DIR))

import svi_plots as _sp  # noqa: E402
from svi_plots import (  # noqa: E402, F401
    BLANK,
    CMAP,
    LABELS,
    RESID_CMAP,
    plot_component_densities,
    plot_dmr,
    plot_loss,
    plot_members,
    plot_offtrack_summary,
    plot_shape_residuals,
    stream_track_on_grid,
)


def plot_cmd_flow_check(cmd_flow, cmd_norm_stats, data, key, title="background CMD: data vs flow"):
    """Background CMD flow vs data, over the AAU full-DES magnitude range."""
    return _sp.plot_cmd_flow_check(cmd_flow, cmd_norm_stats, data, key,
                                   mag_range=(15, cfg.MAXMAG_FULL + 0.2), bins=80, title=title)
