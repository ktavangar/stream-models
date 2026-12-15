"""Pretrain a phi1-conditioned normalizing flow for the background CMD density.

The flow is used as a ``thalweg.distributions.FlowDensity`` term (through
``cmd_flow_density.CalibratedFlowDensity``) in the background component of
``initialize_stream.make_bkg_model_component``. As in the zuko-based
``stream_mapper`` models, it is trained once, ahead of time, by maximum
likelihood on off-stream (background) stars, then loaded as a frozen density
that the SVI fit does not update.

Examples
--------
Each stream pipeline selects the training sample (for AAU, the ``bkg_data``
table of the full data set). Notebook 3 then runs::

    target, condition, norm_stats = prepare_training_arrays(bkg_tbl, ("g_0", "r_0"))
    flow = build_flow(key, **flow_kwargs)
    flow, losses = train_flow(key, flow, target, condition, **train_kwargs)
    save_flow(prefix, flow, norm_stats, flow_kwargs, ("g_0", "r_0"))

which writes ``<prefix>.eqx`` (the weights) and ``<prefix>_meta.json`` (the
architecture and normalization statistics `load_flow` needs).

The command-line mode and ``create_background_table`` (a GD-1 background
selected with the CATS pawprint) were removed, so the code does not depend on
``cats``. Importing this module enables JAX 64-bit mode, to match the rest of
the pipeline.
"""

from __future__ import annotations




# Match the x64 setting used by the rest of the pipeline (run_full_gd1_model.py
# enables this at import time), so that a flow trained here can be
# deserialised/used downstream without a dtype (float32 vs float64) mismatch.
import jax
jax.config.update("jax_enable_x64", True)


import jax.numpy as jnp
import numpy as np
from flowjax.bijections import RationalQuadraticSpline
from flowjax.distributions import Normal
from flowjax.flows import masked_autoregressive_flow
from flowjax.train import fit_to_data

import matplotlib as mpl
import matplotlib.pyplot as plt
import cmasher as cmr
from astropy.table import Table
import astropy.units as u

from pathlib import Path
import equinox as eqx
import json
import pickle

COND_COLUMNS = ("phi1",) # conditioning variable(s) of the normalizing flow
CMAP = cmr.sunburst_r
RESID_CMAP = cmr.fusion


def load_background_table(
    pickle_path: str | Path,
    key: str = "bkg_data",
) -> Table:
    """Load a background table from a pickle.

    Parameters
    ----------
    pickle_path : str or path-like
        Pickle holding a dict with the table under ``key`` (or the table
        itself).
    key : str, optional
        Dict key of the table. Default ``"bkg_data"``.

    Returns
    -------
    astropy.table.Table
        The background table.
    """
    with open(pickle_path, "rb") as f:
        print(f"Loading background table from {pickle_path}...")
        obj = pickle.load(f)


    bkg_tbl = obj[key] if isinstance(obj, dict) else obj
    return bkg_tbl

def clean_bkg_data(
    bkg_tbl: Table,
    mag_param_names: tuple[str, str], 
    maxmag: float = None, 
    max_n: int = None, 
    seed: int = 42) -> Table:
    """Keep rows with valid magnitudes, optionally subsampled.

    Parameters
    ----------
    bkg_tbl : astropy.table.Table
        Background table.
    mag_param_names : tuple of str
        The two magnitude columns.
    maxmag : float
        Rows with either magnitude at or above this (or not positive) are
        removed.
    max_n : int, optional
        If set, keep a random subset of at most this many rows (in table
        order).
    seed : int, optional
        Seed of the subsample. Default 42.

    Returns
    -------
    astropy.table.Table
        The cleaned table.

    Raises
    ------
    ValueError
        If a magnitude column is missing.
    """
    mag1 = mag_param_names[0]
    mag2 = mag_param_names[1]

    # check that the magnitude parameters exist
    if mag1 not in bkg_tbl.colnames or mag2 not in bkg_tbl.colnames:
        raise ValueError("Specified magnitude parameters not found in background table.")
    
    # quality cut to keep only the rows with reasonable magnitude values
    clean_bkg_tbl = bkg_tbl[(bkg_tbl[mag1] > 0) & (bkg_tbl[mag2] > 0) & \
                       (bkg_tbl[mag1] < maxmag) & (bkg_tbl[mag2] < maxmag)]

    # sample from the bkg_data if there are too many points for the model to handle
    if max_n is not None and len(clean_bkg_tbl) > max_n:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(clean_bkg_tbl), size=max_n, replace=False)
        idx.sort()
        clean_bkg_tbl = clean_bkg_tbl[idx]

    return clean_bkg_tbl

def prepare_training_arrays(
    bkg_tbl: Table,
    mag_param_names: tuple[str, str],
    ranges: dict[str, tuple[float, float]] | None = None,
    range_sigma: float = 3.0,
) -> tuple[jax.Array, jax.Array, dict[str, dict[str, float]]]:
    """Standardized training arrays for the flow.

    Parameters
    ----------
    bkg_tbl : astropy.table.Table
        Background table with the magnitude columns and ``phi1``.
    mag_param_names : tuple of str
        The two magnitude columns (the event dimensions, in order).
    ranges : dict, optional
        ``{column: (lo, hi)}``. By default each column is standardized by its
        own mean and std. For a column in ``ranges`` the "mean" is the midpoint
        and the "std" the half width / ``range_sigma``, so [lo, hi] maps to
        [-range_sigma, +range_sigma]. Use it for skewed columns (e.g.
        magnitudes dominated by faint stars): the spline transformer only acts
        inside +/- ``rqs_interval`` (see `build_flow`), and with mean/std
        scaling the bright end can fall outside it, where the flow is the
        identity. Keep ``range_sigma`` below ``rqs_interval``.
    range_sigma : float, optional
        See ``ranges``. Default 3.

    Returns
    -------
    target : jax.Array, shape (N, 2)
        Standardized magnitudes.
    condition : jax.Array, shape (N, 1)
        Standardized phi1.
    norm_stats : dict
        ``{column: {"mean": float, "std": float}}``, needed to evaluate or
        sample the flow on raw data.
    """
    columns = {**{c: bkg_tbl[c] for c in mag_param_names}, **{c: bkg_tbl[c] for c in COND_COLUMNS}}

    norm_stats = {}
    standardized = {}
    ranges = {} if ranges is None else dict(ranges)
    for name, col in columns.items():
        arr = np.asarray(col, dtype="f8")
        if name in ranges:
            lo, hi = (float(v) for v in ranges[name])
            mean, std = 0.5 * (lo + hi), 0.5 * (hi - lo) / float(range_sigma)
        else:
            mean, std = float(np.mean(arr)), float(np.std(arr))
        norm_stats[name] = {"mean": mean, "std": std}
        standardized[name] = (arr - mean) / std

    target = jnp.stack([jnp.asarray(standardized[c]) for c in mag_param_names], axis=-1)
    condition = jnp.stack([jnp.asarray(standardized[c]) for c in COND_COLUMNS], axis=-1)
    return target, condition, norm_stats


def build_flow(
    key: jax.Array,
    *,
    cond_dim: int = 1,
    event_dim: int = 2,
    flow_layers: int = 8,
    nn_width: int = 50,
    nn_depth: int = 1,
    rqs_knots: int = 8,
    rqs_interval: float = 5.0,
):
    """Construct an untrained conditional masked-autoregressive flow.

    The transformer is a rational-quadratic spline (neural spline flow) rather
    than flowjax's default affine transformer, whose unbounded scale gave
    exploding samples (|value| ~ 1e6 in standardized units) for this data. The
    spline is the identity outside ``[-rqs_interval, rqs_interval]``, which keeps
    samples and log-probabilities stable; inputs are standardized, so a few sigma
    covers the data.

    Parameters
    ----------
    key : jax.Array
        PRNG key for the initial weights.
    cond_dim : int, optional
        Number of conditioning variables. Default 1 (phi1).
    event_dim : int, optional
        Number of event dimensions. Default 2.
    flow_layers : int, optional
        Number of flow layers. Default 8.
    nn_width : int, optional
        Width of the conditioner networks. Default 50.
    nn_depth : int, optional
        Depth of the conditioner networks. Default 1.
    rqs_knots : int, optional
        Spline knots. Default 8.
    rqs_interval : float, optional
        Half width of the spline interval, in standardized units. Default 5.

    Returns
    -------
    flowjax.distributions.Transformed
        The flow, with a standard-normal base.
    """
    transformer = RationalQuadraticSpline(knots=rqs_knots, interval=rqs_interval)
    return masked_autoregressive_flow(
        key,
        base_dist=Normal(jnp.zeros(event_dim)),
        transformer=transformer,
        cond_dim=cond_dim,
        flow_layers=flow_layers,
        nn_width=nn_width,
        nn_depth=nn_depth,
    )


def train_flow(
    key: jax.Array,
    flow,
    target: jax.Array,
    condition: jax.Array,
    *,
    learning_rate: float = 5e-4,
    max_epochs: int = 200,
    max_patience: int = 10,
    batch_size: int = 256,
    val_prop: float = 0.1,
    show_progress: bool = True,
):
    """Fit the flow by maximum likelihood to (target, condition) pairs.

    A wrapper around `flowjax.train.fit_to_data` with early stopping on a
    validation split.

    Parameters
    ----------
    key : jax.Array
        PRNG key.
    flow : flowjax distribution
        Flow from `build_flow`.
    target, condition : jax.Array
        Arrays from `prepare_training_arrays`.
    learning_rate : float, optional
        Adam learning rate. Default 5e-4.
    max_epochs : int, optional
        Default 200.
    max_patience : int, optional
        Epochs without validation improvement before stopping. Default 10.
    batch_size : int, optional
        Default 256.
    val_prop : float, optional
        Validation fraction. Default 0.1.
    show_progress : bool, optional
        Show a progress bar. Default True.

    Returns
    -------
    flow : flowjax distribution
        The trained flow (best validation loss).
    losses : dict
        Training and validation loss per epoch.
    """
    trained_flow, losses = fit_to_data(
        key,
        flow,
        (target, condition),
        learning_rate=learning_rate,
        max_epochs=max_epochs,
        max_patience=max_patience,
        batch_size=batch_size,
        val_prop=val_prop,
        show_progress=show_progress,
    )
    return trained_flow, losses


def save_flow(
    out_prefix: str | Path,
    flow,
    norm_stats: dict[str, dict[str, float]],
    flow_kwargs: dict,
    mag_param_names: tuple[str, str],
) -> None:
    """Save the flow weights and a metadata sidecar.

    Parameters
    ----------
    out_prefix : str or path-like
        Writes ``<out_prefix>.eqx`` and ``<out_prefix>_meta.json``.
    flow : flowjax distribution
        Trained flow.
    norm_stats : dict
        Standardization statistics from `prepare_training_arrays`.
    flow_kwargs : dict
        Keyword arguments of `build_flow` used for this flow.
    mag_param_names : tuple of str
        The event columns.
    """
    out_prefix = Path(out_prefix)
    eqx.tree_serialise_leaves(out_prefix.with_suffix(".eqx"), flow)
    meta = {
        "flow_kwargs": flow_kwargs,
        "norm_stats": norm_stats,
        "event_columns": list(mag_param_names),
        "cond_columns": list(COND_COLUMNS),
    }
    with open(f"{out_prefix}_meta.json", "w") as f:
        json.dump(meta, f, indent=2)


def load_flow(out_prefix: str | Path, key: jax.Array):
    """Rebuild a trained flow and its normalization statistics from disk.

    Parameters
    ----------
    out_prefix : str or path-like
        Prefix given to `save_flow`.
    key : jax.Array
        PRNG key for the skeleton flow (its weights are replaced).

    Returns
    -------
    flow : flowjax distribution
        The trained flow.
    norm_stats : dict
        Its standardization statistics.
    """
    out_prefix = Path(out_prefix)
    with open(f"{out_prefix}_meta.json") as f:
        meta = json.load(f)

    skeleton = build_flow(key, **meta["flow_kwargs"])
    flow = eqx.tree_deserialise_leaves(out_prefix.with_suffix(".eqx"), skeleton)
    return flow, meta["norm_stats"]


def make_diagnostic_plot(
    out_path: str | Path,
    flow,
    mag_param_names: tuple[str, str],
    target: jax.Array,
    condition: jax.Array,
    norm_stats: dict[str, dict[str, float]],
    losses: dict,
    key: jax.Array,
) -> None:
    """Save a comparison of real and flow-sampled CMD data.

    The flow is sampled at the same (standardized) phi1 as the data, so the panels
    compare directly. Top row: magnitude against magnitude for the data, the flow
    samples and their difference. Bottom row: the same as CMDs, with the
    fractional difference. (The loss-curve panel is currently commented out.)

    Parameters
    ----------
    out_path : str or path-like
        Output image.
    flow : flowjax distribution
        Trained flow.
    mag_param_names : tuple of str
        The event columns.
    target, condition : jax.Array
        Standardized training arrays.
    norm_stats : dict
        Standardization statistics.
    losses : dict
        Losses returned by `train_flow` (currently not drawn).
    key : jax.Array
        PRNG key for the samples.
    """
    n_draw = target.shape[0]
    # Sample the flow at the same conditioning (phi1) values as the real data,
    # so the two panels are directly comparable.
    samples = jax.vmap(lambda k, c: flow.sample(k, condition=c))(
        jax.random.split(key, n_draw), condition
    )

    def unstd(name, arr):
        s = norm_stats[name]
        return arr * s["std"] + s["mean"]

    real_mag1 = unstd(mag_param_names[0], np.asarray(target[:, 0]))
    real_mag2 = unstd(mag_param_names[1], np.asarray(target[:, 1]))
    flow_mag1 = unstd(mag_param_names[0], np.asarray(samples[:, 0]))
    flow_mag2 = unstd(mag_param_names[1], np.asarray(samples[:, 1]))

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    axes[0][0].hist2d(real_mag1, real_mag2, bins=200, range=[[10,23], [10,23]], norm=mpl.colors.LogNorm(), cmap=CMAP, rasterized=True)
    axes[0][0].set_title(f"Real background (N={n_draw})")

    axes[0][1].hist2d(flow_mag1, flow_mag2, bins=200, range=[[10,23], [10,23]], norm=mpl.colors.LogNorm(), cmap=CMAP, rasterized=True)
    axes[0][1].set_title("Flow samples (same phi1 values)")

    for ax in axes[0,:2]:
        ax.set_xlabel(f"{mag_param_names[0]}")
        ax.set_ylabel(f"{mag_param_names[1]}")
    
    axes[1][0].hist2d(real_mag1-real_mag2, real_mag1, bins=100, range=[[-0.5,1.5], [12, 23]], norm=mpl.colors.LogNorm(), cmap=CMAP, rasterized=True)
    axes[1][1].hist2d(flow_mag1 - flow_mag2, flow_mag1, bins=100, range=[[-0.5,1.5], [12, 23]], norm=mpl.colors.LogNorm(), cmap=CMAP, rasterized=True)
    H1, xe, ye, = np.histogram2d(real_mag1-real_mag2, real_mag1, bins=100, range=[[-0.5,1.5], [12, 23]])
    H2, _, _    = np.histogram2d(flow_mag1 - flow_mag2, flow_mag1, bins=100, range=[[-0.5,1.5], [12, 23]])
    resid = H1-H2
    vmax = np.nanmax(np.abs(resid))
    resid_im = axes[0][2].pcolormesh(xe, ye, resid.T, cmap=RESID_CMAP, vmin=-vmax, vmax=vmax, rasterized=True)
    fig.colorbar(resid_im, ax=axes[0][2])
    axes[1][0].pcolormesh(xe, ye, H1.T, norm=mpl.colors.LogNorm(), cmap=CMAP, rasterized=True)
    axes[1][1].pcolormesh(xe, ye, H2.T, norm=mpl.colors.LogNorm(), cmap=CMAP, rasterized=True)
    frac_resid_im = axes[1][2].pcolormesh(xe, ye, (resid/H2).T, cmap=RESID_CMAP, vmin=-1, vmax=1, rasterized=True)
    fig.colorbar(frac_resid_im, ax=axes[1][2])

    for ax in axes[1,:]:
        ax.set_xlabel(f"{mag_param_names[0]}  - {mag_param_names[1]}")
        ax.set_ylabel(f"{mag_param_names[1]}")
        ax.invert_yaxis()
        ax.set_ylim()
    axes[0,2].invert_yaxis()


    # axes[0,2].plot(losses["train"], label="train")
    # axes[0,2].plot(losses["val"], label="val")
    # axes[0,2].set_xlabel("epoch")
    # axes[0,2].set_ylabel("-log likelihood")
    # axes[0,2].set_title("Training curve")
    # axes[0,2].legend()
    axes[0,2].set_title("Data-Model Residual")
    axes[1,2].set_title("Data-Model Residual Fractional")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
