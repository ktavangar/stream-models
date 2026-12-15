"""SVI fitting helpers shared by the stream pipelines.

`run_SVI` (Adam with a step-wise cosine schedule, gradient clipping and
optional per-parameter learning-rate multipliers), saving and loading fits
(`save_svi_result`, `try_load_cached`), point estimates from a guide
(`get_svi_params`), loaders for the CMD flow and isochrone, and a soft prior on
the stream fraction (`make_stream_frac_prior`).

`load_real_data`, `table_to_arrays`, `get_coord_bounds` and
`create_svi_datasets` are the original GD-1 (CATS-based) data path; the newer
pipelines use ``stream_models.table_to_arrays`` and their own
``get_coord_bounds``. Importing this module enables JAX 64-bit mode.
"""
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np


import numpyro
import numpyro.distributions as dist
from numpyro.infer import SVI, Predictive, Trace_ELBO
from numpyro.infer.autoguide import AutoNormal
import optax

import gala.coordinates as gc
import pyia
import astropy.coordinates as coord
import astropy.units as u
import astropy.table as at

from pathlib import Path
import pickle
import cloudpickle

import initialize_stream as init_stream
import pretrain_bkg_cmd_flow as cmd_flow_pretrain


_CANDIDATE_ROOTS = [
    Path(__file__).resolve().parents[1],  # repository root
    Path.cwd().parent,
    Path.cwd(),
]
ROOT_DIR = next((p for p in _CANDIDATE_ROOTS if (p / "data").exists() and (p / "scripts").exists()), _CANDIDATE_ROOTS[0])
DATA_DIR = ROOT_DIR / "data"

def load_real_data(filename):
    ## ADD STREAM_DATA LATER
    """Load the CATS-processed run, background and stream tables (GD-1 path).

    Parameters
    ----------
    filename : str or path-like
        Pickle with ``run_data``, ``bkg_data``, ``stream_data`` and
        ``pawprint``.

    Returns
    -------
    run_data, bkg_data, stream_data : astropy.table.Table
        With ``pm1``/``pm2`` columns added.
    pawprint : object
        The CATS pawprint.
    """
    with open(filename, "rb") as f:
        post_cats = pickle.load(f)

    run_data_ = post_cats["run_data"]
    run_data_["pm1"] = run_data_["pm_phi1_cosphi2_unrefl"]
    run_data_["pm2"] = run_data_["pm_phi2_unrefl"]

    bkg_data_ = post_cats["bkg_data"]
    bkg_data_["pm1"] = bkg_data_["pm_phi1_cosphi2_unrefl"]
    bkg_data_["pm2"] = bkg_data_["pm_phi2_unrefl"]

    stream_data_ = post_cats["stream_data"]
    stream_data_["pm1"] = stream_data_["pm_phi1_cosphi2_unrefl"]
    stream_data_["pm2"] = stream_data_["pm_phi2_unrefl"]

    pawprint = post_cats["pawprint"]
    print(f"Loaded cached CATS-processed data from {filename}")

    return run_data_, bkg_data_, stream_data_, pawprint


def table_to_arrays(tbl):
    """Convert an astropy Table to the ragged ``(data, err)`` format (GD-1 path).

    Rows with invalid photometry are removed. Masked pm/rv rows are dropped per
    coordinate (instead of the old fill with value 0 and error 1e4), so each
    kinematic coordinate has its own, generally shorter, arrays, stored with its
    ``<coord>_phi1``, ``<coord>_phi2`` and ``<coord>_valid`` arrays for
    conditioning. Expects columns ``pm1``, ``pm2``, ``radial_velocity``, their
    ``*_error`` columns, ``g_0`` and ``r_0``.

    Parameters
    ----------
    tbl : astropy.table.Table
        The stars.

    Returns
    -------
    data : dict
    err : dict
    """
    tbl = tbl.copy()

    # Drop rows with invalid/sentinel PS1 photometry (e.g. missing-photometry
    # placeholders around -999) BEFORE building the data dict, so the CMD
    # term never sees them. phi1/phi2/PS_g/PS_r are treated as always-present
    # for every remaining star (unlike pm1/pm2/radial_velocity, which are
    # ragged below).
    good_phot = (tbl["g_0"] > 0) & (tbl["g_0"] < 30) & (tbl["r_0"] > 0) & (tbl["r_0"] < 30)
    tbl = tbl[good_phot]

    data = {
        "phi1": jnp.array(tbl["phi1"], dtype="f8"),
        "phi2": jnp.array(tbl["phi2"], dtype="f8"),
    }
    err = {}

    # CMD columns, needed for the background model's flow term. Every star
    # surviving the photometry cut above has valid (PS_g, PS_r), so this
    # coordinate's own phi1 subsample is just the full `data["phi1"]`.
    # FIX TO MAKE MORE GENERAL LATER
    data["PS_g"] = jnp.array(tbl["g_0"], dtype="f8")
    data["PS_r"] = jnp.array(tbl["r_0"], dtype="f8")
    data[init_stream._phi1_key(init_stream.CMD_COORD)] = data["phi1"]

    # pm1/pm2/radial_velocity are ragged: not every star has a good
    # measurement, so each is masked and subset independently (rather than
    # sentinel-filled to a shared length), and each coordinate's own valid
    # phi1 subsample is tagged alongside it via `_phi1_key`.
    for coord, err_col in [
        ("pm1", "pm1_error"),
        ("pm2", "pm2_error"),
        ("radial_velocity", "radial_velocity_error"),
    ]:
        col = tbl[coord]
        err_col_data = tbl[err_col]
        valid = jnp.ones(len(tbl), dtype=bool)
        if hasattr(col, "mask"):
            valid = valid & jnp.array(~col.mask)
        if hasattr(err_col_data, "mask"):
            valid = valid & jnp.array(~err_col_data.mask)

        data[coord] = jnp.array(col, dtype="f8")[valid]
        err[coord] = jnp.array(err_col_data, dtype="f8")[valid]
        data[init_stream._phi1_key(coord)] = data["phi1"][valid]
        data[init_stream._phi2_key(coord)] = data["phi2"][valid]
        # Full-length boolean mask (aligned with data["phi1"]) marking which
        # stars survived into this coordinate's ragged subsample -- needed
        # to scatter this coordinate's per-star values (e.g. log-probs) back
        # into a full-length array later, e.g. in `make_lp_dict`/
        # `_make_lp_dict`. See `init_stream._valid_mask_key`/`_scatter_ragged_lp`.
        data[init_stream._valid_mask_key(coord)] = valid

    return data, err


def get_coord_bounds(run_data, pawprint):
    """Coordinate bounds and plot grids from the data range (GD-1 path).

    The inputs are the ragged, valid-only arrays from `table_to_arrays`, so no
    sentinel filtering is needed (it would drop genuine near-zero values).

    Parameters
    ----------
    run_data : dict
        Ragged run data.
    pawprint : object
        Unused; kept for the call signature.

    Returns
    -------
    coord_bounds : dict
        ``{coord: (lo, hi)}`` for phi1, phi2, pm1, pm2, radial_velocity.
    plot_grids : dict
        ``{coord: linspace}``.
    """
    # if pawprint is not None:
    #     return init_stream.get_bounds_and_grids(run_data, pawprint)

    phi1_lim = (jnp.min(run_data["phi1"]), jnp.max(run_data["phi1"]))
    phi2_lim = (jnp.min(run_data["phi2"]), jnp.max(run_data["phi2"]))
    pm1_lim = tuple(jnp.percentile(run_data["pm1"], jnp.array([0, 100.0])))
    pm2_lim = tuple(jnp.percentile(run_data["pm2"], jnp.array([0, 100.0])))
    rv_lim = tuple(jnp.percentile(run_data["radial_velocity"], jnp.array([0, 100.0])))

    coord_bounds = {"phi1": phi1_lim, "phi2": phi2_lim, "pm1": pm1_lim, "pm2": pm2_lim, "radial_velocity": rv_lim}
    plot_grids = {
        "phi1": jnp.linspace(*phi1_lim, 512),
        "phi2": jnp.linspace(*phi2_lim, 128),
        "pm1": jnp.linspace(*pm1_lim, 128),
        "pm2": jnp.linspace(*pm2_lim, 128),
        "radial_velocity": jnp.linspace(*rv_lim, 128),
    }
    return coord_bounds, plot_grids


def _lr_mult(name, lr_multipliers):
    m = 1.0
    for pat, mult in lr_multipliers.items():
        if pat in name:
            m *= float(mult)
    return m


def _lr_label(name, lr_multipliers):
    """``optax.multi_transform`` label of a parameter: its total multiplier as a string."""
    return repr(_lr_mult(name, lr_multipliers))


def _all_lr_labels(lr_multipliers):
    """Every possible total multiplier (products over subsets of the patterns)."""
    labels = {1.0}
    for mult in lr_multipliers.values():
        labels |= {l * float(mult) for l in labels}
    return {repr(l) for l in labels}


def run_SVI(model, init_params, data, err=None,
            num_steps=10_000, GuideFunction=AutoNormal,
            adaptive_lr=True, init_lr=5e-3, num_particles=3,
            keys=None, lr_multipliers=None):
    """Fit a model with SVI, starting from given parameter values.

    With ``adaptive_lr`` the optimizer is gradient clipping (10) plus Adam with a
    schedule: constant ``init_lr`` for the first eighth of the steps, then two
    cosine decays (to ``init_lr/10`` and ``init_lr/100``).

    Parameters
    ----------
    model : thalweg.ModelComponent or thalweg.ComponentMixtureModel
        The model (called as ``model(data=..., err=...)``).
    init_params : dict
        Packed (flat numpyro site) starting values. ``init_to_value`` only
        matches flat site names, so pack nested values with
        ``model.pack_params`` first.
    data : dict
        Ragged data.
    err : dict, optional
        Errors of the kinematic coordinates.
    num_steps : int, optional
        Default 10000.
    GuideFunction : type, optional
        Autoguide class. Default `numpyro.infer.autoguide.AutoNormal`.
    adaptive_lr : bool, optional
        Use the schedule above (default True); otherwise ``ClippedAdam`` at a
        constant ``init_lr``.
    init_lr : float, optional
        Default 5e-3.
    num_particles : int, optional
        ELBO particles. Default 3 (1 is enough with convolved errors).
    keys : sequence of jax.Array, optional
        Two PRNG keys (init and run). Default from ``PRNGKey(42)``.
    lr_multipliers : dict, optional
        ``{substring: multiplier}`` matched against the guide's parameter names,
        e.g. ``{"mixing_distribution": 10.0}``; a parameter takes the product
        of all matching multipliers, applied after Adam's normalization.
        Requires ``adaptive_lr=True``.

    Returns
    -------
    svi_results : numpyro.infer.svi.SVIRunResult
    guide : numpyro.infer.autoguide.AutoGuide

    Raises
    ------
    ValueError
        If ``lr_multipliers`` is given without ``adaptive_lr``.
    """
    if keys is None:
        keys = jax.random.split(jax.random.PRNGKey(42), num=2)

    if adaptive_lr:
        eighth_steps = num_steps // 8
        quarter_steps = num_steps // 4
        half_steps = num_steps // 2

        lr_schedule = optax.join_schedules(
            schedules=[
                optax.constant_schedule(init_lr),
                optax.cosine_decay_schedule(init_value=init_lr, decay_steps=quarter_steps + eighth_steps, alpha=1e-1),
                optax.cosine_decay_schedule(init_value=init_lr / 10, decay_steps=quarter_steps + eighth_steps, alpha=1e-1),
            ],
            boundaries=[eighth_steps, half_steps],
        )
        if lr_multipliers:
            def _label(params):
                return {k: _lr_label(k, lr_multipliers) for k in params}
            optimizer = optax.chain(
                optax.clip(10.0),
                optax.adam(learning_rate=lr_schedule),
                optax.multi_transform(
                    {lab: optax.scale(float(lab)) for lab in _all_lr_labels(lr_multipliers)},
                    _label,
                ),
            )
        else:
            optimizer = optax.chain(optax.clip(10.0), optax.adam(learning_rate=lr_schedule))
    else:
        if lr_multipliers:
            raise ValueError("lr_multipliers requires adaptive_lr=True")
        optimizer = numpyro.optim.ClippedAdam(init_lr)

    guide = GuideFunction(model, init_loc_fn=numpyro.infer.init_to_value(values=init_params))

    svi = SVI(model, guide, optimizer, Trace_ELBO(num_particles=num_particles))
    with numpyro.validation_enabled(), jax.debug_nans():
        init_state = svi.init(keys[0], init_params=init_params, data=data, err=err)
        svi_results = svi.run(rng_key=keys[1], num_steps=num_steps, init_state=init_state, data=data, err=err)

    return svi_results, guide


def get_svi_params(model, data, svi_results, guide, num_samples=1, key=None):
    """Nested parameters at the median of guide samples.

    Parameters
    ----------
    model : thalweg.ModelComponent or thalweg.ComponentMixtureModel
        The fitted model.
    data : dict
        Data (passed to ``Predictive``).
    svi_results : numpyro.infer.svi.SVIRunResult
        The SVI result.
    guide : numpyro.infer.autoguide.AutoGuide
        The guide.
    num_samples : int, optional
        Number of guide samples. Default 1.
    key : jax.Array, optional
        PRNG key. Default ``PRNGKey(12345)``.

    Returns
    -------
    dict
        Nested parameters.
    """
    if key is None:
        key = jax.random.PRNGKey(12345)
    pred_dist = Predictive(guide, params=svi_results.params, num_samples=num_samples)
    pars_ = pred_dist(key, data=data)
    pars = {
        k: jnp.median(v, axis=0)
        for k, v in pars_.items()
        if k != "_auto_latent"
    }
    return model.expand_numpyro_params(pars)


def save_svi_result(filename, svi_results, guide, params=None):
    # NOTE: the CMD flow term embeds a flowjax/equinox flow object, which in
    # turn holds references to JAX internals (e.g. jax.nn.softplus) that the
    # stdlib `pickle` module cannot serialize reliably ("Can't pickle
    # <function softplus ...>: it's not the same object as
    # jax._src.nn.functions.softplus"). `cloudpickle` serializes by value
    # rather than by reference and handles this correctly, so it's used here
    # instead of `pickle` for any SVI result/guide that might reference the
    # CMD flow (i.e. anything from the background model onward).
    """Save an SVI fit with cloudpickle.

    Parameters
    ----------
    filename : str or path-like
        Output pickle.
    svi_results : numpyro.infer.svi.SVIRunResult
        The SVI result.
    guide : numpyro.infer.autoguide.AutoGuide
        The guide.
    params : dict, optional
        Extra parameters to store.
    """
    d = {"svi_results": svi_results, "guide": guide}
    if params is not None:
        d["params"] = params
    with open(filename, "wb") as f:
        cloudpickle.dump(d, f)


def load_svi_result(filename):
    """Load a fit saved by `save_svi_result`.

    Parameters
    ----------
    filename : str or path-like
        The pickle.

    Returns
    -------
    dict
        ``{"svi_results", "guide"[, "params"]}``.
    """
    with open(filename, "rb") as f:
        return cloudpickle.load(f)


def try_load_cached(filename):
    """Load a cached fit, or return None if it is missing or unreadable.

    A corrupt file (e.g. from an interrupted run) is reported and treated as
    missing, so the caller refits instead of crashing.

    Parameters
    ----------
    filename : pathlib.Path
        The pickle.

    Returns
    -------
    dict or None
    """
    if not filename.exists():
        return None
    try:
        return load_svi_result(filename)
    except Exception as exc:
        print(f"Cached file at {filename} could not be loaded ({exc!r}); refitting instead.")
        return None


def create_svi_datasets(filename=None):
    """Ragged run, background and stream data sets from a CATS pickle (GD-1 path).

    Keeps stars with phi1 > -80.

    Parameters
    ----------
    filename : str or path-like
        Pickle as for `load_real_data`, also holding ``iso_obj``.

    Returns
    -------
    tuple
        ``(run_data, run_data_err, bkg_data, bkg_data_err, stream_data,
        stream_data_err, iso_obj, pawprint)``.
    """
    if filename is None:
        print("No filename provided for cached data; computing from scratch.")

    with open(filename, "rb") as f:
        post_cats = pickle.load(f)
    iso_obj = post_cats['iso_obj']


    run_data_, bkg_data_, stream_data_, pawprint = load_real_data(filename)
    run_data_ = run_data_[run_data_['phi1'] > -80]
    bkg_data_ = bkg_data_[bkg_data_['phi1'] > -80]
    stream_data_ = stream_data_[stream_data_['phi1'] > -80]

    print(f"run_data: {len(run_data_)} rows, bkg_data: {len(bkg_data_)} rows, stream_data: {len(stream_data_)} rows")

    run_data, run_data_err = table_to_arrays(run_data_)
    bkg_data, bkg_data_err = table_to_arrays(bkg_data_)
    stream_data, stream_data_err = table_to_arrays(stream_data_)

    coord_bounds, plot_grids = get_coord_bounds(run_data, pawprint)
    phi1_lim = coord_bounds["phi1"]

    return run_data,run_data_err,bkg_data,bkg_data_err,stream_data,stream_data_err,iso_obj,pawprint

def load_CMD_flow(cmd_flow_prefix, flow_key=42):
    """Load the pretrained background CMD flow if it exists.

    Parameters
    ----------
    cmd_flow_prefix : pathlib.Path
        Prefix of ``<prefix>.eqx`` and ``<prefix>_meta.json``.
    flow_key : int, optional
        Seed for the skeleton flow. Default 42.

    Returns
    -------
    cmd_flow, cmd_norm_stats
        The flow and its statistics, or ``(None, None)`` if not found.
    """
    flow_key = jax.random.key(flow_key)
    if (cmd_flow_prefix.with_suffix(".eqx")).exists() and Path(f"{cmd_flow_prefix}_meta.json").exists():
        cmd_flow, cmd_norm_stats = cmd_flow_pretrain.load_flow(cmd_flow_prefix, flow_key)
        print(f"Loaded pretrained CMD flow from {cmd_flow_prefix}.eqx")
    else:
        cmd_flow, cmd_norm_stats = None, None
        print(f"No pretrained CMD flow found at {cmd_flow_prefix}.eqx -- please train first")

    return cmd_flow, cmd_norm_stats

def load_stream_isochrone(iso_path):
    """Load the stream isochrone if it exists.

    Parameters
    ----------
    iso_path : pathlib.Path
        Isochrone json (``initialize_stream.load_stream_isochrone``).

    Returns
    -------
    dict or None
        The isochrone, or None (no stream CMD term) if the file is missing.
    """
    if iso_path.exists():
        stream_isochrone = init_stream.load_stream_isochrone(iso_path)
        print(f"Loaded stream isochrone CMD track from {iso_path}")
    else:
        stream_isochrone = None
        print(
            f"No stream isochrone found at {iso_path} -- proceeding "
            "WITHOUT a stream CMD term (stream_isochrone=None). Run "
            "`python scripts/generate_stream_isochrone.py` on a machine with "
            "network access and copy the resulting .json file here to enable it."
    )
    return stream_isochrone


def make_stream_frac_prior(f_target, order_of_magnitude=1.0):
    """Soft prior on the stream fraction for a two-component ``mixture-probs``.

    A drop-in replacement for ``dist.Dirichlet(jnp.array([1.0, 1.0]))`` in a
    background + stream ``ComponentMixtureModel``. It is a Normal in log-odds,
    pushed through ``StickBreakingTransform`` (the transform ``AutoNormal`` uses
    for simplex sites), so it is a Gaussian pull in the guide's unconstrained
    space with a nonzero gradient everywhere. A hard cutoff, like the flat
    Dirichlet(1, 1), gives zero gradient inside its range and does not help SVI
    leave the corner where the stream fraction collapses to ~0.

    ``len(stream_data) / len(run_data)`` is a reasonable anchor (if anything a
    slight over-estimate, since the stream_data cuts are built not to exclude
    members). The prior adds a single O(1) term to the loss, so it cannot
    override the likelihood; it only nudges SVI away from the near-zero corner.

    Parameters
    ----------
    f_target : float
        Central stream fraction, e.g.
        ``len(stream_data["phi1"]) / len(run_data["phi1"])``.
    order_of_magnitude : float, optional
        1-sigma width in decades: with the default 1, the 16th and 84th
        percentiles of the stream fraction are near ``f_target / 10`` and
        ``f_target * 10``.

    Returns
    -------
    numpyro.distributions.Distribution
        ``event_shape == (2,)``, support the simplex, values
        ``[1 - f_stream, f_stream]`` (the ``[background, stream]`` order).
    """
    f_target = jnp.asarray(f_target)
    # NOTE: StickBreakingTransform's FIRST simplex output component is the
    # first stick-breaking fraction, sigmoid(y) itself (not its complement)
    # -- so to get index 0 (bkg) large and index 1 (stream) small, the base
    # Normal must be centered on logit(1 - f_target), not logit(f_target).
    # Getting this backwards silently swaps which component is "bkg" and
    # which is "stream" -- verified numerically before writing this.
    loc = jnp.log((1 - f_target) / f_target)
    scale = order_of_magnitude * jnp.log(10.0)

    base = dist.Normal(loc=jnp.array([loc]), scale=jnp.array([scale])).to_event(1)
    return dist.TransformedDistribution(base, dist.transforms.StickBreakingTransform())