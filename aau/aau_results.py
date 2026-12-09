"""
Reload a finished AAU SVI run (notebook 4a or 4b) without refitting.

`load_run(dataset)` rebuilds the data arrays and the Stage 2-4 models exactly
as notebook 4 does, and loads the cached fits listed in
``svi_results/<dataset>/summary_<dataset>.pkl`` (written by the last cell of
notebook 4). Only the model construction is repeated, which takes seconds.

The returned namespace (same field names as gd1_pipeline/gd1_results.py) has what the post-SVI analysis (notebook 6,
scripts/svi_analysis.py) needs: the Stage 4 mixture ``mm`` and its parameters
``full_params`` (and the flat ``full_packed``), ``stream_model_mm``, the
``fits`` and ``files`` of each stage, run_data and the grids, the notebook-4
``members`` table, and ``distance_kpc(phi1, dm_offset=None)``, the distance the stream CMD term uses (isochrone
distance-modulus polynomial from notebook 1, plus the fitted ``dm_offset`` for
the full data set).
"""

from __future__ import annotations

import pickle
import warnings
from pathlib import Path
from types import SimpleNamespace

import aau_config as cfg
import aau_models as am  # noqa: F401  (enables x64, patches the track interpolation)
import aau_select as sel
import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
from thalweg.model import ComponentMixtureModel

import initialize_stream as init_stream
import svi_analysis as sa
from svi_helpers import load_CMD_flow, try_load_cached


def _median(model, fit):
    svi_results, guide = fit
    return model.expand_numpyro_params(guide.median(svi_results.params))


def _load(path):
    path = Path(path)
    if not path.exists():  # the run folder was moved (e.g. into old_runs/): look next to the summary
        alt = cfg.SVI_RESULTS_DIR / path.parent.name / path.name
        if alt.exists():
            path = alt
    d = try_load_cached(path)
    if d is None:
        msg = f"no cached fit at {path}; run notebook 4 for this data set first"
        raise FileNotFoundError(msg)
    return d["svi_results"], d["guide"]


def load_run(dataset, summary_path=None, verbose=True):
    summary_path = (cfg.SVI_RESULTS_DIR / dataset / f"summary_{dataset}.pkl") if summary_path is None else summary_path
    with open(summary_path, "rb") as f:
        summary = pickle.load(f)
    # fit files sit next to the summary; the stored absolute paths are only used if they are not there
    # (so a run folder can be moved or copied)
    here = Path(summary_path).parent
    files = {k: (here / Path(v).name if (here / Path(v).name).exists() else Path(v)) for k, v in summary["files"].items()}
    use_cmd = summary["use_cmd"]
    use_contam = summary.get("use_contamination", False)
    stage3_free_all = summary["stage3_free_all"]
    opts = dict(summary["offtrack_opts"])

    ds = sel.load_dataset(dataset)
    use_rv = summary["use_rv"]
    run_data, run_data_err = am.table_to_arrays(ds["run_data"], use_rv)
    bkg_data, _ = am.table_to_arrays(ds["bkg_data"], use_rv)
    stream_data, stream_data_err = am.table_to_arrays(ds["stream_data"], use_rv)
    coord_bounds, plot_grids = am.get_coord_bounds(run_data, use_rv)

    if use_cmd:
        cmd_flow, cmd_norm_stats = load_CMD_flow(cfg.CMD_FLOW_PREFIX)
        stream_isochrone = init_stream.load_stream_isochrone(cfg.ISOCHRONE_FILE)
        # the stream_data selection function the run used (runs before 2026-12-06: the percentile proxy)
        selfn_stream = am.make_stream_selection_function(ds, stream_data, mode=summary.get("selfn_stream_mode", "percentile"))
        selfn_run = am.make_selection_function(run_data, ds_name=dataset)
    else:
        cmd_flow = cmd_norm_stats = stream_isochrone = selfn_stream = selfn_run = None

    bkg_model = am.make_bkg(bkg_data, stream_data, coord_bounds, use_rv, cmd_flow=cmd_flow,
                            cmd_norm_stats=cmd_norm_stats)
    stream_model = am.make_stream(stream_data, coord_bounds, use_rv, stream_isochrone=stream_isochrone,
                                  selection_function=selfn_stream)
    if use_contam:
        contam_model = am.make_contamination(stream_model, stream_data, stream_data_err, coord_bounds, use_rv,
                                             cmd_flow=cmd_flow, cmd_norm_stats=cmd_norm_stats,
                                             selection_function=selfn_stream)
        stage2_model = ComponentMixtureModel(dist.Dirichlet(jnp.array(cfg.CONTAM_PRIOR)),
                                             components=[stream_model, contam_model])
    else:
        stage2_model = stream_model
    bkg_model_mm = am.make_bkg(run_data, stream_data, coord_bounds, use_rv, cmd_flow=cmd_flow,
                               cmd_norm_stats=cmd_norm_stats, gap_renormalize=False)
    stream_model_mm = am.make_stream(run_data, coord_bounds, use_rv, stream_isochrone=stream_isochrone,
                                     selection_function=selfn_run)
    stream_bkg_mm = ComponentMixtureModel(dist.Dirichlet(jnp.array([1.0, 1.0])),
                                          components=[bkg_model_mm, stream_model_mm])

    fits = {k: _load(files[k]) for k in ("bkg", "stream", "bkg_stream", "full")}
    bkg_params = _median(bkg_model, fits["bkg"])
    stage2_params = _median(stage2_model, fits["stream"])
    stream_params = stage2_params[stream_model.name] if use_contam else stage2_params

    packed = stream_bkg_mm.pack_params({bkg_model_mm.name: bkg_params, stream_model_mm.name: stream_params})
    fixed = {} if stage3_free_all else {k: v for k, v in packed.items() if k != "mixture-probs"}
    no_off_params = stream_bkg_mm.expand_numpyro_params(
        {**fixed, **fits["bkg_stream"][1].median(fits["bkg_stream"][0].params)})

    offtrack_model, offtrack_locs, _ = am.make_offtrack(stream_model_mm, no_off_params["stream"], run_data,
                                                        coord_bounds, use_rv, offtrack_dx=cfg.OFFTRACK_DX,
                                                        opts=opts)
    n_fit = np.shape(fits["full"][1].median(fits["full"][0].params).get(
        "offtrack:phi1-phi2:mixing_distribution", np.zeros(len(offtrack_locs))))[-1]
    if n_fit != len(offtrack_locs):
        msg = (f"the Stage 4 fit has {n_fit} off-track nodes but the rebuilt model has {len(offtrack_locs)}: "
               "OFFTRACK_DX / OFFTRACK_OPTS / OFFTRACK_MAX_TRACK_DPHI2 in aau_config differ from the run")
        raise ValueError(msg)
    if "offtrack_locs" in summary and (np.shape(summary["offtrack_locs"]) != np.shape(offtrack_locs)
                                       or not np.allclose(summary["offtrack_locs"], offtrack_locs)):
        msg = "the rebuilt off-track nodes differ from the ones saved by notebook 4 (aau_config changed?)"
        raise ValueError(msg)
    tied = {"offtrack": {init_stream.CMD_COORD: "stream"}} if use_cmd else None
    mm = ComponentMixtureModel(dist.Dirichlet(jnp.array([1.0, 1.0, 1.0])),
                               components=[bkg_model_mm, stream_model_mm, offtrack_model], tied_coordinates=tied)
    stage3_packed = mm.pack_params({bkg_model_mm.name: no_off_params[bkg_model_mm.name],
                                    stream_model_mm.name: no_off_params[stream_model_mm.name]})
    frozen = {k: v for k, v in stage3_packed.items() if not k.startswith("stream:phi2:")}
    full_packed = {**frozen, **fits["full"][1].median(fits["full"][0].params)}
    full_params = mm.expand_numpyro_params(dict(full_packed))

    # Distance: the isochrone distance-modulus polynomial (notebook 1), plus the
    # fitted IsochroneCMD dm_offset when the stream has a CMD term.
    coeffs = np.asarray(sel.load_isochrone()["distmod_coeffs"], dtype=float)
    dm_fit = 0.0
    if use_cmd:
        dm_fit = float(np.asarray(full_params["stream"][init_stream.CMD_COORD].get("dm_offset", 0.0)))

    def distance_kpc(phi1, dm_offset=None):
        return sa.distance_from_distmod(phi1, coeffs, dm_fit if dm_offset is None else dm_offset)

    results_dir = Path(summary_path).parent
    members = None
    mfile = results_dir / f"members_{dataset}.fits"
    if mfile.exists():
        import astropy.table as at

        members = at.Table.read(mfile)
        if len(members) != len(run_data["phi1"]):
            warnings.warn(f"{mfile.name} does not match run_data (different run?); ignoring it", stacklevel=2)
            members = None

    if verbose:
        print(f"[{dataset}] fits: " + ", ".join(f"{k}={files[k].name}" for k in fits))
        print(f"use_rv={use_rv} use_cmd={use_cmd} use_contamination={use_contam} stage3_free_all={stage3_free_all}")
        print(f"run_data: {len(run_data['phi1'])} stars; mixture-probs [bkg, stream, offtrack] = "
              f"{np.round(np.asarray(full_params['mixture-probs']), 4)}")
        if "mixture_probs" in summary:
            d = np.max(np.abs(np.asarray(summary["mixture_probs"]) - np.asarray(full_params["mixture-probs"])))
            print(f"  (summary from notebook 4: {np.round(summary['mixture_probs'], 4)}, max diff {d:.1e})")
        print(f"distance modulus offset dm_offset = {dm_fit:+.3f} mag")

    coords = ["phi2", "pm1", "pm2"] + (["radial_velocity"] if use_rv else [])
    return SimpleNamespace(
        dataset=dataset, ds=ds, summary=summary, files=files, fits=fits, results_dir=results_dir,
        use_rv=use_rv, use_cmd=use_cmd, use_contamination=use_contam, stage3_free_all=stage3_free_all,
        offtrack_opts=opts, run_data=run_data, run_data_err=run_data_err, n_run=len(run_data["phi1"]),
        stream_data=stream_data, stream_data_err=stream_data_err, coord_bounds=coord_bounds,
        plot_grids=plot_grids, coords=coords, members=members,
        stream_model=stream_model, stage2_model=stage2_model, stage2_params=stage2_params,
        stream_params=stream_params, stream_bkg_mm=stream_bkg_mm, no_off_params=no_off_params,
        bkg_model_mm=bkg_model_mm, stream_model_mm=stream_model_mm, offtrack_model=offtrack_model, mm=mm,
        offtrack_phi12_locs=np.asarray(offtrack_locs), stage3_packed=stage3_packed, full_packed=full_packed,
        full_params=full_params, distmod_coeffs=coeffs, dm_offset=dm_fit,
        dm_offset_site=f"stream:{'-'.join(init_stream.CMD_COORD)}:dm_offset" if use_cmd else None,
        distance_kpc=distance_kpc, track=li21_track,
        cmd_shift=sel.dataset_cmd_shift(ds),
    )


def li21_track(phi1, coord):
    """Li+21 (galstreams) track in this pipeline's coordinates, for comparison plots."""
    key = {"radial_velocity": "rv"}.get(coord, coord)
    return cfg.track_value(phi1, key)
