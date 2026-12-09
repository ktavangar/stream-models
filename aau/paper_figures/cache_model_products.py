"""Cache the model-derived quantities the paper figures need, from the finished
Stage 4 fits (no fitting is done here: the runs are rebuilt with
aau_results.load_run and the saved SVI guides are only evaluated / sampled).

    python cache_model_products.py base     # paper_style.WORK        (AAU_PAPER_WORK, default aau/dr4_run_fiducial)
    python cache_model_products.py dr3      # paper_style.WORK_DR3    (AAU_PAPER_WORK_DR3, default aau/dr3_run_fiducial; Fig. 14)

The run's config is chosen at import time from AAU_WORK_DIR / AAU_OFFTRACK_DENSITY,
so each run is a separate process; make_all.py calls this script when a cache
file is missing. Output: cache/model_<run>.npz with
  - phi1_edges, phi2_edges, dens_stream, dens_offtrack: model sky densities
    (stars / deg^2) of the full DES run on a 0.1 x 0.05 deg grid;
  - track_phi1, track_<c>_lo/med/hi: posterior track percentiles;
  - <feat>_stream_<c>, <feat>_off_<c>: posterior draws (N_DRAW) of the stream track at the
    feature's weighted phi1 and of the off-track component's node-weighted mean, for
    c in pm1, pm2, radial_velocity (same construction as scripts/offtrack_velocity_figure.py);
  - <feat>_phi1c, <feat>_phi2c, <feat>_nstars, <feat>_dist.
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
AAU = HERE.parent
ROOT = AAU.parent
sys.path.insert(0, str(HERE))
import paper_style as _ps  # noqa: E402  (paths from the AAU_PAPER_* environment variables)
RUNS = {"base": (_ps.WORK, "1"), "dr3": (_ps.WORK_DR3, "1")}
N_DRAW = 1000
# features: phi1 range, offset above the fitted track (deg) for the spur nodes
FEATURES = {"spur": (4.6, 7.0, 0.3, 2.0), "kink": (-13.0, -10.0, 0.3, 3.0)}


def main(run):
    wd, dens = RUNS[run]
    os.environ["AAU_WORK_DIR"] = str(wd)
    os.environ["AAU_OFFTRACK_DENSITY"] = dens
    # AAU_PAPER_CODE_DIR: the aau_*.py code to rebuild the run with (default aau/; an old run needs the
    # code snapshot it was fit with, e.g. aau/old_runs/aau_repro_A for the spur run)
    code = Path(os.environ.get("AAU_PAPER_CODE_DIR") or AAU)
    sys.path.insert(0, str(ROOT / "scripts"))
    sys.path.insert(0, str(code))
    os.chdir(wd / "notebooks" if (wd / "notebooks").is_dir() else wd)
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import aau_results as ar
    import svi_analysis as sa
    from offtrack_velocity_figure import node_weights, physical

    R = ar.load_run("full", verbose=True)
    import aau_config as _cfg
    from pathlib import Path as _P
    # fit files recorded with absolute paths: if the run folder moved, use the run's own svi_results
    R.files = {k: (v if _P(v).exists() else str(_cfg.SVI_RESULTS_DIR / _P(v).parent.name / _P(v).name))
               for k, v in R.files.items()}
    names = [c.name for c in R.mm.components]
    i_str, i_off = names.index("stream"), names.index("offtrack")
    mp = np.asarray(R.full_params["mixture-probs"])
    out = {}

    # ---- sky densities on a fine grid
    e1 = np.arange(R.coord_bounds["phi1"][0], R.coord_bounds["phi1"][1] + 1e-9, 0.1)
    e2 = np.arange(R.coord_bounds["phi2"][0], R.coord_bounds["phi2"][1] + 1e-9, 0.05)
    grids = {k: np.asarray(v) for k, v in R.plot_grids.items()}
    grids["phi1"], grids["phi2"] = e1, e2
    area = np.diff(e1)[None, :] * np.diff(e2)[:, None]

    def proj(comp, pars, n):
        fig, ax = plt.subplots()
        _, _, pcm = comp.plot_model_projections(ndata=n, grids=grids, pars=pars,
                                                grid_coord_names=[("phi1", "phi2")], axes=ax, label=False)
        a = np.asarray(pcm[0].get_array())
        a = a.reshape(len(e2) - 1, len(e1) - 1) if a.ndim == 1 else a
        plt.close(fig)
        return a

    out["phi1_edges"], out["phi2_edges"] = e1, e2
    out["dens_stream"] = proj(R.mm.components[i_str], R.full_params["stream"], mp[i_str] * R.n_run) / area
    out["dens_offtrack"] = proj(R.mm.components[i_off], R.full_params["offtrack"], mp[i_off] * R.n_run) / area
    out["offtrack_locs"] = np.asarray(R.offtrack_phi12_locs)
    out["mixture_probs"] = mp
    print("densities:", out["dens_stream"].sum() * area.mean(), out["dens_offtrack"].sum() * area.mean())

    # ---- posterior draws
    off = R.offtrack_model
    cp = off.coord_parameters
    coords = [c for c in ("pm1", "pm2", "radial_velocity") if c in cp]
    samples, _ = sa.stream_param_samples(sa.stage_fits_from_files(R.files, R.stage3_free_all), n=N_DRAW, verbose=False)
    n = sa.n_samples(samples)
    W = np.stack([node_weights(cp[("phi1", "phi2")]["mixing_distribution"],
                               samples["offtrack:phi1-phi2:mixing_distribution"][i]) for i in range(n)])
    L = {c: np.stack([np.asarray(physical(cp[c]["loc_vals"], samples[f"offtrack:{c}:loc_vals"][i]))
                      for i in range(n)]) for c in coords}
    # per-node intrinsic dispersions (fixed arrays if the model did not fit them)
    S = {}
    for c in coords:
        k = f"offtrack:{c}:scale_vals"
        if k in samples:
            S[c] = np.stack([np.asarray(physical(cp[c]["scale_vals"], samples[k][i])) for i in range(n)])
        else:
            S[c] = np.broadcast_to(np.asarray(cp[c]["scale_vals"], float), L[c].shape)
    f_off = (np.asarray(samples["mixture-probs"])[:, i_off] if "mixture-probs" in samples
             else np.full(n, mp[i_off]))
    n_off = R.n_run * f_off
    locs = out["offtrack_locs"]

    xs = np.linspace(*R.coord_bounds["phi1"], 341)
    tr = sa.kinematic_tracks(R.stream_model_mm, R.full_params, xs, samples=samples,
                             coords=["phi2"] + coords)
    out["track_phi1"] = xs
    for c in ["phi2"] + coords:
        lo, med, hi = np.percentile(tr[c]["loc_draws"], [16, 50, 84], axis=0)
        out[f"track_{c}_lo"], out[f"track_{c}_med"], out[f"track_{c}_hi"] = lo, med, hi
        wlo, wmed, whi = np.percentile(tr[c]["width_draws"], [16, 50, 84], axis=0)
        out[f"track_{c}_width_med"] = wmed
    trk_phi2 = np.interp(locs[:, 0], xs, out["track_phi2_med"])

    for name, (lo, hi, dlo, dhi) in FEATURES.items():
        m = (locs[:, 0] >= lo) & (locs[:, 0] < hi) & (locs[:, 1] - trk_phi2 > dlo) & (locs[:, 1] - trk_phi2 < dhi)
        w = W[:, m]
        ws = w.sum(1)
        p1c = float(np.median((w * locs[m, 0]).sum(1) / ws))
        p2c = float(np.median((w * locs[m, 1]).sum(1) / ws))
        kt = sa.kinematic_tracks(R.stream_model_mm, R.full_params, np.array([p1c]), samples=samples, coords=coords)
        out[f"{name}_phi1c"], out[f"{name}_phi2c"] = p1c, p2c
        out[f"{name}_nstars"] = ws * n_off
        out[f"{name}_dist"] = float(np.atleast_1d(R.distance_kpc(np.array([p1c])))[0])
        out[f"{name}_nnodes"] = int(m.sum())
        s = f"{run} {name}: phi1 {lo}..{hi}, {m.sum()} nodes, centre ({p1c:.2f}, {p2c:.2f}), " \
            f"~{np.median(ws * n_off):.0f} stars, d {out[f'{name}_dist']:.1f} kpc |"
        for c in coords:
            st = kt[c]["loc_draws"][:, 0]
            of = (w * L[c][:, m]).sum(1) / ws
            out[f"{name}_stream_{c}"], out[f"{name}_off_{c}"] = st, of
            # dispersions: stream intrinsic width at the feature; off-track = the weighted node mixture's
            # total intrinsic dispersion, sqrt(sum w (sigma_k^2 + (mu_k - mean)^2))
            out[f"{name}_stream_{c}_width"] = kt[c]["width_draws"][:, 0]
            out[f"{name}_off_{c}_disp"] = np.sqrt((w * (S[c][:, m] ** 2 + (L[c][:, m] - of[:, None]) ** 2)).sum(1) / ws)
            d = of - st
            s += f" d{c} {np.median(d):+.3f} [{np.percentile(d, 16):+.3f},{np.percentile(d, 84):+.3f}]"
        print(s)

    f = _ps.CACHE / f"model_{run}.npz"
    f.parent.mkdir(exist_ok=True)
    out["run_fingerprint"] = np.array(_ps.run_fingerprint(wd))  # load_model remakes the cache when this changes
    np.savez_compressed(f, **out)
    print("wrote", f)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "base")
