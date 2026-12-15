"""Off-track against stream kinematics at the off-track features (command-line script).

In the style of the Tavangar & Price-Whelan (2025) figure: for each feature,
posterior histograms of the stream track (mu_phi1, mu_phi2, v_r) at the
feature's phi1 and of the off-track component's weight-averaged node
kinematics inside the feature::

    <STREAM>_WORK_DIR=... python offtrack_velocity_figure.py <stream> [gaia20p5|full] [--n 500]
        [--feature lo,hi[,phi2lo,phi2hi]] ...

``stream`` is aau, jhelum, phoenix, pal5 or jet (the script imports
``<prefix>_config`` and ``<prefix>_results``). Features are given with
``--feature`` (phi1 range, optional phi2 range), or else found automatically:
the (up to) ``--max-features`` phi1 windows with the most expected off-track
stars (posterior-mean node weights in 1 deg bins, smoothed, peaks with at least
``--min-stars`` stars; window = peak +/- ``--half-width`` deg, all phi2).

Off-track node kinematics are the model's physical values: with
``kinematics_gp`` the sampled ``loc_vals`` are the whitened GP ``z``, mapped
through the component's own transform (``center + half_width tanh(L z)``); with
the GP weight prior the node weights are ``softmax(mean + L z)``. Each
posterior draw gives one weighted mean per feature. The stream track is
evaluated with the same draws (``svi_analysis.kinematic_tracks``) at the
feature's weight-averaged phi1.
"""
import argparse
import importlib
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PREFIX = {"aau": "aau", "jhelum": "jhelum", "phoenix": "phx", "pal5": "pal5", "jet": "jet"}
COORDS = ("pm1", "pm2", "radial_velocity")
LABEL = {"pm1": r"$\mu_{\phi_1}$ [mas/yr]", "pm2": r"$\mu_{\phi_2}$ [mas/yr]", "radial_velocity": r"$v_r$ [km/s]"}
SHORT = {"pm1": r"$\mu_{\phi_1}$", "pm2": r"$\mu_{\phi_2}$", "radial_velocity": r"$v_r$"}


def physical(spec, value):
    """Apply a ``(transform, prior)`` parameter spec to a sampled value.

    Parameters
    ----------
    spec : object
        A coordinate parameter spec; only ``(callable, prior)`` tuples are
        transformed.
    value : array_like
        Sampled value.

    Returns
    -------
    object
        ``spec[0](value)`` for a transform spec, else ``value``.
    """
    if isinstance(spec, tuple) and callable(spec[0]):
        return spec[0](value)
    return value


def node_weights(spec, value):
    """Off-track node weights from a sampled mixing-distribution value.

    Parameters
    ----------
    spec : object
        The ``mixing_distribution`` spec of the off-track ``("phi1", "phi2")``
        term: a ``(transform, prior)`` tuple for the softmax and GP priors,
        otherwise the value is taken as unnormalized weights.
    value : array_like
        Sampled value.

    Returns
    -------
    numpy.ndarray
        Normalized node weights.
    """
    import jax
    import jax.numpy as jnp
    if isinstance(spec, tuple) and callable(spec[0]):
        d = spec[0](value)
        if hasattr(d, "logits"):
            return np.asarray(jax.nn.softmax(d.logits))
        return np.asarray(d.probs)
    v = jnp.asarray(value)
    return np.asarray(v / v.sum())


def main():
    """Parse the command line, sample the run's posterior and write the figure."""
    ap = argparse.ArgumentParser()
    ap.add_argument("stream")
    ap.add_argument("dataset", nargs="?", default="gaia20p5")
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--feature", action="append", default=[])
    ap.add_argument("--max-features", type=int, default=2)
    ap.add_argument("--min-stars", type=float, default=10.0)
    ap.add_argument("--half-width", type=float, default=1.5)
    ap.add_argument("--out", default=None)
    ap.add_argument("--book-style", action="store_true", help="figure-book style (scripts/figure_book)")
    a = ap.parse_args()

    sdir = ROOT / a.stream
    sys.path.insert(0, str(sdir))
    os.chdir(sdir / "notebooks")
    pre = PREFIX[a.stream]
    cfg = importlib.import_module(f"{pre}_config")
    ar = importlib.import_module(f"{pre}_results")
    import svi_analysis as sa
    import matplotlib.pyplot as plt

    if a.book_style:
        import matplotlib as mpl
        sys.path.insert(0, str(ROOT / "scripts" / "figure_book"))
        from make_stream_figures import STYLE
        mpl.rcParams.update(STYLE)
    R = ar.load_run(a.dataset, verbose=False)
    off = R.offtrack_model
    names = [c.name for c in R.mm.components] if hasattr(R.mm, "components") else ["background", "stream", "offtrack"]
    i_off = names.index("offtrack")
    locs = np.asarray(R.offtrack_phi12_locs)  # (K, 2)
    cp = off.coord_parameters
    coords = [c for c in COORDS if c in cp]

    samples, _ = sa.stream_param_samples(sa.stage_fits_from_files(R.files, R.stage3_free_all), n=a.n, verbose=False)
    n = sa.n_samples(samples)
    W = np.stack([node_weights(cp[("phi1", "phi2")]["mixing_distribution"], samples["offtrack:phi1-phi2:mixing_distribution"][i])
                  for i in range(n)])  # (n, K)
    L = {c: np.stack([np.asarray(physical(cp[c]["loc_vals"], samples[f"offtrack:{c}:loc_vals"][i])) for i in range(n)])
         for c in coords}
    f_off = np.asarray(samples["mixture-probs"])[:, i_off] if "mixture-probs" in samples else np.full(n, float(R.full_params["mixture-probs"][i_off]))
    n_off = R.n_run * f_off  # expected off-track stars per draw

    # features
    feats = []
    for s in a.feature:
        v = [float(x) for x in s.split(",")]
        feats.append((v[0], v[1], (v[2], v[3]) if len(v) == 4 else None))
    if not feats:
        edges = np.arange(R.coord_bounds["phi1"][0], R.coord_bounds["phi1"][1] + 1, 1.0)
        nb = np.histogram(locs[:, 0], edges, weights=(W * n_off[:, None]).mean(0))[0]
        sm = np.convolve(nb, [0.25, 0.5, 0.25], mode="same")
        ctr = 0.5 * (edges[1:] + edges[:-1])
        used = np.zeros_like(sm, bool)
        for _ in range(a.max_features):
            j = int(np.argmax(np.where(used, -1, sm)))
            if sm[j] * 3 < a.min_stars or used[j]:
                break
            feats.append((ctr[j] - a.half_width, ctr[j] + a.half_width, None))
            used[np.abs(ctr - ctr[j]) < 2 * a.half_width + 1] = True
    if not feats:
        print(f"{a.stream} {a.dataset}: no off-track feature with >= {a.min_stars} expected stars; no figure")
        return

    rows = []
    for lo, hi, p2 in feats:
        m = (locs[:, 0] >= lo) & (locs[:, 0] < hi)
        if p2 is not None:
            m &= (locs[:, 1] >= p2[0]) & (locs[:, 1] < p2[1])
        w = W[:, m]
        ws = w.sum(1)
        phi1_c = float(np.median((w * locs[m, 0]).sum(1) / ws))
        phi2_c = float(np.median((w * locs[m, 1]).sum(1) / ws))
        tracks = sa.kinematic_tracks(R.stream_model_mm, R.full_params, np.array([phi1_c]), samples=samples, coords=coords)
        r = {"lo": lo, "hi": hi, "phi2": p2, "phi1_c": phi1_c, "phi2_c": phi2_c,
             "n_stars": np.median(ws * n_off), "dist": float(np.atleast_1d(R.distance_kpc(np.array([phi1_c])))[0])}
        for c in coords:
            r[c] = (tracks[c]["loc_draws"][:, 0], (w * L[c][:, m]).sum(1) / ws)
        rows.append(r)

    fig, axes = plt.subplots(len(rows), len(coords), figsize=((2.37 if a.book_style else 3.6) * len(coords), (2.0 if a.book_style else 3.2) * len(rows)),
                             squeeze=False, constrained_layout=True)
    for ax_row, r in zip(axes, rows):
        tag = f"$\\phi_1$ {r['lo']:.1f} to {r['hi']:.1f}"
        for ax, c in zip(ax_row, coords):
            st, of = r[c]
            allv = np.concatenate([st, of])
            bins = np.linspace(*np.percentile(allv, [0.5, 99.5]), 31)
            ax.hist(st, bins=bins, histtype="step", density=True, color="C0", lw=1.5, label=f"stream {SHORT[c]}")
            ax.hist(of, bins=bins, histtype="step", density=True, color="C1", lw=1.5, label=f"off-track {SHORT[c]}")
            d = np.median(of - st)
            unit = "km/s" if c == "radial_velocity" else "mas/yr"
            extra = "" if c == "radial_velocity" else f" ({4.74047 * d * r['dist']:+.1f} km/s)"
            lo16, hi84 = np.percentile(of - st, [16, 84])
            ax.set_title(f"$\\Delta$ = {d:+.3f} [{lo16:+.3f}, {hi84:+.3f}] {unit}{extra}", fontsize=7 if a.book_style else 8)
            ax.set_xlabel(LABEL[c])
            ax.legend(fontsize=7, loc="upper left")
        ax_row[0].set_ylabel(f"{tag}\nnorm. post. density", fontsize=9)
    if not a.book_style:
        fig.suptitle(f"{getattr(cfg, 'STREAM_NAME', a.stream)} ({a.dataset}, DR4): stream vs off-track kinematics", fontsize=11)
    out = Path(a.out) if a.out else cfg.FIG_DIR / a.dataset / "offtrack_vs_stream_kinematics.png"
    fig.savefig(out, dpi=150)
    print(f"wrote {out}")
    for r in rows:
        s = f"  phi1 {r['lo']:.1f}..{r['hi']:.1f} (centre {r['phi1_c']:.1f}, phi2 {r['phi2_c']:+.2f}, ~{r['n_stars']:.0f} off-track stars, d {r['dist']:.1f} kpc):"
        for c in coords:
            st, of = r[c]
            s += f" d{c} {np.median(of - st):+.3f} [{np.percentile(of - st, 16):+.3f},{np.percentile(of - st, 84):+.3f}]"
        print(s)


if __name__ == "__main__":
    main()
