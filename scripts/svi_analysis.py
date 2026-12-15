"""Post-SVI analysis shared by the stream pipelines.

Linear density, kinematic tracks with uncertainties, velocity dispersions,
export and plots. Nothing here is stream specific: the functions take plain
objects (the Stage 4 mixture model, a flat dict of its numpyro parameters
("packed", as fitted), the cached SVI fits of each stage, and a distance as an
array or callable).

Uncertainties
-------------
Each parameter is sampled from the guide of the last stage in which it was
free (`stream_param_samples`):

* Stage 4 ("full"): ``stream:phi2:*``, the off-track parameters and
  ``mixture-probs``.
* Stage 3 ("bkg_stream"): only if it was fitted with everything free.
* Stage 2 ("stream"): every other stream site (phi1 density, pm/RV tracks and
  widths, ``IsochroneCMD`` nuisance parameters such as ``dm_offset``).

Samples from different stages are independent draws (as mean-field guides
assume anyway). The bands are the guide widths, which are usually too narrow,
and are conditional on the parameters each later stage kept frozen.

The widths are the intrinsic (error-deconvolved) stream dispersions, since the
model convolves each component with the per-star errors.

Examples
--------
::

    fits = stage_fits_from_files(files, stage3_free_all)
    samples, source = stream_param_samples(fits, n=500)
    dens = linear_density(mm, packed, grids, n_run, samples=samples)
    tracks = kinematic_tracks(mm["stream"], params, phi1_grid, samples=samples)
    disp = velocity_dispersion(tracks, distance_kpc)
    save_tracks(prefix, tracks, disp, dens)
    plot_summary(tracks, dens, members=...)
"""

from __future__ import annotations

import pickle
from pathlib import Path

import cloudpickle
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

import initialize_stream as init_stream

K_MASYR_KPC = 4.740470463533348  # km/s per (mas/yr * kpc)
TRACK_COORDS = ("phi2", "pm1", "pm2", "radial_velocity")

LABELS = {
    "phi1": r"$\phi_1$ [deg]",
    "phi2": r"$\phi_2$ [deg]",
    "pm1": r"$\mu_{\phi_1}$ [mas/yr]",
    "pm2": r"$\mu_{\phi_2}$ [mas/yr]",
    "radial_velocity": r"$v_r$ [km/s]",
}
WIDTH_LABELS = {
    "phi2": r"$\sigma_{\phi_2}$ [deg]",
    "pm1": r"$\sigma_{\mu_{\phi_1}}$ [mas/yr]",
    "pm2": r"$\sigma_{\mu_{\phi_2}}$ [mas/yr]",
    "radial_velocity": r"$\sigma_{v_r}$ [km/s]",
}
DISP_LABELS = {
    "3d": r"$\sigma_{3D}$",
    "tangential": r"$\sigma_{\rm tan}$",
    "pm1": r"$\sigma_{v,\phi_1}$",
    "pm2": r"$\sigma_{v,\phi_2}$",
    "radial_velocity": r"$\sigma_{v_r}$",
}


# -----------------------------------------------------------------------------
# Cached fits and posterior samples
# -----------------------------------------------------------------------------
def load_fit(path):
    """Load a cached SVI fit.

    Parameters
    ----------
    path : str or path-like
        Pickle written by ``svi_helpers.save_svi_result``.

    Returns
    -------
    svi_results : numpyro.infer.svi.SVIRunResult
    guide : numpyro.infer.autoguide.AutoGuide
    """
    with open(path, "rb") as f:
        d = cloudpickle.load(f)
    return d["svi_results"], d["guide"]


def stage_fits_from_files(files, stage3_free_all=False, stream_name="stream"):
    """Stages to sample from, latest first.

    Parameters
    ----------
    files : dict
        Maps ``"stream"``, ``"bkg_stream"`` and ``"full"`` to the cached fits.
    stage3_free_all : bool, optional
        Whether Stage 3 was fitted with every parameter free (then it is
        included). Default False.
    stream_name : str, optional
        Name of the stream component. Default ``"stream"``.

    Returns
    -------
    list of tuple
        ``[(stage, path, prefixes)]``. ``prefixes=None`` keeps every site of the
        stage's guide; otherwise only sites starting with one of the prefixes
        (so the Stage 2/3 ``mixture-probs`` and the contamination component are
        skipped).
    """
    keep = (f"{stream_name}:",)
    fits = [("full", files["full"], None)]
    if stage3_free_all:
        fits.append(("bkg_stream", files["bkg_stream"], keep))
    fits.append(("stream", files["stream"], keep))
    return fits


def stream_param_samples(stage_fits, n=500, seed=0, verbose=True):
    """Posterior samples of every site, each from the latest stage that has it.

    Parameters
    ----------
    stage_fits : list of tuple
        ``[(stage, fit, prefixes)]``, latest first, where ``fit`` is a path to a
        cached fit or an ``(svi_results, guide)`` tuple; see
        `stage_fits_from_files`.
    n : int, optional
        Number of samples. Default 500.
    seed : int, optional
        PRNG seed. Default 0.
    verbose : bool, optional
        Print how many sites come from each stage. Default True.

    Returns
    -------
    samples : dict
        ``{numpyro site: array of shape (n, ...)}``.
    source : dict
        ``{numpyro site: stage}``.
    """
    key = jax.random.PRNGKey(seed)
    samples, source = {}, {}
    for i, (stage, fit, prefixes) in enumerate(stage_fits):
        svi_results, guide = load_fit(fit) if isinstance(fit, (str, Path)) else fit
        s = guide.sample_posterior(jax.random.fold_in(key, i), svi_results.params, sample_shape=(n,))
        for k, v in s.items():
            if k in samples or (prefixes is not None and not k.startswith(tuple(prefixes))):
                continue
            samples[k] = np.asarray(v)
            source[k] = stage
    if verbose:
        by_stage = {}
        for k, st in source.items():
            by_stage.setdefault(st, []).append(k)
        for st, ks in by_stage.items():
            print(f"{st:>10}: {len(ks):3d} sites, e.g. {', '.join(sorted(ks)[:3])}")
    return samples, source


def n_samples(samples):
    """Return the number of draws in a samples dict."""
    return len(next(iter(samples.values())))


def params_for_sample(mm, packed, samples, i):
    """Nested parameters with one posterior draw substituted.

    Parameters
    ----------
    mm : thalweg.ComponentMixtureModel
        The mixture.
    packed : dict
        Flat numpyro parameters of ``mm``.
    samples : dict
        Samples from `stream_param_samples`.
    i : int
        Index of the draw. Sites not in ``packed`` are ignored.

    Returns
    -------
    dict
        Nested parameters of ``mm``.
    """
    p = dict(packed)
    p.update({k: v[i] for k, v in samples.items() if k in packed})
    return mm.expand_numpyro_params(p)


def _pct(a, q=(16, 50, 84)):
    lo, med, hi = np.percentile(np.asarray(a), q, axis=0)
    return {"lo": lo, "med": med, "hi": hi}


# -----------------------------------------------------------------------------
# Linear density
# -----------------------------------------------------------------------------
def _component_names(mm):
    return list(mm.component_names)


def _density_fn(mm, grids, n_run, components):
    """Jitted function: packed parameters to ``{component: stars/deg}`` on the phi1 cell centres."""
    names = _component_names(mm)
    g = {"phi1": jnp.asarray(grids["phi1"]), "phi2": jnp.asarray(grids["phi2"])}
    dphi2 = jnp.diff(g["phi2"])

    def f(packed):
        params = mm.expand_numpyro_params(packed)
        probs = jnp.asarray(params["mixture-probs"])
        out = {}
        for name in components:
            _, ln = mm[name].evaluate_on_2d_grids(pars=params[name], grids=g, grid_coord_names=[("phi1", "phi2")])
            p = jnp.exp(ln[("phi1", "phi2")])  # (n_phi2, n_phi1) cells
            out[name] = n_run * probs[names.index(name)] * (p * dphi2[:, None]).sum(axis=0)
        return out

    return jax.jit(f)


def linear_density_once(mm, packed, grids, n_run, components=("stream", "offtrack")):
    """Linear density of each component at one set of parameters.

    ``N_run * f_comp * integral p(phi1, phi2) dphi2`` at the phi1 cell centres.

    Parameters
    ----------
    mm : thalweg.ComponentMixtureModel
        The mixture.
    packed : dict
        Flat numpyro parameters of ``mm``.
    grids : dict
        phi1 and phi2 cell edges.
    n_run : int
        Number of stars the mixture was fitted to.
    components : sequence of str, optional
        Default ``("stream", "offtrack")``.

    Returns
    -------
    dict
        ``{"phi1": centres, component: stars/deg}``.
    """
    d = _density_fn(mm, grids, n_run, list(components))({k: jnp.asarray(v) for k, v in packed.items()})
    out = {"phi1": 0.5 * (np.asarray(grids["phi1"])[:-1] + np.asarray(grids["phi1"])[1:])}
    out.update({k: np.asarray(v) for k, v in d.items()})
    return out


def linear_density(mm, packed, grids, n_run, samples=None, n_draws=200, components=("stream", "offtrack")):
    """Linear density (stars/deg) at the fitted parameters, with posterior bands.

    ``N_run`` is the number of stars the mixture was fitted to, so this is the
    density of stars that pass the selection (not completeness corrected).

    Parameters
    ----------
    mm : thalweg.ComponentMixtureModel
        The mixture.
    packed : dict
        Flat numpyro parameters of ``mm``.
    grids : dict
        phi1 and phi2 cell edges.
    n_run : int
        Number of stars the mixture was fitted to.
    samples : dict, optional
        Samples from `stream_param_samples`; if given, percentiles are added.
    n_draws : int, optional
        Largest number of draws to evaluate. Default 200.
    components : sequence of str, optional
        Default ``("stream", "offtrack")``; components not in ``mm`` are
        skipped.

    Returns
    -------
    dict
        ``"phi1"`` (cell centres), ``"best"`` (``{component: density}`` plus
        ``"total"``), and with samples ``"pct"`` (16/50/84 percentiles as
        ``{"lo", "med", "hi"}``) and ``"draws"``.
    """
    components = [c for c in components if c in _component_names(mm)]
    base = {k: jnp.asarray(v) for k, v in packed.items()}
    f = _density_fn(mm, grids, n_run, components)
    x = 0.5 * (np.asarray(grids["phi1"])[:-1] + np.asarray(grids["phi1"])[1:])
    best = {k: np.asarray(v) for k, v in f(base).items()}
    out = {"phi1": x, "best": {**best, "total": sum(best[c] for c in components)}}
    if samples is not None:
        n = min(n_draws, n_samples(samples))
        draws = {c: [] for c in components}
        for i in range(n):  # same pytree structure every call, so f compiles once
            d = f({**base, **{k: jnp.asarray(v[i]) for k, v in samples.items() if k in base}})
            for c in components:
                draws[c].append(np.asarray(d[c]))
        draws = {c: np.asarray(v) for c, v in draws.items()}
        draws["total"] = sum(draws[c] for c in components)
        out["pct"] = {c: _pct(v) for c, v in draws.items()}
        out["draws"] = draws
    return out


# -----------------------------------------------------------------------------
# Kinematic tracks and dispersions
# -----------------------------------------------------------------------------
def _track_evaluator(stream_model, coord, x):
    """Compile ``make_stream_track`` for one coordinate with jit + vmap.

    Uses the same knots, spline order (e.g. a phi2 ``spline_k=1``) and clipping
    as the model.
    """
    x = jnp.asarray(x)

    def one(loc_vals, scale_vals):
        p = {coord: {"loc_vals": loc_vals, "scale_vals": scale_vals}}
        return init_stream.make_stream_track(stream_model, p, coords=[coord])[coord](x)

    return jax.jit(jax.vmap(one))


def kinematic_tracks(stream_model, params, phi1_grid, samples=None, coords=TRACK_COORDS, stream_name="stream"):
    """Track (loc) and intrinsic width (scale) of the stream in each coordinate.

    Parameters
    ----------
    stream_model : thalweg.ModelComponent
        The stream component.
    params : dict
        Nested parameters of the model holding the stream (e.g. the Stage 4
        ``full_params``), or the stream's own parameters.
    phi1_grid : array_like
        Where to evaluate.
    samples : dict, optional
        Samples from `stream_param_samples`; adds percentiles and draws.
    coords : sequence of str, optional
        Default phi2, pm1, pm2, radial_velocity (those in the model).
    stream_name : str, optional
        Default ``"stream"``.

    Returns
    -------
    dict
        ``{"phi1": grid, coord: {"best": (loc, width)}}``; with samples each
        coordinate also has ``"loc"`` and ``"width"`` (percentile dicts) and
        ``"loc_draws"``, ``"width_draws"``.
    """
    sp = params.get(stream_name, params)
    coords = [c for c in coords if c in stream_model.coord_distributions]
    x = np.asarray(phi1_grid)
    out = {"phi1": x}
    for c in coords:
        f = _track_evaluator(stream_model, c, x)
        loc, w = f(jnp.asarray(sp[c]["loc_vals"])[None], jnp.asarray(sp[c]["scale_vals"])[None])
        out[c] = {"best": (np.asarray(loc[0]), np.asarray(w[0]))}
        if samples is None:
            continue
        n = n_samples(samples)
        lv = samples.get(f"{stream_name}:{c}:loc_vals")
        sv = samples.get(f"{stream_name}:{c}:scale_vals")
        lv = np.broadcast_to(np.asarray(sp[c]["loc_vals"]), (n, len(sp[c]["loc_vals"]))) if lv is None else lv
        sv = np.broadcast_to(np.asarray(sp[c]["scale_vals"]), (n, len(sp[c]["scale_vals"]))) if sv is None else sv
        L, W = f(jnp.asarray(lv), jnp.asarray(sv))
        L, W = np.asarray(L), np.asarray(W)
        out[c].update(loc=_pct(L), width=_pct(W), loc_draws=L, width_draws=W)
    return out


def dm_offset_along(phi1, dm_offset, dm_knots=None, dm_spline_k=3):
    """Distance-modulus offset along phi1.

    Parameters
    ----------
    phi1 : array_like
        Where to evaluate.
    dm_offset : float or array_like
        Constant offset (``dm_knots`` None): a scalar or ``(n,)`` samples.
        phi1-dependent offset: the knot values, ``(K,)`` or ``(n, K)`` samples.
    dm_knots : array_like, optional
        Knots of a phi1-dependent offset (the spline ``IsochroneCMD`` uses).
    dm_spline_k : int, optional
        Spline order. Default 3.

    Returns
    -------
    numpy.ndarray
        Shape ``(len(phi1),)`` or ``(n, len(phi1))``.
    """
    phi1 = np.asarray(phi1, dtype=float)
    off = np.asarray(dm_offset, dtype=float)
    if dm_knots is None:
        return off[:, None] + 0 * phi1[None] if off.ndim else np.full_like(phi1, float(off))
    from thalweg.distributions.isochrone_cmd import dm_offset_curve

    def f(v):
        return dm_offset_curve(jnp.asarray(dm_knots), v, jnp.asarray(phi1), dm_spline_k)

    return np.asarray(jax.vmap(f)(jnp.asarray(off)) if off.ndim == 2 else f(jnp.asarray(off)))


def distance_from_distmod(phi1, coeffs, dm_offset=0.0, dm_knots=None, dm_spline_k=3):
    """Heliocentric distance from a distance-modulus polynomial plus an offset.

    Parameters
    ----------
    phi1 : array_like
        Where to evaluate.
    coeffs : array_like
        Polynomial coefficients in phi1, highest power first (as
        `numpy.polyval`).
    dm_offset, dm_knots, dm_spline_k : optional
        Offset as in `dm_offset_along`.

    Returns
    -------
    numpy.ndarray
        Distance in kpc; ``(n, len(phi1))`` for offset samples.
    """
    dm = np.polyval(np.asarray(coeffs, dtype=float), np.asarray(phi1, dtype=float))
    dm = dm + dm_offset_along(phi1, dm_offset, dm_knots, dm_spline_k)
    return 10 ** ((dm + 5) / 5) / 1e3


def velocity_dispersion(tracks, distance_kpc):
    """Stream dispersions in physical units on the track grid.

    PM widths are converted with ``4.74 sigma_mu d``. ``"tangential"`` is pm1 and
    pm2 in quadrature, ``"3d"`` adds RV (if there is an RV track) and
    ``"phi2_pc"`` is the on-sky width in pc.

    Parameters
    ----------
    tracks : dict
        Output of `kinematic_tracks`.
    distance_kpc : callable or array_like
        A callable of phi1, an array on ``tracks["phi1"]``, or an
        ``(n_samples, n_phi1)`` array (e.g. from ``dm_offset`` samples), which
        propagates the distance uncertainty.

    Returns
    -------
    dict
        ``"phi1"``, ``"distance_kpc"`` and each dispersion as a percentile dict
        ``{"lo", "med", "hi"}`` (km/s; pc for ``"phi2_pc"``).
    """
    x = tracks["phi1"]
    d = np.asarray(distance_kpc(x) if callable(distance_kpc) else distance_kpc, dtype=float)
    d2 = d if d.ndim == 2 else d[None]
    out = {"phi1": x, "distance_kpc": _pct(d2) if len(d2) > 1 else {"lo": d2[0], "med": d2[0], "hi": d2[0]}}

    def _w(c):
        w = tracks[c].get("width_draws")
        return np.asarray(tracks[c]["best"][1])[None] if w is None else w

    def _times_d(w):
        n = min(len(w), len(d2)) if len(w) > 1 and len(d2) > 1 else max(len(w), len(d2))
        return (w[:n] if len(w) > 1 else w) * (d2[:n] if len(d2) > 1 else d2)

    draws = {}
    for c in ("pm1", "pm2"):
        if c in tracks:
            draws[c] = K_MASYR_KPC * _times_d(_w(c))
    if "radial_velocity" in tracks:
        draws["radial_velocity"] = _w("radial_velocity")
    if "phi2" in tracks:
        draws["phi2_pc"] = np.deg2rad(1.0) * 1e3 * _times_d(_w("phi2"))
    if {"pm1", "pm2"} <= set(draws):
        n = min(len(draws["pm1"]), len(draws["pm2"]))
        draws["tangential"] = np.sqrt(draws["pm1"][:n] ** 2 + draws["pm2"][:n] ** 2)
        if "radial_velocity" in draws:
            n = min(n, len(draws["radial_velocity"]))
            draws["3d"] = np.sqrt(draws["tangential"][:n] ** 2 + draws["radial_velocity"][:n] ** 2)
    for c, v in draws.items():
        out[c] = _pct(v) if len(v) > 1 else {"lo": v[0], "med": v[0], "hi": v[0]}
    return out


def data_coverage(phi1_data, phi1_grid, half_width=2.0, min_n=3):
    """Where along phi1 a track is constrained by data.

    Outside the mask the track and width come from the spline prior and the
    neighbouring knots rather than from data.

    Parameters
    ----------
    phi1_data : array_like
        phi1 of the relevant stars (e.g. likely members with an RV).
    phi1_grid : array_like
        Grid of the mask.
    half_width : float, optional
        Window half width, deg. Default 2.
    min_n : int, optional
        Minimum number of stars in the window. Default 3.

    Returns
    -------
    numpy.ndarray of bool
    """
    p = np.sort(np.asarray(phi1_data, dtype=float))
    g = np.asarray(phi1_grid, dtype=float)
    n = np.searchsorted(p, g + half_width) - np.searchsorted(p, g - half_width)
    return n >= min_n


def members_dict(data, p, threshold=0.5, coords=TRACK_COORDS):
    """Likely members from a ragged data dict, as `plot_summary` expects.

    Parameters
    ----------
    data : dict
        Ragged data (``stream_models.table_to_arrays`` format).
    p : array_like
        Membership probability of each star.
    threshold : float, optional
        Default 0.5.
    coords : sequence of str, optional
        Track coordinates.

    Returns
    -------
    dict
        ``"phi1"``, ``"phi2"``, ``"n"`` and, for each kinematic coordinate, the
        members that have it with ``f"{coord}_phi1"``.
    """
    m = np.asarray(p) > threshold
    out = {"phi1": np.asarray(data["phi1"])[m], "phi2": np.asarray(data["phi2"])[m], "n": int(m.sum())}
    for c in coords:
        if c == "phi2" or c not in data:
            continue
        valid = np.asarray(data[init_stream._valid_mask_key(c)])
        mv = m[valid]
        out[c] = np.asarray(data[c])[mv]
        out[f"{c}_phi1"] = np.asarray(data[init_stream._phi1_key(c)])[mv]
    return out


def summarize_dispersions(disp, mask=None, coords=("pm1", "pm2", "tangential", "radial_velocity", "3d", "phi2_pc")):
    """Print the median of each dispersion over phi1 and its typical 16-84% range.

    Parameters
    ----------
    disp : dict
        Output of `velocity_dispersion`.
    mask : array_like of bool, optional
        Restrict to these grid points.
    coords : sequence of str, optional
        Dispersions to print.
    """
    m = slice(None) if mask is None else np.asarray(mask)
    for c in coords:
        if c not in disp:
            continue
        unit = "pc" if c == "phi2_pc" else "km/s"
        p = disp[c]
        print(f"{c:>16}: median {np.median(p['med'][m]):7.2f} {unit}  "
              f"(range {np.min(p['med'][m]):.2f}-{np.max(p['med'][m]):.2f}; "
              f"typical 16-84%: {np.median(p['lo'][m]):.2f}-{np.median(p['hi'][m]):.2f})")


# -----------------------------------------------------------------------------
# Arc length and density power spectrum
# -----------------------------------------------------------------------------
def arc_length_kpc(phi1, distance_kpc):
    """Cumulative path length along the track (ignores the phi2 curvature).

    Parameters
    ----------
    phi1 : array_like
        phi1 grid, deg.
    distance_kpc : array_like
        Distance on the same grid.

    Returns
    -------
    numpy.ndarray
        Arc length in kpc, starting at 0.
    """
    phi1 = np.asarray(phi1, dtype=float)
    d = np.asarray(distance_kpc, dtype=float)
    th = np.deg2rad(phi1)
    ds = np.sqrt(np.gradient(d) ** 2 + (d * np.gradient(th)) ** 2)
    return np.cumsum(ds) - ds[0]


def density_power_spectrum(s, density, n_uniform=4096):
    """Power spectrum of the linear density as a function of arc length.

    The density is resampled on a uniform grid, mean subtracted and Hann
    windowed.

    Parameters
    ----------
    s : array_like
        Arc length, kpc.
    density : array_like
        Linear density on ``s``.
    n_uniform : int, optional
        Points of the uniform grid. Default 4096.

    Returns
    -------
    wavelength : numpy.ndarray
        kpc, largest first.
    power : numpy.ndarray
    """
    s = np.asarray(s, dtype=float)
    su = np.linspace(s.min(), s.max(), n_uniform)
    y = np.interp(su, s, np.asarray(density, dtype=float))
    y = (y - y.mean()) * np.hanning(len(y))
    f = np.fft.rfftfreq(len(su), d=su[1] - su[0])[1:]
    P = np.abs(np.fft.rfft(y))[1:] ** 2
    return 1 / f, P


# -----------------------------------------------------------------------------
# Export
# -----------------------------------------------------------------------------
def tracks_table(tracks, disp=None, density=None):
    """Tracks as an astropy Table, one row per phi1 grid point.

    Median track and width of each coordinate with 16/84 percentiles and, if
    given, the dispersions, the distance and the linear density.

    Parameters
    ----------
    tracks : dict
        Output of `kinematic_tracks`.
    disp : dict, optional
        Output of `velocity_dispersion`.
    density : dict, optional
        Output of `linear_density`.

    Returns
    -------
    astropy.table.Table
    """
    import astropy.table as at

    t = at.Table()
    t["phi1"] = tracks["phi1"]
    for c in TRACK_COORDS:
        if c not in tracks:
            continue
        tr = tracks[c]
        for kind, idx in (("loc", 0), ("width", 1)):
            name = c if kind == "loc" else f"{c}_width"
            if kind in tr:
                t[name] = tr[kind]["med"]
                t[f"{name}_lo"] = tr[kind]["lo"]
                t[f"{name}_hi"] = tr[kind]["hi"]
            else:
                t[name] = tr["best"][idx]
    if disp is not None:
        t["distance_kpc"] = disp["distance_kpc"]["med"]
        for c in ("pm1", "pm2", "tangential", "radial_velocity", "3d", "phi2_pc"):
            if c in disp:
                name = c if c == "phi2_pc" else f"sigma_v_{c}"
                name = "phi2_width_pc" if c == "phi2_pc" else name
                for s in ("med", "lo", "hi"):
                    t[name + ("" if s == "med" else f"_{s}")] = disp[c][s]
    if density is not None:
        for c in density["best"]:
            src = density["pct"][c]["med"] if "pct" in density else density["best"][c]
            t[f"lin_dens_{c}"] = np.interp(t["phi1"], density["phi1"], src)
    return t


def track_splines(tracks, k=3):
    """Splines of the median track and width of each coordinate.

    Parameters
    ----------
    tracks : dict
        Output of `kinematic_tracks`.
    k : int, optional
        Spline order. Default 3.

    Returns
    -------
    dict
        ``{coord: spline, f"{coord}_width": spline}`` (scipy
        ``InterpolatedUnivariateSpline`` on the track grid). ``"rv"`` aliases
        ``"radial_velocity"`` (the keys of the old ``splines_dict.pkl``).
    """
    from scipy.interpolate import InterpolatedUnivariateSpline as IUS

    x = tracks["phi1"]
    out = {}
    for c in TRACK_COORDS:
        if c not in tracks:
            continue
        tr = tracks[c]
        loc = tr["loc"]["med"] if "loc" in tr else tr["best"][0]
        w = tr["width"]["med"] if "width" in tr else tr["best"][1]
        out[c] = IUS(x, loc, k=k)
        out[f"{c}_width"] = IUS(x, w, k=k)
    if "radial_velocity" in out:
        out["rv"], out["rv_width"] = out["radial_velocity"], out["radial_velocity_width"]
    return out


def save_tracks(prefix, tracks, disp=None, density=None, extra_meta=None):
    """Write the tracks table and splines.

    Parameters
    ----------
    prefix : str or path-like
        Writes ``<prefix>.fits`` (`tracks_table`) and ``<prefix>_splines.pkl``
        (`track_splines` plus the percentile arrays, without the draws).
    tracks, disp, density : dict
        As for `tracks_table`.
    extra_meta : dict, optional
        Added to the table metadata.

    Returns
    -------
    fits_path, pkl_path : pathlib.Path
    """
    prefix = Path(prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    t = tracks_table(tracks, disp, density)
    if extra_meta:
        t.meta.update(extra_meta)
    fits_path = prefix.with_suffix(".fits")
    t.write(fits_path, overwrite=True)
    pkl_path = prefix.parent / f"{prefix.name}_splines.pkl"
    strip = lambda tr: {k: v for k, v in tr.items() if not k.endswith("_draws")} if isinstance(tr, dict) else tr
    with open(pkl_path, "wb") as f:
        pickle.dump({"splines": track_splines(tracks), "tracks": {k: strip(v) for k, v in tracks.items()},
                     "dispersions": disp, "density": None if density is None
                     else {k: v for k, v in density.items() if k != "draws"}}, f)
    print(f"wrote {fits_path} and {pkl_path}")
    return fits_path, pkl_path


# -----------------------------------------------------------------------------
# Plots
# -----------------------------------------------------------------------------
def _band(ax, x, pct, color, label=None, alpha=0.3, lw=1.5):
    ax.fill_between(x, pct["lo"], pct["hi"], color=color, alpha=alpha, lw=0)
    ax.plot(x, pct["med"], color=color, lw=lw, label=label)


def _shade_uncovered(ax, x, mask, label=None):
    """Grey out the phi1 ranges where ``mask`` is False."""
    if mask is None:
        return
    m = ~np.asarray(mask)
    if not m.any():
        return
    edges = np.flatnonzero(np.diff(np.r_[0, m.astype(int), 0]))
    for i, (a, b) in enumerate(zip(edges[::2], edges[1::2])):
        ax.axvspan(x[a], x[b - 1], color="0.85", zorder=0, lw=0, label=label if i == 0 else None)


def plot_linear_density(density, ax=None, knot_spacing=None, title="", peaks=None):
    """Plot the stream and off-track linear density, stacked, with 16-84% bands.

    Parameters
    ----------
    density : dict
        Output of `linear_density`.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on.
    knot_spacing : float, optional
        Draw an arrow of this length for scale.
    title : str, optional
        Axes title.
    peaks : sequence of float, optional
        phi1 positions to mark.

    Returns
    -------
    matplotlib.axes.Axes
    """
    colors = {"stream": "C0", "offtrack": "C3", "total": "k"}
    if ax is None:
        _, ax = plt.subplots(figsize=(12, 3.5), constrained_layout=True)
    x = density["phi1"]
    best = density["best"]
    pct = density.get("pct", {})
    base = np.zeros_like(x)
    for c in [c for c in ("stream", "offtrack") if c in best]:
        med = pct[c]["med"] if c in pct else best[c]
        ax.fill_between(x, base, base + med, color=colors[c], alpha=0.45, lw=0,
                        label=c.replace("offtrack", "off-track"))
        base = base + med
    if "total" in pct:
        _band(ax, x, pct["total"], "k", label="total (16-84%)", alpha=0.2, lw=1)
    else:
        ax.plot(x, best["total"], color="k", lw=1, label="total")
    if "stream" in pct:
        ax.fill_between(x, pct["stream"]["lo"], pct["stream"]["hi"], color="C0", alpha=0.5, lw=0)
    for p in peaks if peaks is not None else []:
        ax.axvline(p, color="C2", ls="--", lw=0.8)
    ax.set_ylim(0, None)
    ax.set_xlim(x.min(), x.max())
    if knot_spacing is not None:
        y = 0.9 * ax.get_ylim()[1]
        x0 = x.min() + 0.03 * (x.max() - x.min())
        ax.annotate("", xy=(x0, y), xytext=(x0 + knot_spacing, y), arrowprops=dict(arrowstyle="<->", color="k"))
        ax.text(x0 + knot_spacing / 2, 0.93 * ax.get_ylim()[1], "knot spacing", ha="center", va="bottom", fontsize=8)
    ax.set_ylabel(r"stars deg$^{-1}$")
    ax.set_xlabel(LABELS["phi1"])
    ax.legend(loc="upper right", fontsize=8)
    if title:
        ax.set_title(title)
    return ax


def plot_summary(tracks, density=None, members=None, offtrack_members=None, reference=None, coverage=None,
                 knot_spacings=None, title="", savepath=None):
    """Stacked summary panels: linear density, then each coordinate's track.

    Each track panel shows the track (line), its 16-84% range (dark band) and
    +/- the intrinsic width (light band).

    Parameters
    ----------
    tracks : dict
        Output of `kinematic_tracks`.
    density : dict, optional
        Output of `linear_density` (adds the top panel).
    members, offtrack_members : dict, optional
        ``{"phi1": ..., coord: values, f"{coord}_phi1": ...}``, e.g. from
        `members_dict`.
    reference : callable, optional
        ``reference(phi1, coord)``, e.g. the input track.
    coverage : dict, optional
        ``{coord: bool mask on tracks["phi1"]}``; uncovered ranges are greyed
        out.
    knot_spacings : dict, optional
        ``{coord: spacing}`` for the scale arrows.
    title : str, optional
        Figure title.
    savepath : str or path-like, optional
        Save the figure here.

    Returns
    -------
    matplotlib.figure.Figure
    """
    coords = [c for c in TRACK_COORDS if c in tracks]
    n = len(coords) + (density is not None)
    fig, axes = plt.subplots(n, 1, figsize=(11, 1.9 * n + 0.6), sharex=True, constrained_layout=True)
    axes = np.atleast_1d(axes)
    knot_spacings = knot_spacings or {}
    i = 0
    if density is not None:
        plot_linear_density(density, ax=axes[0], knot_spacing=knot_spacings.get("phi1"))
        axes[0].set_xlabel("")
        i = 1
    x = tracks["phi1"]
    for ax, c in zip(axes[i:], coords):
        tr = tracks[c]
        loc = tr["loc"]["med"] if "loc" in tr else tr["best"][0]
        w = tr["width"]["med"] if "width" in tr else tr["best"][1]
        _shade_uncovered(ax, x, (coverage or {}).get(c), label="no data")
        for mem, col, lab in ((offtrack_members, "C3", "off-track"), (members, "k", "stream")):
            if mem is None or c not in mem:
                continue
            mx = np.asarray(mem.get(f"{c}_phi1", mem["phi1"]))
            ax.scatter(mx, mem[c], s=1.5, color=col, alpha=0.5, lw=0, label=f"{lab} members", rasterized=True)
        ax.fill_between(x, loc - w, loc + w, color="C0", alpha=0.25, lw=0, label=r"track $\pm$ width")
        if "loc" in tr:
            ax.fill_between(x, tr["loc"]["lo"], tr["loc"]["hi"], color="C0", alpha=0.6, lw=0)
        ax.plot(x, loc, color="C0", lw=1)
        if reference is not None:
            try:
                ax.plot(x, reference(x, c), "--", color="C1", lw=1, label="input track")
            except (KeyError, ValueError, TypeError):
                pass
        lo, hi = np.nanpercentile(np.r_[loc - 3 * w, loc + 3 * w], [1, 99])
        pad = 0.15 * (hi - lo)
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_ylabel(LABELS[c])
    axes[i].legend(loc="upper right", fontsize=7, markerscale=4, ncol=2)
    axes[-1].set_xlabel(LABELS["phi1"])
    axes[-1].set_xlim(x.min(), x.max())
    if title:
        axes[0].set_title(title)
    if savepath is not None:
        fig.savefig(savepath, dpi=150)
    plt.show()
    return fig


def plot_widths(tracks, coverage=None, title="", savepath=None):
    """Plot the intrinsic widths in observed units with 16-84% bands.

    Parameters
    ----------
    tracks : dict
        Output of `kinematic_tracks`.
    coverage : dict, optional
        ``{coord: bool mask}``; uncovered ranges are greyed out.
    title : str, optional
        Figure title.
    savepath : str or path-like, optional
        Save the figure here.

    Returns
    -------
    matplotlib.figure.Figure
    """
    coords = [c for c in TRACK_COORDS if c in tracks]
    fig, axes = plt.subplots(len(coords), 1, figsize=(10, 1.8 * len(coords) + 0.6), sharex=True,
                             constrained_layout=True)
    axes = np.atleast_1d(axes)
    x = tracks["phi1"]
    for ax, c in zip(axes, coords):
        tr = tracks[c]
        _shade_uncovered(ax, x, (coverage or {}).get(c))
        if "width" in tr:
            _band(ax, x, tr["width"], "C0")
        else:
            ax.plot(x, tr["best"][1], color="C0")
        ax.set_ylabel(WIDTH_LABELS[c])
        ax.set_ylim(0, None)
    axes[-1].set_xlabel(LABELS["phi1"])
    axes[-1].set_xlim(x.min(), x.max())
    if title:
        axes[0].set_title(title)
    if savepath is not None:
        fig.savefig(savepath, dpi=150)
    plt.show()
    return fig


def plot_velocity_dispersion(disp, coverage=None, title="", savepath=None, ylim=None):
    """Plot the velocity dispersions along the stream and the distance used.

    Parameters
    ----------
    disp : dict
        Output of `velocity_dispersion`.
    coverage : array_like of bool, optional
        Mask on ``disp["phi1"]`` where the RV dispersion is constrained by
        data; the 3D and RV panels are greyed out elsewhere.
    title : str, optional
        Figure title.
    savepath : str or path-like, optional
        Save the figure here.
    ylim : tuple of float, optional
        y range of the dispersion panels.

    Returns
    -------
    matplotlib.figure.Figure
    """
    x = disp["phi1"]
    rows = [c for c in ("3d", "pm1", "pm2", "radial_velocity") if c in disp]
    if "3d" not in disp and "tangential" in disp:
        rows = ["tangential", *rows]
    fig, axes = plt.subplots(len(rows) + 1, 1, figsize=(10, 1.9 * (len(rows) + 1) + 0.4), sharex=True,
                             constrained_layout=True)
    for ax, c in zip(axes, rows):
        if c in ("3d", "radial_velocity"):
            _shade_uncovered(ax, x, coverage, label="few RVs")
        _band(ax, x, disp[c], "C0")
        if c == "3d" and "tangential" in disp:
            _band(ax, x, disp["tangential"], "C1", label="tangential only", alpha=0.2, lw=1)
        ax.set_ylabel(DISP_LABELS[c] + " [km/s]")
        ax.set_ylim(0, None if ylim is None else ylim)
        ax.grid(alpha=0.3)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=8, loc="upper right")
    _band(axes[-1], x, disp["distance_kpc"], "k", alpha=0.2, lw=1)
    axes[-1].set_ylabel("distance [kpc]")
    axes[-1].set_xlabel(LABELS["phi1"])
    axes[-1].set_xlim(x.min(), x.max())
    if title:
        axes[0].set_title(title)
    if savepath is not None:
        fig.savefig(savepath, dpi=150)
    plt.show()
    return fig


def membership_summary(p_member, thresholds=(0.5, 0.75, 0.9), label="stream"):
    """Print the summed membership probability and the counts above thresholds.

    Parameters
    ----------
    p_member : array_like
        Membership probabilities.
    thresholds : sequence of float, optional
        Default (0.5, 0.75, 0.9).
    label : str, optional
        Printed label. Default ``"stream"``.
    """
    p = np.asarray(p_member)
    print(f"{label}: sum p = {p.sum():.1f}; " + ", ".join(f"p > {t:g}: {int((p > t).sum())}" for t in thresholds))
