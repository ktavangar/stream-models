# Overview

stream-models holds the analysis code that fits stellar streams with
[thalweg](https://github.com/ktavangar/thalweg) (formerly `stream-membership`),
and the paper code built on those fits. thalweg is the modeling framework: it
provides model components, distributions, the mixture likelihood and the SVI
plumbing. This repository decides what goes into the model for a given stream,
and runs it on real data:

- the survey queries and the cross-match,
- the sample selection,
- the isochrone and the background color–magnitude (CMD) flow,
- knot spacings, priors and the staged fitting sequence,
- post-fit analysis and the paper figures.

> **Note.** These guides are plain Markdown. stream-models is not an installable
> package and has no API reference of its own. For the classes and distributions
> it builds on, see the thalweg documentation (`docs/` in the thalweg repository,
> built with Sphinx: `pip install ".[docs]"`, then
> `sphinx-build docs docs/_build/html`).

## Repository layout

```
stream-models/
  README.md            short entry point; links to these guides
  requirements.txt     the environment of the AAU paper runs (Python 3.12, thalweg pinned by commit)
  docs/                these guides
  scripts/             stream-agnostic modeling helpers, imported by every stream pipeline
  aau/                 the ATLAS–Aliqa Uma pipeline and the AAU spur paper
    aau_config.py      every AAU-specific choice (paths, frame, region, cuts, knots, priors, steps)
    aau_data.py        Gaia + DES queries, cleaning, cross-match, parallax and quasar cuts
    aau_isochrone.py   stream isochrone in DECam g, r and the distance-modulus polynomial
    aau_select.py      the two data sets (run/bkg/stream samples), CMD shift, sideband estimate
    aau_models.py      model components and starting values, on top of scripts/initialize_stream.py
    aau_plots.py       AAU defaults for scripts/svi_plots.py
    aau_results.py     rebuild a finished run without refitting
    static/            Li+21 track and frame (from galstreams); GD-1 reference track
    dr4_run_fiducial/  one pipeline run (Gaia DR4): notebooks/ 0–7 and run_settings.json
    dr3_run_fiducial/  the same pipeline on Gaia DR3: notebooks/ 0–6
    shared_raw/        DES DR2 and S5 downloads shared by the runs (not in git)
    paper_figures/     one script per paper figure, shared style, captions
    tests/             mock data for a run without network access
  data/                external catalogs, e.g. GD-1 members for one comparison figure (not in git)
```

Data, fits and figures are not in git (see `.gitignore`). The notebooks
regenerate them, and only the notebooks and `run_settings.json` of the two
fiducial runs are versioned.

Other streams (GD-1, Pal 5, Vaigai, ...) follow the same layout in their own
folders, next to `aau/`; those folders are not in git yet. They are described generically in
[stream-module-pattern.md](stream-module-pattern.md).

## How the pieces fit together

```
           thalweg (pip-installed, pinned in requirements.txt)
             ModelComponent, ComponentMixtureModel, distributions, SVI helpers
                    ▲
                    │  import thalweg as tw / from thalweg.distributions import ...
 scripts/ ──────────┘  generic: component builders (initialize_stream, stream_models),
    ▲                  fitting (svi_helpers), CMD flow, contamination, selection
    │                  functions, analysis and plots
    │  sys.path.insert(0, cfg.SCRIPTS_DIR)
 aau/aau_*.py          binds the AAU configuration to the generic builders
    ▲
    │  import aau_config as cfg, aau_select as sel, aau_models as am, ...
 aau/<run>/notebooks/  0 download → 1 isochrone → 2 select → 3 flow → 4 SVI → 5–7 analysis
```

- The **notebooks** do the run. Each one sets `AAU_WORK_DIR` to its run folder,
  then imports `aau_config`, so every output goes to that run folder.
- The **stream modules** (`aau_*.py`) know about AAU but contain no
  fitting logic of their own. They pass AAU's frame, track, region, knots
  and priors to the generic builders.
- **`scripts/`** knows nothing about any one stream. It wraps thalweg into the
  three-component model used by every pipeline:
  - a background,
  - a stream following a spline track,
  - an off-track component on a lattice of nodes.

  It also contains the code to fit the model in stages and analyse the result.
- **thalweg** provides the model components, distributions and likelihood
  (per-star mixture, analytic error convolution, ragged coordinates for stars
  without proper motions or radial velocities).

### Main thalweg objects used here

| thalweg object | used for |
|---|---|
| `ModelComponent`, `ComponentMixtureModel` | every component and the staged mixtures (`initialize_stream`, `stream_models`) |
| `TruncatedNormalSpline`, `NormalSpline` | stream track and width in φ₂, μ₁, μ₂, v_r |
| `IndependentGMM`, `Normal1DSplineMixture`, `TruncatedNormal1DSplineMixture` | background φ₁ density and kinematics |
| `LinearGradientSplineWithGap` | background φ₂ with the stream corridor cut out |
| `TruncatedNormalGMMConditional`, `PrecomputedAnchors` | off-track lattice of nodes |
| `IsochroneCMD`, `MagLimSelectionFunction` | stream CMD term and the survey magnitude limit |
| `FlowDensity` | the pretrained background CMD flow (wrapped in `scripts/cmd_flow_density.py`) |

The thalweg user guide explains these objects, the parameter naming
(`component:coord:param`), packing and the SVI conventions this code relies on.

## Where to go next

- [pipeline.md](pipeline.md): what each notebook does, its inputs and its outputs.
- [stream-module-pattern.md](stream-module-pattern.md): the per-stream module
  contract, and how to start a pipeline for a new stream.
- [scripts-reference.md](scripts-reference.md): every module in `scripts/` and its
  public functions.
- [../aau/README.md](../aau/README.md): the AAU pipeline in detail:
  - the two data sets,
  - the fitting stages,
  - the choices to check in `aau_config.py`,
  - the fixes relative to the GD-1 helpers,
  - the mock-data test.
- [../aau/paper_figures/README.md](../aau/paper_figures/README.md): the AAU spur paper figures.

## Environment

Use one environment for every pipeline (`requirements.txt`, Python 3.12). The
key packages are thalweg, jax, numpyro, flowjax, equinox, optax, astropy, gala
and galstreams. Steps 0 and 1 also need astroquery, astro-datalab and ugali (or
isochrones/MIST). Logins for the archives are read from your own configuration,
never from the notebooks (see `aau/README.md`, *Setup*).
