# stream-models

Code for modeling the density and kinematics of stellar streams with the
[thalweg](https://github.com/ktavangar/thalweg) framework (formerly stream-membership),
and for the paper on the spur of the ATLAS–Aliqa Uma (AAU) stream found in Gaia DR4 + DES.

## Layout

```
stream-models/
  scripts/            shared modeling helpers: model construction (initialize_stream), SVI fitting
                      (svi_helpers), background CMD flow (pretrain_bkg_cmd_flow, cmd_flow_density),
                      contamination, Gaia completeness, membership and plotting utilities
  aau/                the AAU pipeline and paper
    aau_*.py          AAU configuration, data download/assembly, selection, isochrone, models, results
    static/           Li+21 AAU track (galstreams) and the GD-1 reference track used in one figure
    dr4_run_fiducial/          Gaia DR4 run: notebooks/ 0-7 (data/, svi_results/, figures/ are written here)
    dr3_run_fiducial/          Gaia DR3 run: notebooks/ 0-6, same code, only the Gaia release differs
    shared_raw/       DES DR2 and S5 downloads shared by both runs (written by notebook 0)
    paper_figures/    one script per paper figure, captions, shared style (paper_style.py)
    tests/            mock data for a run without network access
  data/               external catalogs (the GD-1 members of Tavangar & Price-Whelan 2025, for Fig. gd1_aau)
```

Data and run outputs are not in git (see `.gitignore`). They are rebuilt by the notebooks.

## Documentation

The guides are in [`docs/`](docs/):

- [overview.md](docs/overview.md): layout, and how the code relates to thalweg.
- [pipeline.md](docs/pipeline.md): notebooks 0–7 step by step, with their inputs and outputs.
- [stream-module-pattern.md](docs/stream-module-pattern.md): the per-stream modules
  (`<stream>_config/_data/_select/_isochrone/_models/_results/_plots`), and how to add a new stream.
- [scripts-reference.md](docs/scripts-reference.md): every module in `scripts/` and its public functions.
  The functions have numpy-style docstrings.

For the model classes and distributions, see the
[thalweg documentation](https://github.com/ktavangar/thalweg/tree/main/docs).

## Running

1. Install the environment in `requirements.txt` (Python 3.12).
2. For each run folder (`aau/dr4_run_fiducial`, `aau/dr3_run_fiducial`), run the notebooks in `<run>/notebooks/` in order:
   - `0`: download (Gaia archive and Astro Data Lab; see `aau/README.md` for logins)
   - `1`: isochrone
   - `2`: combine and select
   - `3`: background CMD flow
   - `4a` / `4b`: SVI fits (Gaia G < 20.5 and the full DES sample)
   - `5`, `6`: comparisons and post-fit analysis

   The notebooks find their run folder from their own location, and the Gaia release from the folder name.
3. Run `aau/dr4_run_fiducial/notebooks/7-spur_analysis_and_paper_figures.ipynb` to make the paper figures from the
   DR4 run and the DR3 run. It needs `data/gd1_tbl_with_memb_prob.fits` for the GD-1 comparison figure.

`aau/README.md` describes the AAU pipeline and its choices in detail, and `aau/paper_figures/README.md` the figures.
