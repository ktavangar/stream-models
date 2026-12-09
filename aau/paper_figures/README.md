# AAU spur discovery paper: figures

Run with the pipeline environment:
`~/Work/virtual_envs/.stream-env/bin/python make_all.py` (add `--recache` to rebuild `cache/`).
No fit is rerun. Since 2026-12-06 the inputs and the output folder are set by the AAU_PAPER_* environment
variables (see `paper_style.py`; defaults: the run in `aau/dr4_run_fiducial`, the dense-lattice run in
`aau/dr4_run_dense_offtrack`, DR3 data in `aau/dr3_run_fiducial/data`, output to `aau/dr4_run_fiducial/figures/paper/`).
Notebook `aau/dr4_run_fiducial/notebooks/7-spur_analysis_and_paper_figures.ipynb` sets them, writes the spur
member lists and runs every figure into `aau/dr4_run_fiducial/figures/paper/`. The numbers in the table below are
from the December 3 spur run; the current values are printed by each script (and are in `captions.md`).
`cache_model_products.py` rebuilds each run with `aau_results.load_run` and samples its
saved Stage 4 guide (1000 draws) to get the sky densities and the posterior kinematics.

Style (`paper_style.py`): AAS widths 3.5 / 7.1 in; LaTeX with newtx Times (falls back to
STIX mathtext); inward ticks on all four sides with minor ticks. Colours (Okabe–Ito): stream
#0072B2, spur/off-track #D55E00, field grey, DR3 #CC79A7. Each figure is saved as a PDF with
its dense layers rasterized at 300 dpi, plus a 200 dpi PNG preview.

| file | content | numbers printed by the script |
|---|---|---|
| fig1_overview (2-col) | (a) members over the PM-selected field; (b) model density, stream + off-track, with off-track contours; spur and kink marked | 1,276 stream / 65 off-track members (p>0.5) |
| fig2_spur_zoom (2-col) | (a) phi1 1.5–9.5 zoom, spur box; (b) data-only phi2 profile of the PM-selected stars at phi1 4.8–6.8 vs the control band | 27 vs 14.9 expected (3.1σ) |
| fig3_kinematics (2-col) | (a,b) per-star PM residuals: stream vs spur members; (d,e) model posterior, stream track vs off-track mean at the spur; (c) stream v_r only (spur members have no RVs) | data Δμ1 −0.087±0.038, Δμ2 +0.027±0.049; model Δμ1 −0.028 [−0.067,+0.018], Δμ2 +0.010 [−0.030,+0.051] mas/yr |
| fig4_cmd (1-col) | stream (305) and spur (31) members over the field, with the shifted isochrone | shift (0.05, 0.15), DM 16.68 at phi1 5.5 |
| fig5_dr3_vs_dr4 (2-col) | (a) σ(μφ1) vs G; (b,c) spur PMs relative to the track in DR3 and DR4, over the field | DR3 17/31 with PMs, median σ 0.71; DR4 21/31, 0.18 |
| fig6_robustness (2-col, appendix) | (a,b) off-track density, nodes and members in the base and dense grids; (c,d) simple PM + CMD cut in DR4 and DR3 | Σp_off 67/28 vs 61/23; DR4 18 vs 8.6 (3.2σ), DR3 7 vs 6.1 (0.4σ) |
