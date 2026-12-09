"""Make all AAU spur paper figures (PDF + 200 dpi PNG in paper_style.OUT, default aau/dr4_run_fiducial/figures/paper;
see paper_style.py for the AAU_PAPER_* environment variables). Notebook 7 in aau/dr4_run_fiducial does the same, cell by cell.

    ~/Work/virtual_envs/.stream-env/bin/python make_all.py [--recache]

The model products (sky densities, posterior kinematics draws) are cached in
cache/model_{base,dense}.npz by cache_model_products.py (~2 min each, no fitting);
they are made on first use, or remade with --recache.
"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paper_style as ps  # noqa: E402  (inputs/outputs from the AAU_PAPER_* environment variables)
FIGS = ["fig1_overview", "fig2_spur_zoom", "fig3_kinematics", "fig4_cmd", "fig5_dr3_vs_dr4", "fig6_robustness",
        "fig7_aau_on_sky", "fig8_phi2_density", "fig9_vel_dist", "fig10_cmd_absmag", "fig11_aau_on_sky_sump",
        "fig12_phi2_density_sump", "fig13_simple_cut_full", "gd1_aau", "fig14_dr3_density_pms"]

if __name__ == "__main__":
    if "--recache" in sys.argv:
        for run in ["base"] + (["dense"] if ps.WORK_DENSE.exists() else []) + (["dr3"] if ps.WORK_DR3.exists() else []):
            subprocess.run([sys.executable, str(HERE / "cache_model_products.py"), run], check=True, cwd=HERE)
    for f in FIGS:
        if f == "fig6_robustness" and not ps.WORK_DENSE.exists():
            print(f"--- {f}: skipped, no dense off-track run at {ps.WORK_DENSE}")
            continue
        if f == "fig14_dr3_density_pms" and not (ps.WORK_DR3 / "svi_results" / "full" / "summary_full.pkl").exists():
            print(f"--- {f}: skipped, no finished DR3 run at {ps.WORK_DR3}")
            continue
        print(f"--- {f}")
        subprocess.run([sys.executable, str(HERE / f"{f}.py")], check=True, cwd=HERE)
