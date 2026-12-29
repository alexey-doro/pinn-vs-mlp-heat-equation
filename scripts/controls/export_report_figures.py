"""Copy the report figures of the control experiments into docs/paper/fig/ under the names used by the LaTeX source.

Sources and generation commands: docs/figure_sources.md. F21 and F22 are written by paired_controls.py, the other
three by the baseline visualisation.
"""
import shutil

from heatpinn import paths

SOURCES = {
    "F2_exact_solution.png": "figures/baseline/summary/F2_exact_solution.png",
    "F13_E2_rmse_vs_N.png": "figures/baseline/summary/F13_error_vs_N_rmse.png",
    "F14_E3_rmse_vs_lambda.png": "figures/baseline/summary/F14_error_vs_lambda_rmse.png",
    "additional_controls.png": "figures/controls/F21_controls.png",
    "E7_budget_comparison.png": "figures/controls/F22_E7_budget.png",
}


def main():
    for name, source in SOURCES.items():
        shutil.copyfile(paths.ROOT / source, paths.DOCS / "paper" / "fig" / name)
        print(f"docs/paper/fig/{name} <- {source}")


if __name__ == "__main__":
    main()
