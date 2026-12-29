"""Run the step-1 post-processing in one command.

  .venv/bin/python scripts/analysis/run_all.py                 # everything
  .venv/bin/python scripts/analysis/run_all.py --only I11,I14
"""
import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPTS = {"bounds.py": "I11 I12 I13 I24", "energy.py": "I9 I10", "wrong_physics.py": "I14 I15",
           "amplitude.py": "I17 I18", "gradients.py": "I19", "paired_stats.py": "I20",
           "sensors.py": "I22", "spectral.py": "I23",
           "new_models.py": "new", "table_optimizer.py": "tables", "table_checkpoints_regularized.py": "tables", "table_checkpoints_budget.py": "tables",
           "comparison_tables.py": "tables", "comparison_figures.py": "figures", "seed_extension.py": "I7",
           "final_tables.py": "final", "make_data_dictionary.py": "final"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", help="comma-separated task ids")
    a = ap.parse_args()
    wanted = set(a.only.split(",")) if a.only else None
    known = {t for tasks in SCRIPTS.values() for t in tasks.split()}
    if wanted and wanted - known:
        sys.exit(f"unknown task ids: {sorted(wanted - known)}")
    for script, tasks in SCRIPTS.items():
        if wanted is None or wanted & set(tasks.split()):
            print(f"== {script} ({tasks})", flush=True)
            subprocess.run([sys.executable, "-B", str(HERE / script)], check=True)


if __name__ == "__main__":
    main()
