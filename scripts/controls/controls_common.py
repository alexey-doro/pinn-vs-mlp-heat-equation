"""Shared helpers of the control analyses: saved runs, point sets, output folders. No training."""
import json
import tomllib

import numpy as np
import pandas as pd
import torch

from heatpinn import experiments
from heatpinn import paths
from heatpinn import pointstore

torch.set_num_threads(1)
pointstore.restore()                      # rebuild missing points.npz files from the shared store

OPT = tomllib.loads((paths.CONFIGS / "analysis" / "controls.toml").read_text())
TABLES = paths.CONTROLS / "tables"
FIGURES = paths.FIGURES / "controls"


def run_dir(name):
    """Folder of a control run or of a baseline run, by its name in configs/analysis/controls.toml."""
    if name in OPT["control_runs"]:
        return paths.run_dir(paths.CONTROLS, OPT["control_runs"][name])
    return paths.run_dir(paths.BASELINE, OPT["runs"][name])


def metrics_table(folder):
    return pd.read_csv(folder / "metrics.csv").assign(run=folder.name)


def case_folder(row):
    """Case folder of a row with the columns `run` and `id`."""
    base = paths.CONTROLS if int(row["run"][4:]) in OPT["control_runs"].values() else paths.BASELINE
    return paths.run_dir(base, row["run"]) / "cases" / row["id"]


def load(cdir):
    """(model in float32 as trained, case dict)."""
    return experiments.load_case_model(cdir)


def config(cdir):
    return json.loads((cdir / "config.json").read_text())["cfg"]


def points(cdir):
    with np.load(cdir / "points.npz") as z:
        return {k: z[k] for k in z.files}


def regime(n_obs, sigma):
    for name, r in OPT["regimes"].items():
        if (n_obs, sigma) == (r["n_obs"], r["sigma"]):
            return name
    return ""


def save_table(df, name):
    TABLES.mkdir(parents=True, exist_ok=True)
    df.to_csv(TABLES / name, index=False)


def save_fig(fig, name):
    import matplotlib.pyplot as plt
    FIGURES.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIGURES / f"{name}.{ext}", dpi=170)
    plt.close(fig)


def pyplot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt
