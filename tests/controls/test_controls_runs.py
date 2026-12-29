"""The imported control series and their configurations."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from heatpinn import config
from heatpinn import experiments
from heatpinn import metrics
from heatpinn import paths

SERIES = [("E7_short", 14, 135), ("regularized", 15, 6), ("harmonic", 16, 6), ("short_controls", 17, 30),
          ("equal_time", 18, 6)]


@pytest.mark.parametrize("name,run,count", SERIES)
def test_saved_series_is_complete(name, run, count):
    folder = paths.run_dir(paths.CONTROLS, run)
    assert len(pd.read_csv(folder / "metrics.csv")) == count
    assert len(list((folder / "cases").glob("*/weights.npz"))) == count


@pytest.mark.parametrize("name,run,count", SERIES)
def test_config_reproduces_the_saved_cases(name, run, count):
    cfg = config.load_config(paths.CONFIGS / "controls" / f"{name}.toml")
    cases = {c["id"]: c for c in experiments.expand(cfg)}
    saved = {p.parent.name: json.loads(p.read_text()) for p in
             (paths.run_dir(paths.CONTROLS, run) / "cases").glob("*/config.json")}
    assert len(cases) == count and set(cases) == set(saved)
    for cid, case in cases.items():
        for section in ("problem", "data", "model", "train"):
            assert case["cfg"][section] == saved[cid]["cfg"][section], (cid, section)


def test_index_lists_the_five_series():
    index = pd.read_csv(paths.CONTROLS / "INDEX.csv")
    assert list(zip(index.description, index.run_id, index.n_done)) == [(n, f"run_{r:03d}", c) for n, r, c in SERIES]


def test_launcher_lists_a_control_suite():
    import subprocess
    import sys
    r = subprocess.run([sys.executable, str(Path(paths.ROOT) / "scripts" / "run_baseline.py"), "--config",
                        str(paths.CONFIGS / "controls" / "equal_time.toml"), "--list"], capture_output=True, text=True)
    assert r.returncode == 0 and "6 cases" in r.stdout, r.stdout + r.stderr


@pytest.mark.parametrize("name,run,count", SERIES)
def test_saved_metrics_follow_from_the_weights(name, run, count):
    """One case per series, evaluated in the current environment (the series were trained in another one)."""
    cdir = sorted((paths.run_dir(paths.CONTROLS, run) / "cases").iterdir())[0]
    model, case = experiments.load_case_model(cdir)
    with np.load(cdir / "points.npz") as z:
        got = metrics.evaluate(model, case["cfg"], {k: z[k] for k in z.files})
    saved = json.loads((cdir / "metrics.json").read_text())
    for key in ("rmse", "res_rms", "res_rms_nustar", "ic_rmse", "bc_rmse"):
        assert got[key] == pytest.approx(saved[key], rel=1e-3), key
