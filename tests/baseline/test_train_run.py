"""T5, T9, reproducibility across processes."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from heatpinn import config
from heatpinn import data
from heatpinn import exact
from heatpinn import experiments
from heatpinn import models
from heatpinn import train
from helpers import cfg_for

ROOT = Path(__file__).resolve().parents[2]


def test_T5_pinn_lambda0_equals_mlp():
    """lambda = 0 with the PDE graph forced on trains exactly like the MLP (float64, 200 steps)."""
    sets = ['train.dtype="float64"', "train.steps=200"]
    cfg_mlp = cfg_for(*sets, "train.w_pde=0.0")
    cfg_pinn = cfg_for(*sets, "train.w_pde=0.0", "train.compute_pde=true")
    s = exact.get_series(cfg_mlp["problem"])
    P = data.build_points(cfg_mlp, 42, 20, 0.05, None, s)
    m0 = models.make_model(cfg_mlp, 42)
    a, b = train.train(cfg_mlp, m0, P), train.train(cfg_pinn, m0, P)
    assert not a["need_pde"] and b["need_pde"]
    d = max((p - q).abs().max().item() for p, q in zip(a["model"].parameters(), b["model"].parameters()))
    assert d < 1e-9


def test_models_start_from_identical_weights_and_init():
    cfg = cfg_for()
    m1, m2 = models.make_model(cfg, 42), models.make_model(cfg, 42)
    assert all(torch.equal(p, q) for p, q in zip(m1.parameters(), m2.parameters()))
    assert all((p == 0).all() for n, p in m1.named_parameters() if n.endswith("bias"))
    assert not torch.equal(m1.net[0].weight, models.make_model(cfg, 43).net[0].weight)


def test_w_data_zero_leaves_L_data_empty_and_out_of_loss():
    cfg = cfg_for("train.steps=100", "train.w_data=0.0")
    s = exact.get_series(cfg["problem"])
    P = data.build_points(cfg, 42, 20, 0.05, None, s)
    r = train.train(cfg, models.make_model(cfg, 42), P)
    assert np.isnan(r["log"][0]["L_data"]) and not np.isnan(r["log"][0]["L_PDE"])


def run_py(results, *args):
    cmd = [sys.executable, str(ROOT / "scripts" / "run_baseline.py"), "--results-dir", str(results), "--workers", "2", *args]
    return subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)


def test_T9_numbering_sweep_overrides_and_no_overwrite(tmp_path):
    base = ["--set", "train.steps=20", "--set", "data.seeds=[42]", "--set", "data.n_obs_list=[10]", "--set", "data.sigma_list=[0.0]"]
    r1 = run_py(tmp_path, "--config", str(ROOT / "configs/baseline/E2.toml"), *base)
    r2 = run_py(tmp_path, "--config", str(ROOT / "configs/baseline/E2.toml"), *base, "--set", "problem.nu=0.01",
                "--set", 'problem.ic="high_harmonic"')
    assert r1.returncode == 0 and r2.returncode == 0, r1.stdout + r1.stderr + r2.stdout + r2.stderr
    assert sorted(p.name for p in tmp_path.glob("run_*")) == ["run_001", "run_002"]
    c1 = config.load_config(tmp_path / "run_001" / "config_resolved.toml")
    c2 = config.load_config(tmp_path / "run_002" / "config_resolved.toml")
    diff = {k for k in config.flatten(c1) if config.flatten(c1)[k] != config.flatten(c2).get(k)}
    assert diff == {"problem.nu", "problem.ic"}                    # only what was asked changes
    assert (tmp_path / "INDEX.csv").read_text().count("run_00") == 2
    m1 = json.loads(next((tmp_path / "run_001" / "cases").glob("*/metrics.json")).read_text())
    assert m1["steps"] == 20


def test_T9_numbering_is_max_plus_one(tmp_path):
    (tmp_path / "run_007").mkdir()
    r = run_py(tmp_path, "--config", str(ROOT / "configs/baseline/E1.toml"), "--set", "train.steps=10")
    assert r.returncode == 0, r.stdout + r.stderr
    assert (tmp_path / "run_008").is_dir() and not (tmp_path / "run_001").exists()


def test_T9_sweep_grid_and_zip_and_any_key():
    cfg = config.load_config(ROOT / "configs/baseline/E2.toml")
    assert len(experiments.expand(cfg)) == 48
    cfg = config.load_config(None, ['data.seeds=[42]', 'data.n_obs_list=[10]', 'data.sigma_list=[0.0]'])
    cfg["sweep"] = {"mode": "grid", "axes": {"data.n_obs_list": [[10], [20]], "problem.ic": ["A", "B"], "problem.T": [1.0, 2.0],
                                             "train.w_pde": [0.0, 1.0]}}
    cases = experiments.expand(cfg)
    assert len(cases) == 16 and len({c["id"] for c in cases}) == 16     # cartesian product over arbitrary keys
    cfg["sweep"]["mode"] = "zip"
    assert len(experiments.expand(cfg)) == 2
    cfg["sweep"]["axes"]["train.w_pde"] = [0.0]
    with pytest.raises(ValueError):
        experiments.expand(cfg)
    # CLI --set wins over the suite file
    cfg = config.load_config(ROOT / "configs/baseline/E2.toml", ["train.w_pde=2.0"])
    assert {c["cfg"]["train"]["w_pde"] for c in experiments.expand(cfg, ["train.w_pde=2.0"])} == {2.0}


def test_T9_unknown_key_and_resume(tmp_path):
    with pytest.raises(KeyError):
        config.load_config(None, ["train.stepz=10"])
    base = ["--config", str(ROOT / "configs/baseline/E1.toml"), "--set", "train.steps=20"]
    assert run_py(tmp_path, *base).returncode == 0
    cdir = next((tmp_path / "run_001" / "cases").iterdir())
    before = (cdir / "metrics.json").read_text()
    (cdir / "metrics.json").unlink()                                   # simulate an interrupted case
    r = run_py(tmp_path, "--resume", "1")
    assert r.returncode == 0 and "skipped" in r.stdout and "done wall" in r.stdout
    assert (cdir / "metrics.json").exists() and sorted(p.name for p in tmp_path.glob("run_*")) == ["run_001"]


def test_reproducible_sequential_vs_pool(tmp_path):
    """The same case run in-process and inside a spawn pool next to other cases agrees to relative 1e-6."""
    cfg = config.load_config(ROOT / "configs/baseline/E1.toml", ["train.steps=60"])
    cases = experiments.expand(cfg, ["train.steps=60"])
    seq = tmp_path / "seq"
    for c in cases:
        experiments.run_case((str(seq), c))
    r = run_py(tmp_path / "pool", "--config", str(ROOT / "configs/baseline/E1.toml"), "--set", "train.steps=60")
    assert r.returncode == 0, r.stdout + r.stderr
    for c in cases:
        a = json.loads((seq / "cases" / c["id"] / "metrics.json").read_text())
        b = json.loads((tmp_path / "pool/run_001/cases" / c["id"] / "metrics.json").read_text())
        for k in ("rmse", "max_err", "rel_l2", "res_rms", "ic_rmse", "bc_rmse", "final_loss", "final_L_data", "final_L_PDE"):
            if np.isnan(a[k]) and np.isnan(b[k]):          # term not computed (MLP has no L_PDE)
                continue
            assert abs(a[k] - b[k]) <= 1e-6 * max(abs(b[k]), 1e-12), (c["id"], k, a[k], b[k])
        wa, wb = np.load(seq / "cases" / c["id"] / "weights.npz"), np.load(tmp_path / "pool/run_001/cases" / c["id"] / "weights.npz")
        assert all(np.allclose(wa[k], wb[k], rtol=1e-6, atol=1e-9) for k in wa.files)


def test_T11_wrong_nu_residual_of_exact_A():
    """Exact A (float64): residual w.r.t. nu_m is -(nu* - nu_m) pi^2 u*; data and exact solution keep nu*."""
    from helpers import pde_residual_of, rand_xt, series_for
    cfg, s = series_for("A", "train.nu_pde=0.07")
    assert train.nu_model(cfg) == 0.07 and s.nu == 0.05
    x, t = rand_xt(500)
    fun = lambda a, b: exact.u_exact_torch(a, b, s)
    r = pde_residual_of(fun, x, t, train.nu_model(cfg))
    expect = -(s.nu - 0.07) * np.pi ** 2 * fun(x, t)
    assert (r - expect).abs().max() < 1e-10
    P1 = data.build_points(cfg, 42, 20, 0.05, None, s)       # points are the same as for the default nu_pde
    P0 = data.build_points(cfg_for(), 42, 20, 0.05, None, s)
    assert all(np.array_equal(P0[k], P1[k]) for k in P0)


def test_T11_nu_pde_equal_nu_is_bitwise_default():
    sets = ["train.steps=60", "train.log_every=20"]
    c0, c1 = cfg_for(*sets), cfg_for(*sets, "train.nu_pde=0.05")
    s = exact.get_series(c0["problem"])
    P = data.build_points(c0, 42, 20, 0.05, None, s)
    m0 = models.make_model(c0, 42)
    a, b = train.train(c0, m0, P), train.train(c1, m0, P)
    assert all(torch.equal(p, q) for p, q in zip(a["model"].parameters(), b["model"].parameters()))
    assert [r["loss"] for r in a["log"]] == [r["loss"] for r in b["log"]]
