"""Tests 1-7 of the extended training function. Trainings are 200 steps or fewer, except test 2 (set STAGE2_FULL=1)."""
import json
import math
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from heatpinn.extensions import config as config2
from heatpinn import data
from heatpinn.extensions import data as data2
from heatpinn import exact
from heatpinn import experiments
from heatpinn.extensions import experiments as experiments2
from heatpinn import models
from heatpinn import paths
from heatpinn.extensions import models as models2
import run_extensions as run2
from heatpinn import train
from heatpinn.extensions import train as train2

ROOT = config2.ROOT
MODES = {"mlp": ["train.w_pde=0.0"], "pinn": ["train.w_pde=1.0"], "physics_only": ["train.w_data=0.0"]}


def setup(*sets, n_obs=20, sigma=0.05, seed=42):
    cfg = config2.load_config(None, ["train.steps=200", *sets])
    config2.validate(cfg)
    s = exact.get_series(cfg["problem"])
    P = data2.build_points(cfg, seed, n_obs, sigma, None, s)
    return cfg, P, models2.make_model(cfg, seed)


def fit(cfg, P, m0):
    return train2.train2(cfg, m0, P, data2.Resampler(cfg, 42))


def same(a, b):
    """Bit-for-bit equality of two state dicts or two models."""
    a = a if isinstance(a, dict) else a.state_dict()
    b = b if isinstance(b, dict) else b.state_dict()
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


# ---------------------------------------------------------------- 1. compatibility
@pytest.mark.parametrize("mode", MODES)
def test_compat_bit_for_bit(mode):
    cfg, P, m0 = setup(*MODES[mode], "train.log_grad_norms=true")
    old, new = train.train(cfg, m0, P), fit(cfg, P, m0)
    assert same(old["model"], new["model"])
    assert len(old["log"]) == len(new["log"])
    for a, b in zip(old["log"], new["log"]):
        for k in train.LOG_COLUMNS:
            assert a[k] == b[k] or (math.isnan(a[k]) and math.isnan(b[k])), k


def test_observers_do_not_change_the_trajectory():
    cfg, P, m0 = setup()
    obs, Pv, _ = setup("suite.s2.n_val=20", "suite.s2.val_every=10", "suite.s2.checkpoints=[0,50,200]",
                       "suite.s2.diag_steps=[0,10,100,200]")
    a, b = fit(cfg, P, m0), fit(obs, Pv, m0)
    assert same(a["model"], b["model"])
    assert sorted(b["checkpoints"]) == [0, 50, 200] and same(b["checkpoints"][200], b["model"].state_dict())
    assert same(b["checkpoints"][0], m0.state_dict())
    assert [r["step"] for r in b["diag"]] == [0, 10, 100, 200]
    d = b["diag"][1]
    assert d["update_norm"] > 0 and -1 <= d["cos_pde_other"] <= 1 and math.isnan(d["gn_reg"])
    assert d["gn_w_pde"] == pytest.approx(cfg["train"]["w_pde"] * d["gn_raw_pde"], rel=1e-6)


# ---------------------------------------------------------------- 2. reproduction of series 1 (2 full trainings)
@pytest.mark.skipif(os.environ.get("STAGE2_FULL") != "1", reason="full trainings: set STAGE2_FULL=1")
@pytest.mark.parametrize("w_pde", [0.0, 1.0])
def test_reproduces_series1_run_004(tmp_path, w_pde):
    cfg = config2.load_config(ROOT / "configs" / "baseline" / "E2.toml")
    cases = [c for c in experiments2.expand(cfg) if c["seed"] == 42 and c["n_obs"] == 20 and c["sigma"] == 0.05
             and c["cfg"]["train"]["w_pde"] == w_pde]
    assert len(cases) == 1
    old = paths.run_dir(paths.BASELINE, "run_004") / "cases" / cases[0]["id"]
    res = experiments2.run_case((str(tmp_path), cases[0]))
    assert res["status"] == "done", res
    new = experiments.case_dir(tmp_path, cases[0]["id"])
    with np.load(old / "weights.npz") as a, np.load(new / "weights.npz") as b:
        assert sorted(a.files) == sorted(b.files) and all(np.array_equal(a[k], b[k]) for k in a.files)
    m_old, m_new = (json.loads((d / "metrics.json").read_text()) for d in (old, new))
    for k in ("rmse", "res_rms", "ic_rmse", "bc_rmse", "final_loss"):
        assert m_new[k] == m_old[k], k


# ---------------------------------------------------------------- 3. hard constraints
@pytest.mark.parametrize("kind", ["hard_ic_bc", "hard_ic", "hard_bc"])
@pytest.mark.parametrize("ic", ["A", "B"])
def test_hard_ansatz_conditions_float64(kind, ic):
    off = {"hard_ic_bc": ["train.w_ic=0.0", "train.w_bc=0.0"], "hard_ic": ["train.w_ic=0.0"], "hard_bc": ["train.w_bc=0.0"]}
    cfg = config2.load_config(None, [f'suite.s2.ansatz="{kind}"', f'problem.ic="{ic}"', 'train.dtype="float64"', *off[kind]])
    config2.validate(cfg)
    m = models2.make_model(cfg, 42)
    x = torch.linspace(0.0, 1.0, 101, dtype=torch.float64)
    with torch.no_grad():
        if kind != "hard_bc":
            u0 = torch.as_tensor(exact.u0_exact_np(x.numpy(), exact.get_series(cfg["problem"])))
            assert torch.max(torch.abs(m(x, torch.zeros_like(x)) - u0)) < 1e-14
        if kind != "hard_ic":
            for side in (0.0, 1.0):
                assert torch.max(torch.abs(m(torch.full_like(x, side), x))) < 1e-14
    base = models.make_model(cfg, 42)
    assert models.count_params(m) == models.count_params(base) == 2241 and same(m.net_u, base)


def test_validate_rejects_inconsistent_cases():
    bad = [['suite.s2.ansatz="hard_ic"'], ['suite.s2.reg_weight=0.1'], ['suite.s2.continue_opt="lbfgs"'],
           ['suite.s2.ansatz="hard_bc"', "train.w_bc=0.0", "data.colloc_t_range=[0.0, 0.5]"], ["train.lbfgs_steps=5"]]
    for sets in bad:
        with pytest.raises(ValueError):
            config2.validate(config2.load_config(None, sets))
    with pytest.raises(KeyError):
        config2.load_config(None, ["suite.s2.patiense=3"])


# ---------------------------------------------------------------- 4. point sets
@pytest.mark.parametrize("case_id", ["E2__pinn__w_pde=1.0__seed42__n020__sig0.05",
                                     "E2__mlp__w_pde=0.0__seed43__n200__sig0.0"])
def test_old_sets_unchanged(case_id):
    cdir = paths.run_dir(paths.BASELINE, "run_004") / "cases" / case_id
    case = json.loads((cdir / "config.json").read_text())
    cfg = case["cfg"]
    cfg["suite"]["s2"] = config2.load_config()["suite"]["s2"] | {"n_val": 20}
    P = data2.build_points(cfg, case["seed"], case["n_obs"], case["sigma"], None, exact.get_series(cfg["problem"]))
    with np.load(cdir / "points.npz") as z:
        assert all(np.array_equal(z[k], P[k]) for k in z.files)
        assert set(P) - set(z.files) == {"PT_x", "PT_t", "PT_u", "PV_x", "PV_t", "PV_u_true", "PV_y"}


def test_validation_and_test_sets():
    _, a, _ = setup("suite.s2.n_val=20")
    _, b, _ = setup("suite.s2.n_val=20")
    assert all(np.array_equal(a[k], b[k]) for k in a)
    assert a["PV_x"].size == 20 and a["PT_x"].size == 10000
    assert not np.array_equal(a["PV_y"], a["PV_u_true"])
    train_x = set(np.r_[a["P1_x"], a["P2_x"], a["P3_x"], a["P4_x"]].tolist()) - {0.0, 1.0}
    assert not train_x & set(a["PV_x"].tolist()) and not train_x & set(a["PT_x"].tolist())
    assert not set(a["PV_x"].tolist()) & set(a["PT_x"].tolist())
    assert not set(a["PT_x"].tolist()) & set(np.r_[a["P6_x"], a["P7_x"]].tolist())
    _, c, _ = setup("suite.s2.n_val=20", seed=43)
    assert not np.array_equal(a["PV_x"], c["PV_x"]) and not np.array_equal(a["PT_x"], c["PT_x"])


def test_nested_collocation():
    old = setup()[1]
    pts = {n: setup("suite.s2.colloc_nested=true", f"data.n_colloc={n}")[1] for n in (50, 500, 1000, 1500, 2000)}
    for k in ("P4_x", "P4_t"):
        assert pts[2000][k].size == 2000 and np.array_equal(pts[1000][k], old[k])
        for n in (50, 500):
            assert np.array_equal(pts[n][k], old[k][:n])
        assert np.array_equal(pts[2000][k][:1000], old[k]) and np.array_equal(pts[2000][k][:1500], pts[1500][k])
    assert np.unique(pts[2000]["P4_x"]).size == 2000


def test_resampled_collocation():
    cfg, P, m0 = setup('suite.s2.colloc_strategy="every_k"', "suite.s2.colloc_every=50")
    sampler = data2.Resampler(cfg, 42)
    a = train2.train2(cfg, m0, P, sampler)
    assert a["resample_draws"] == 3                       # before updates 50, 100, 150
    assert same(a["model"], fit(cfg, P, m0)["model"])
    fixed, Pf, _ = setup()
    assert not same(a["model"], fit(fixed, Pf, m0)["model"])
    x = data2.Resampler(cfg, 42).draw()[0]
    assert x.size == 1000 and not set(x.tolist()) & set(P["P4_x"].tolist())


# ---------------------------------------------------------------- 5. regularisation and early stopping
@pytest.mark.parametrize("reg", ["l2", "adamw"])
def test_zero_regularisation_equals_adam(reg):
    cfg, P, m0 = setup()
    cr, _, _ = setup(f'suite.s2.reg_type="{reg}"')
    assert same(fit(cfg, P, m0)["model"], fit(cr, P, m0)["model"])


def test_regularisation_acts_and_l2_differs_from_adamw():
    norm = lambda r: sum(float(p.detach().pow(2).sum()) for p in r["model"].parameters())
    out = {}
    for reg in ("l2", "adamw"):
        cfg, P, m0 = setup("train.w_pde=0.0", f'suite.s2.reg_type="{reg}"', "suite.s2.reg_weight=0.1")
        out[reg] = fit(cfg, P, m0)
    cfg, P, m0 = setup("train.w_pde=0.0")
    plain = norm(fit(cfg, P, m0))
    assert norm(out["l2"]) < plain and norm(out["adamw"]) < plain
    assert not same(out["l2"]["model"], out["adamw"]["model"])
    assert out["l2"]["log"][-1]["L_reg"] > 0 and math.isnan(out["adamw"]["log"][-1]["L_reg"])


def test_early_stopping_ignores_test_sets():
    sets = ("train.w_pde=0.0", "train.lr=0.05", "suite.s2.n_val=20", "suite.s2.val_every=5", "suite.s2.patience=2")
    cfg, P, m0 = setup(*sets)
    Q = dict(P)
    for k in ("P5_u", "P5_x", "P7_u", "PT_u"):
        Q[k] = np.random.default_rng(0).random(P[k].shape)
    a, b = fit(cfg, P, m0), fit(cfg, Q, m0)
    for k in ("es_step", "es_stop_step", "es_triggered", "es_pv_mse", "pv_mse_final"):
        assert a[k] == b[k], k
    assert same(a["es_state"], b["es_state"]) and same(a["model"], b["model"])
    assert a["oracle_p7_mse"] != b["oracle_p7_mse"]          # P7 reaches only the oracle record
    h = a["val_history"]
    upto = [r for r in h if r["step"] <= a["es_stop_step"]]
    assert a["es_pv_mse"] == min(r["pv_mse"] for r in upto) and a["oracle_p7_mse"] == min(r["p7_mse"] for r in h)
    assert [r["step"] for r in h] == list(range(0, 201, 5))
    if a["es_triggered"]:
        assert a["es_stop_step"] == a["es_step"] + 2 * 5


# ---------------------------------------------------------------- 6. L-BFGS closure accounting
@pytest.mark.parametrize("opt", ["lbfgs", "adam"])
def test_continuation_budget_and_counts(monkeypatch, opt):
    cfg, P, m0 = setup()
    parent = fit(cfg, P, m0)["model"]
    c, _, _ = setup(f'suite.s2.continue_opt="{opt}"', 'suite.s2.parent_run="unused"', "suite.s2.closure_budget=60",
                    "suite.s2.checkpoints=[30,60]", "suite.s2.diag_steps=[30]")
    count, real = [0], torch.Tensor.backward

    def counting(self, *a, **k):
        count[0] += 1
        return real(self, *a, **k)

    monkeypatch.setattr(torch.Tensor, "backward", counting)
    r = train2.continue_training(c, parent, P)
    assert r["grad_evals"] == count[0] == r["loss_evals"]
    assert next(r["model"].parameters()).dtype == torch.float64
    assert next(parent.parameters()).dtype == torch.float32
    if opt == "lbfgs":
        assert r["closure_calls"] == count[0] and r["stop_reason"] == "budget"
        assert r["closure_calls"] >= 60 > r["closure_calls"] - r["last_outer_calls"]
        assert all(r["checkpoint_counts"][k] >= k for k in r["checkpoint_counts"])
    else:
        assert count[0] == 60 and r["closure_calls"] == 0 and r["checkpoint_counts"] == {30: 30, 60: 60}
    assert r["log"][-1]["loss"] < r["log"][0]["loss"]
    assert [d["step"] for d in r["diag"]][:2] == [0, r["checkpoint_counts"][30]]   # recorded after an outer call


def test_lbfgs_loss_scale_fills_the_history_for_tiny_losses():
    """Loss far below the hard-coded curvature threshold of torch: empty history without the scale."""
    cfg, P, m0 = setup("train.w_pde=0.0")
    parent = fit(cfg, P, m0)["model"]
    tiny = {k: (v * 1e-4 if k.endswith(("_u", "_y")) else v) for k, v in P.items()}
    with torch.no_grad():
        for p in list(parent.parameters())[-2:]:
            p.mul_(1e-4)                                   # output layer: predictions and loss become tiny
    out = {}
    for scale in (1.0, 1e6):
        c, _, _ = setup("train.w_pde=0.0", 'suite.s2.continue_opt="lbfgs"', 'suite.s2.parent_run="unused"',
                        "suite.s2.closure_budget=40", f"suite.s2.lbfgs_loss_scale={scale}")
        out[scale] = train2.continue_training(c, parent, tiny)
    assert out[1.0]["log"][0]["loss"] < 1e-7
    assert out[1.0]["lbfgs_history_len"] == 0 and out[1e6]["lbfgs_history_len"] > 0
    assert out[1e6]["log"][0]["loss"] == out[1.0]["log"][0]["loss"]          # logged loss is unscaled
    assert out[1e6]["log"][-1]["loss"] < out[1.0]["log"][-1]["loss"]


def test_parents_of_I1_exist_in_series1():
    for run_id, sets in (("run_004", ["train.w_pde=0.0"]), ("run_004", ["train.w_pde=1.0"])):
        cfg = config2.load_config(None, [*sets, "data.seeds=[42]", "data.n_obs_list=[20]", "data.sigma_list=[0.05]",
                                         "train.log_grad_norms=false", 'suite.s2.continue_opt="adam"',
                                         f'suite.s2.parent_run="results/{run_id}"'])
        case, = experiments2.expand(cfg)
        assert experiments2.find_parent(case).parent.parent.name == run_id


# ---------------------------------------------------------------- 7. runner: numbering, resume, no overwrite
def snapshot(folder):
    return {str(p.relative_to(folder)): (p.stat().st_mtime_ns, p.stat().st_size) for p in folder.rglob("*") if p.is_file()}


def test_runner_end_to_end(tmp_path):
    base = ["--results-dir", str(tmp_path), "--workers", "2", "--set", "train.steps=20", "--set", "data.seeds=[42]",
            "--set", "data.n_obs_list=[10]", "--set", "data.sigma_list=[0.0]"]
    extra = ["--set", 'suite.s2.ansatz="hard_ic_bc"', "--set", "train.w_ic=0.0", "--set", "train.w_bc=0.0",
             "--set", "suite.s2.n_val=5", "--set", "suite.s2.val_every=5", "--set", "suite.s2.checkpoints=[10,20]",
             "--set", "suite.s2.diag_steps=[0,20]", "--set", "suite.s2.learn_nu=true"]
    assert run2.main(base + extra) == 0
    first = snapshot(tmp_path / "run_001")
    assert run2.main(base) == 0
    assert sorted(p.name for p in tmp_path.glob("run_*")) == ["run_001", "run_002"]
    assert snapshot(tmp_path / "run_001") == first
    cdir, = (tmp_path / "run_001" / "cases").iterdir()
    for name in ("weights.npz", "weights_es.npz", "weights_oracle.npz", "validation.csv", "checkpoints.csv",
                 "diagnostics.csv", "log.csv", "points.npz", "checkpoints/step_000010.npz"):
        assert (cdir / name).exists(), name
    row = json.loads((cdir / "metrics.json").read_text())
    assert row["ic_max_err"] < 1e-6 and row["bc_max_err"] < 1e-6 and row["nu_learned"] != 0.05 and row["es_step"] >= 0
    model, case = experiments2.load_case_model(cdir)
    with np.load(cdir / "points.npz") as z:
        assert experiments2.measure(model, case["cfg"], dict(z))["rmse"] == row["rmse"]
    assert run2.main(["--results-dir", str(tmp_path), "--workers", "2", "--resume", "1"]) == 0
    after = snapshot(tmp_path / "run_001")
    assert all(after[k] == v for k, v in first.items() if k.startswith("cases"))

    # continuation from the run just made (parent_run is a path), then refusal of a frozen results folder
    cont = base + ["--set", 'suite.s2.continue_opt="lbfgs"', "--set", "suite.s2.closure_budget=20",
                   "--set", f'suite.s2.parent_run="{tmp_path / "run_002"}"']
    assert run2.main(cont) == 0
    cdir3, = (tmp_path / "run_003" / "cases").iterdir()
    r3 = json.loads((cdir3 / "metrics.json").read_text())
    assert r3["precision"] == "float64" and r3["closure_calls"] >= 20 and r3["parent_id"]
    for bad in (ROOT / "results", ROOT, ROOT / "configs"):
        with pytest.raises(PermissionError):
            run2.check_results_dir(bad)
