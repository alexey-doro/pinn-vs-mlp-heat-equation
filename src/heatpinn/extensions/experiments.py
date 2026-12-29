"""One series-2 case: data -> model (or parent model) -> training -> metrics -> files in its case folder."""
import copy
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from heatpinn.extensions import config as config2
from heatpinn import paths
from heatpinn.extensions import data as data2
from heatpinn import exact
from heatpinn import experiments
from heatpinn import metrics
from heatpinn import models
from heatpinn.extensions import models as models2
from heatpinn import train
from heatpinn.extensions import train as train2

ROOT = config2.ROOT
_DATA_KEYS = ("n_ic", "n_bc", "n_colloc", "n_valid", "n_resid_points", "n_dense_ic_bc", "test_grid", "obs_t_range",
              "colloc_t_range", "bc_t_range", "time_warp_power_colloc", "time_warp_power_test", "eval_windows",
              "obs_layout", "colloc_resample", "sensor_x")
_TRAIN_KEYS = ("optimizer", "lr", "lr_schedule", "lr_final", "steps", "lbfgs_steps", "dtype",
               "w_data", "w_ic", "w_bc", "w_pde")


def expand(cfg, cli_overrides=()):
    cases = experiments.expand(cfg, cli_overrides)
    for c in cases:
        config2.validate(c["cfg"])
    return cases


def _setting(case):
    """What must agree between a continuation case and its parent."""
    c = case["cfg"]
    return json.dumps([c["problem"], c["model"], [c["data"][k] for k in _DATA_KEYS], [c["train"][k] for k in _TRAIN_KEYS],
                       train.nu_model(c), case["seed"], case["n_obs"], case["grid"], case["sigma"]], sort_keys=True)


def find_parent(case):
    """The one case folder of suite.s2.parent_run trained with the same settings."""
    run = paths.resolve_run(case["cfg"]["suite"]["s2"]["parent_run"])
    want = _setting(case)
    found = [p.parent for p in sorted(run.glob("cases/*/config.json"))
             if (p.parent / "metrics.json").exists() and _setting(json.loads(p.read_text())) == want]
    if len(found) != 1:
        raise LookupError(f"{len(found)} parent models in {run} for case {case['id']}: {[p.name for p in found]}")
    return found[0]


def _load_state(path):
    with np.load(path) as w:
        return {k: torch.as_tensor(w[k]) for k in w.files}


def load_case_model(cdir, weights="weights.npz"):
    """Model of a series-1 or series-2 case folder, with its ansatz."""
    cdir = Path(cdir)
    case = json.loads((cdir / "config.json").read_text())
    cfg = case["cfg"]
    cfg.setdefault("suite", {}).setdefault("s2", config2.load_config()["suite"]["s2"])
    state = _load_state(cdir / weights)
    net = models.make_model(cfg, case["seed"]).to(next(iter(state.values())).dtype)
    net.load_state_dict(state)
    return models2.wrap(net, cfg), case


def _save_state(path, state):
    np.savez(path, **{k: v.detach().numpy() for k, v in state.items()})


def measure(model, cfg, P):
    """metrics.evaluate (unchanged, series-1 definitions) plus the new columns."""
    m = metrics.evaluate(model, cfg, P)
    err = metrics.predict(model, P["PT_x"], P["PT_t"]) - P["PT_u"]
    m.update({f"pt_{k}": v for k, v in metrics._errs(err, P["PT_u"]).items()})
    m["ic_max_err"] = float(np.max(np.abs(metrics.predict(model, P["P8_ic_x"], P["P8_ic_t"]) - P["P8_ic_u"])))
    m["bc_max_err"] = float(np.max(np.abs(metrics.predict(model, P["P8_bc_x"], P["P8_bc_t"]) - P["P8_bc_u"])))
    nu = train.nu_model(cfg)
    m["res_max_abs"] = float(np.max(np.abs(metrics.residual_np(model, P["P6_x"], P["P6_t"], nu))))
    m["res_rms_p4"] = float(np.sqrt(np.mean(metrics.residual_np(model, P["P4_x"], P["P4_t"], nu) ** 2)))
    return m


def _with_state(model, state):
    other = copy.deepcopy(model)
    models2.base_net(other).load_state_dict(state)
    return other


def run_case(args):
    """Same contract as experiments.run_case: writes only inside the case folder, metrics.json last."""
    run_dir, case = args
    cdir = experiments.case_dir(run_dir, case["id"])
    if (cdir / "metrics.json").exists():
        return {"id": case["id"], "status": "skipped"}
    cdir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    try:
        torch.set_num_threads(1)
        cfg, tr, s2 = case["cfg"], case["cfg"]["train"], case["cfg"]["suite"]["s2"]
        config2.validate(cfg)
        s = exact.get_series(cfg["problem"])
        P = data2.build_points(cfg, case["seed"], case["n_obs"], case["sigma"], case["grid"], s)
        parent = None
        if s2["continue_opt"]:
            parent = find_parent(case)
            with np.load(parent / "points.npz") as z:               # train on exactly the parent's points
                for k in z.files:
                    if not np.array_equal(z[k], P[k]):
                        raise ValueError(f"point set {k} differs from the parent {parent}")
            model0, _ = load_case_model(parent)
            res = train2.continue_training(cfg, model0, P)
        else:
            model0 = models2.make_model(cfg, case["seed"])
            res = train2.train2(cfg, model0, P, data2.Resampler(cfg, case["seed"]))
        np.savez_compressed(cdir / "points.npz", **P)
        model = res["model"]
        last = res["log"][-1]
        row = {k: case[k] for k in ("id", "block", "variant", "seed", "n_obs", "sigma")}
        row.update(grid=case["grid"], w_data=tr["w_data"], w_ic=tr["w_ic"], w_bc=tr["w_bc"], w_pde=tr["w_pde"],
                   steps=res["steps"], train_time_s=res["train_time_s"], validation_s=res["validation_s"],
                   diagnostic_s=res["diagnostic_s"])
        row.update({k: res[k] for k in ("loss_evals", "grad_evals", "closure_calls", "stop_reason", "resample_draws")})
        row.update({k: s2[k] for k in ("ansatz", "reg_type", "reg_weight", "n_val", "colloc_strategy", "colloc_nested",
                                       "continue_opt", "learn_nu", "lbfgs_loss_scale")})
        row.update(parameter_count=models.count_params(models2.base_net(model)), n_colloc=cfg["data"]["n_colloc"],
                   nu_model=train.nu_model(cfg), precision=str(next(model.parameters()).dtype).split(".")[-1],
                   parent_run=s2["parent_run"], parent_id="" if parent is None else parent.name,
                   config_hash=hashlib.md5(json.dumps(cfg, sort_keys=True).encode()).hexdigest())
        row.update({f"axis:{k}": v for k, v in case["axes"].items()})
        row.update({f"final_{k}": last[k] for k in ("L_data", "L_IC", "L_BC", "L_PDE", "L_reg", "loss", "val_mse")})
        row.update(measure(model, cfg, P))
        row.update(train.plateau_flags(res["log"], res["steps"]) if parent is None else {})
        if s2["learn_nu"]:
            nu = res["nu_learned"]
            r = metrics.residual_np(model, P["P6_x"], P["P6_t"], nu)
            row.update(nu_learned=nu, nu_abs_error=abs(nu - cfg["problem"]["nu"]),
                       res_rms_nu_learned=float(np.sqrt(np.mean(r ** 2))))
        if s2["continue_opt"]:
            row.update({k: res[k] for k in ("outer_calls", "lbfgs_history_len", "checkpoint_counts")})
        if "es_state" in res:
            row.update({k: res[k] for k in ("es_step", "es_stop_step", "es_triggered", "es_pv_mse", "pv_mse_final",
                                             "oracle_step", "oracle_p7_mse")})
            for prefix, fname in (("es", "weights_es.npz"), ("oracle", "weights_oracle.npz")):
                _save_state(cdir / fname, res[f"{prefix}_state"])
                m = measure(_with_state(model, res[f"{prefix}_state"]), cfg, P)
                row.update({f"{prefix}_{k}": v for k, v in m.items()})
            train2.write_csv(cdir / "validation.csv", res["val_history"], ["step", "pv_mse", "p7_mse"])
        if res["checkpoints"]:
            (cdir / "checkpoints").mkdir(exist_ok=True)
            rows = []
            for k, state in sorted(res["checkpoints"].items()):
                _save_state(cdir / "checkpoints" / f"step_{k:06d}.npz", state)
                rows.append({"step": k, **measure(_with_state(model, state), cfg, P)})
            train2.write_csv(cdir / "checkpoints.csv", rows, list(rows[0]))
        if res["diag"]:
            train2.write_csv(cdir / "diagnostics.csv", res["diag"], train2.DIAG_COLUMNS)
        train2.write_csv(cdir / "log.csv", res["log"], train2.LOG_COLUMNS)
        _save_state(cdir / "weights.npz", models2.base_net(model).state_dict())
        experiments._write_json(cdir / "config.json", case)
        row["wall_s"] = time.perf_counter() - t0
        experiments._write_json(cdir / "metrics.json", row)
        return {"id": case["id"], "status": "done", "wall_s": row["wall_s"], "rmse": row["rmse"], "res_rms": row["res_rms"]}
    except Exception as e:
        (cdir / "error.txt").write_text(f"{type(e).__name__}: {e}\n")
        return {"id": case["id"], "status": "error", "error": f"{type(e).__name__}: {e}"}
