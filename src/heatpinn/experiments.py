"""Suites -> list of cases, and execution of one case.

A suite file is a normal config file (same sections as default.toml) plus
  [suite] name = "E2"
  [sweep] mode = "grid" | "zip"; [sweep.axes] "section.key" = [values]      (simple suites)
  [[suite.blocks]] name, [suite.blocks.set] constants, [suite.blocks.sweep] (same as [sweep]),
  [[suite.blocks.variants]] name + [suite.blocks.variants.set]                 (E3c, E5 ...)
Every case = (block, sweep combination, variant) x seed x (n_obs | sensor grid) x sigma.
Precedence: default < suite file < block.set < sweep < variant < command-line --set.
"""
import copy
import hashlib
import itertools
import json
import re
import time
from pathlib import Path

import numpy as np
import torch

from heatpinn import config as cfgmod
from heatpinn import data
from heatpinn import exact
from heatpinn import metrics
from heatpinn import models
from heatpinn import train


def _resolve_axis(cfg, vals):
    """'@suite.lambda_list' refers to another config value."""
    if isinstance(vals, str) and vals.startswith("@"):
        cur = cfg
        for k in vals[1:].split("."):
            cur = cur[k]
        return cur
    return vals


def _combos(cfg, sweep):
    axes = (sweep or {}).get("axes", {})
    if not axes:
        return [{}]
    keys = list(axes)
    vals = [_resolve_axis(cfg, axes[k]) for k in keys]
    mode = sweep.get("mode", "grid")
    if mode == "grid":
        return [dict(zip(keys, c)) for c in itertools.product(*vals)]
    if mode == "zip":
        if len({len(v) for v in vals}) != 1:
            raise ValueError("sweep mode 'zip' needs axes of equal length")
        return [dict(zip(keys, c)) for c in zip(*vals)]
    raise ValueError(f"sweep.mode must be 'grid' or 'zip', got '{mode}'")


def auto_variant(tr):
    """Name of the loss variant from its weights (E3c names are given explicitly in suite files)."""
    if tr["w_pde"] == 0 and tr["w_data"] > 0 and tr["w_ic"] > 0 and tr["w_bc"] > 0:
        return "mlp"
    if tr["w_pde"] > 0 and tr["w_data"] > 0 and tr["w_ic"] > 0 and tr["w_bc"] > 0:
        return "pinn"
    return "custom"


def _safe(s):
    return re.sub(r"[^A-Za-z0-9._=+-]", "_", str(s))


def expand(cfg, cli_overrides=()):
    """All cases of a resolved config (cfg already contains the suite file); deduplicated by id."""
    suite = cfg.get("suite", {})
    blocks = suite.get("blocks") or [{"name": suite.get("name", "run"), "sweep": cfg.get("sweep", {})}]
    cases, seen = [], {}
    for blk in blocks:
        for combo in _combos(cfg, blk.get("sweep") or cfg.get("sweep")):
            for var in blk.get("variants") or [{}]:
                c = copy.deepcopy(cfg)
                for k, v in (blk.get("set") or {}).items():
                    cfgmod.set_path(c, k, v)
                for k, v in combo.items():
                    cfgmod.set_path(c, k, v)
                for k, v in (var.get("set") or {}).items():
                    cfgmod.set_path(c, k, v)
                cfgmod.apply_overrides(c, cli_overrides)                  # command line wins
                d = c["data"]
                name = var.get("name") or auto_variant(c["train"])
                sizes = ([(n, None) for n in d["n_obs_list"]] if d["obs_layout"] == "random"
                         else [(g[0] * g[1], tuple(g)) for g in d["sensor_grid_list"]])
                for seed in d["seeds"]:
                    for n_obs, grid in sizes:
                        for sigma in d["sigma_list"]:
                            tag = "_".join(f"{k.split('.')[-1]}={v}" for k, v in combo.items())
                            nn = f"n{n_obs:03d}" + (f"g{grid[0]}x{grid[1]}" if grid else "")
                            cid = _safe(f"{blk.get('name', 'run')}__{name}" + (f"__{tag}" if tag else "")
                                        + f"__seed{seed}__{nn}__sig{sigma}")
                            if len(cid) > 140:
                                cid = cid[:120] + "_" + hashlib.md5(cid.encode()).hexdigest()[:8]
                            case = {"id": cid, "block": blk.get("name", "run"), "variant": name, "axes": combo,
                                    "seed": int(seed), "n_obs": int(n_obs), "grid": list(grid) if grid else None,
                                    "sigma": float(sigma), "cfg": c}
                            if cid in seen:
                                if json.dumps(seen[cid]["cfg"], sort_keys=True) != json.dumps(c, sort_keys=True):
                                    raise ValueError(f"two different cases share the id {cid}")
                                continue                                  # identical duplicate (e.g. collapsed by --set)
                            seen[cid] = case
                            cases.append(case)
    return cases


def _write_json(path, obj):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=float))
    tmp.replace(path)


def case_dir(run_dir, case_id):
    return Path(run_dir) / "cases" / case_id


def run_case(args):
    """Train and evaluate one case; writes only inside its own case directory. metrics.json is written last
    and marks the case as done (resume skips it)."""
    run_dir, case = args
    cdir = case_dir(run_dir, case["id"])
    if (cdir / "metrics.json").exists():
        return {"id": case["id"], "status": "skipped"}
    cdir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    try:
        torch.set_num_threads(1)
        cfg = case["cfg"]
        s = exact.get_series(cfg["problem"])
        P = data.build_points(cfg, case["seed"], case["n_obs"], case["sigma"], case["grid"], s)
        np.savez_compressed(cdir / "points.npz", **P)
        model0 = models.make_model(cfg, case["seed"])          # same seed -> same initial weights for every variant
        res = train.train(cfg, model0, P)
        m = metrics.evaluate(res["model"], cfg, P)
        last = res["log"][-1]
        tr = cfg["train"]
        row = {k: case[k] for k in ("id", "block", "variant", "seed", "n_obs", "sigma")}
        row.update(grid=case["grid"], w_data=tr["w_data"], w_ic=tr["w_ic"], w_bc=tr["w_bc"], w_pde=tr["w_pde"],
                   steps=res["steps"], train_time_s=res["train_time_s"], wall_s=time.perf_counter() - t0)
        row.update({k: tr[k] for k in ("weight_decay", "time_budget_s") if tr.get(k)})     # only when switched on
        row.update({f"axis:{k}": v for k, v in case["axes"].items()})
        row.update({f"final_{k}": last[k] for k in ("L_data", "L_IC", "L_BC", "L_PDE", "loss", "val_mse")})
        row.update(m)
        row.update(train.plateau_flags(res["log"], res["steps"]))   # train-loss-only flag (a)/(b)
        train.write_log_csv(cdir / "log.csv", res["log"])
        np.savez(cdir / "weights.npz", **{k: v.detach().numpy() for k, v in res["model"].state_dict().items()})
        _write_json(cdir / "config.json", {k: case[k] for k in case})
        _write_json(cdir / "metrics.json", row)
        return {"id": case["id"], "status": "done", "wall_s": row["wall_s"], "rmse": m["rmse"], "res_rms": m["res_rms"]}
    except Exception as e:                                      # reported to the user (rule 7d), never swallowed silently
        (cdir / "error.txt").write_text(f"{type(e).__name__}: {e}\n")
        return {"id": case["id"], "status": "error", "error": f"{type(e).__name__}: {e}"}


def load_case_model(cdir):
    """Rebuild a trained model from a case directory (config.json + weights.npz)."""
    cdir = Path(cdir)
    cfg = json.loads((cdir / "config.json").read_text())
    seed = cfg["seed"]
    model = models.make_model(cfg["cfg"], seed)
    w = np.load(cdir / "weights.npz")
    model.load_state_dict({k: torch.as_tensor(w[k]) for k in w.files})
    return model, cfg


def collect_metrics(run_dir):
    """metrics.csv of a run from the per-case metrics.json files (resume-safe)."""
    import pandas as pd
    rows = [json.loads(p.read_text()) for p in sorted((Path(run_dir) / "cases").glob("*/metrics.json"))]
    if not rows:
        return None
    df = pd.DataFrame(rows)
    # regime = the R1/R2/R3 token of the block name (E5: R1 MLP, R2 PINN full colloc, R3 PINN early colloc; E3: data regime R1/R2)
    df.insert(df.columns.get_loc("block") + 1, "regime", df["block"].str.extract(r"(?:^|_)(R\d)(?:_|$)")[0])
    df.to_csv(Path(run_dir) / "metrics.csv", index=False)
    return df
