"""Shared helpers of the step-1 post-processing: model registry, float64 fields, quadrature, safe output."""
import json
import multiprocessing as mp
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from heatpinn import exact
from heatpinn import experiments
from heatpinn import paths, pointstore

pointstore.restore()                      # rebuild missing points.npz files from the shared store

ROOT = paths.ROOT
OPT = tomllib.loads((paths.CONFIGS / "analysis" / "post.toml").read_text())
STYLE = {"MLP": "#d95f02", "PINN": "#1f4e9c", "physics_only": "#2ca02c"}   # colours of series 1
KEY_COLS = ["run", "id", "block", "variant", "seed", "n_obs", "sigma", "w_pde", "nu_m", "in_e6"]


def safe_out(path):
    """Resolve an output path; only the derived files of the extension analysis may be written."""
    p = Path(path).resolve()
    allowed = (paths.TABLES, paths.FIGURES / "extensions", paths.DOCS / "reports" / "extensions")
    if not any(d.resolve() in p.parents for d in allowed):
        raise PermissionError(f"refusing to write outside the analysis outputs: {p}")
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def save_table(df, name):
    df.to_csv(safe_out(paths.TABLES / name), index=False)


def save_fig(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(safe_out(paths.FIGURES / "extensions" / "summary" / f"{name}.{ext}"), dpi=200, bbox_inches="tight")
    import matplotlib.pyplot as plt
    plt.close(fig)


def pyplot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "figure.dpi": 100})
    return plt


def registry():
    """Models of protocol v2 (re-pilot and superseded runs excluded), one dict per case."""
    reg = pd.read_csv(paths.REGISTRY / "ORIGINAL_RUN_REGISTRY.csv", keep_default_na=False)
    return reg[reg["protocol"] == "v2"].to_dict("records")


def keys(row):
    return {k: row[k] for k in KEY_COLS}


S2_RUNS = ("run_002", "run_003", "run_004", "run_005", "run_006", "run_007", "run_008")   # run_001 is the pilot
ES = "@es"      # id suffix of the early-stopped weights of a case folder


def is_s2(row):
    return row["run"].startswith("s2_")


def registry_s2():
    """Series-2 models in the layout of registry(); run "s2_run_00x" keeps them apart from series 1.

    Cases that also store weights_es.npz give a second entry "<id>@es". Time series are stored for I2 only.
    """
    rows = []
    for run in S2_RUNS:
        for cdir in sorted((paths.run_dir(paths.EXTENSIONS, run) / "cases").iterdir()):
            case = json.loads((cdir / "config.json").read_text())
            m = json.loads((cdir / "metrics.json").read_text())
            pr, tr = case["cfg"]["problem"], case["cfg"]["train"]
            base = {"run": f"s2_{run}", "id": cdir.name, "block": case["block"], "variant": case["variant"],
                    "seed": case["seed"], "n_obs": case["n_obs"], "sigma": case["sigma"], "w_pde": tr["w_pde"],
                    "nu_m": tr.get("nu_pde", 0.0) or pr["nu"], "ic": pr["ic"], "steps": m["steps"],
                    "duplicate_of": "", "in_e6": run == "run_004"}
            rows.append(base)
            if (cdir / "weights_es.npz").exists():
                rows.append({**base, "id": cdir.name + ES, "steps": m["es_step"]})
    return rows


def case_path(row):
    base = paths.run_dir(paths.EXTENSIONS, row["run"][3:]) if is_s2(row) else paths.run_dir(paths.BASELINE, row["run"])
    return base / "cases" / row["id"].removesuffix(ES)


def load(row, dtype=torch.float64):
    """(model converted to dtype, case config dict). Weights were trained in float32."""
    if is_s2(row):
        from heatpinn.extensions import experiments as experiments2  # hard-ansatz models need the series-2 loader
        name = "weights_es.npz" if row["id"].endswith(ES) else "weights.npz"
        model, case = experiments2.load_case_model(case_path(row), name)
    else:
        model, case = experiments.load_case_model(case_path(row))
    return model.to(dtype), case


def points(row):
    with np.load(case_path(row) / "points.npz") as z:
        return {k: z[k] for k in z.files}


def fields(fun, x, t, batch=None):
    """u, u_t, u_x, u_xx (float64 numpy) of fun(x, t) at flat points, by autograd in batches."""
    batch = batch or OPT["common"]["batch"]
    out = [np.empty(x.size) for _ in range(4)]
    for i in range(0, x.size, batch):
        X = torch.tensor(x[i:i + batch], dtype=torch.float64, requires_grad=True)
        T = torch.tensor(t[i:i + batch], dtype=torch.float64, requires_grad=True)
        u = fun(X, T)
        u_t, u_x = torch.autograd.grad(u, (T, X), torch.ones_like(u), create_graph=True)
        u_xx, = torch.autograd.grad(u_x, X, torch.ones_like(u_x))
        for o, v in zip(out, (u, u_t, u_x, u_xx)):
            o[i:i + batch] = v.detach().numpy()
    return out


def grid_fields(fun, L, T, n):
    """dict of arrays of shape (n, n) [x index, t index] on the uniform closed grid."""
    x, t = np.linspace(0, L, n), np.linspace(0, T, n)
    X, Tt = np.meshgrid(x, t, indexing="ij")
    u, u_t, u_x, u_xx = (a.reshape(n, n) for a in fields(fun, X.ravel(), Tt.ravel()))
    return {"x": x, "t": t, "u": u, "u_t": u_t, "u_x": u_x, "u_xx": u_xx}


def exact_fields(series, x, t):
    """u*, u*_t, u*_x on the tensor grid x (nx) by t (nt), from the sine series."""
    k = series.n * np.pi / series.L
    decay = np.exp(-series.nu * np.outer(k ** 2, t)) * series.c[:, None]     # (modes, nt)
    sin, cos = np.sin(np.outer(x, k)), np.cos(np.outer(x, k))                # (nx, modes)
    return sin @ decay, sin @ (-series.nu * k[:, None] ** 2 * decay), cos @ (k[:, None] * decay)


def subsample(g, n):
    """The nested grid with n nodes taken from a finer grid_fields result."""
    step = (g["x"].size - 1) // (n - 1)
    if step * (n - 1) != g["x"].size - 1:
        raise ValueError(f"grid {n} is not nested in {g['x'].size}")
    return {k: v[::step] if v.ndim == 1 else v[::step, ::step] for k, v in g.items()}


def weights(n, h, rule="trapz"):
    """Quadrature weights on n equidistant nodes with spacing h."""
    w = np.ones(n)
    if rule == "trapz":
        w[0] = w[-1] = 0.5
        return w * h
    if rule == "simpson":
        if n % 2 == 0:
            raise ValueError("Simpson rule needs an odd number of nodes")
        w[1:-1:2], w[2:-1:2] = 4.0, 2.0
        return w * h / 3.0
    raise ValueError(rule)


def cumtrapz(f, t):
    """Cumulative trapezoidal integral from t[0], same length as t."""
    return np.concatenate([[0.0], np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(t))])


def _init_worker():
    torch.set_num_threads(1)


def pmap(func, items):
    """Order-preserving parallel map (spawn, 1 torch thread per process)."""
    n = OPT["common"]["workers"]
    if n <= 1 or len(items) <= 1:
        torch.set_num_threads(1)
        return [func(i) for i in items]
    with mp.get_context("spawn").Pool(n, initializer=_init_worker) as pool:
        return pool.map(func, items, chunksize=1)


def series_of(case):
    return exact.get_series(case["cfg"]["problem"])
