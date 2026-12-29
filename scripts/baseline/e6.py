"""E6: residual-based error estimate, boundary traces and energy for trained models.

For e = u_theta - u* and r = u_theta,t - nu u_theta,xx (u* solves the PDE exactly):
  e_t - nu e_xx = r,  so with zero boundary values  ||e(t)||_2 <= ||e(0)||_2 + int_0^t ||r(s)||_2 ds =: B(t).
The estimate assumes e = 0 on the boundary; a trained network has nonzero boundary traces g0(t), g1(t) (saved), and a
violation of the bound is to be attributed to them, not read as a refutation.
Usage: python e6.py --run N      -> results/run_NNN/e6/{e6_summary.csv, e6_traces.npz}
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from heatpinn import config as cfgmod
from heatpinn import exact
from heatpinn import experiments
from heatpinn import paths
from heatpinn import pointstore
from heatpinn import metrics


def _trapz(y, x, axis=-1):
    return np.trapezoid(y, x, axis=axis)


def _cumtrapz(y, x):
    return np.concatenate([[0.0], np.cumsum(0.5 * (y[1:] + y[:-1]) * np.diff(x))])


def exact_ux(s, x, t):
    """u*_x from the series (same series as u*)."""
    k = s.n * np.pi / s.L
    return (s.c * k * np.exp(-s.nu * k ** 2 * t[..., None]) * np.cos(k * x[..., None])).sum(-1)


def model_fields(model, x, t, nu):
    """u, u_x, r = u_t - nu u_xx of the network at flat numpy points (autograd)."""
    dt = next(model.parameters()).dtype
    X = torch.as_tensor(x, dtype=dt).requires_grad_(True)
    Tt = torch.as_tensor(t, dtype=dt).requires_grad_(True)
    u = model(X, Tt)
    ones = torch.ones_like(u)
    u_t, u_x = torch.autograd.grad(u, (Tt, X), ones, create_graph=True)
    u_xx, = torch.autograd.grad(u_x, X, torch.ones_like(u_x))
    f = lambda a: a.detach().double().numpy()
    return f(u), f(u_x), f(u_t - nu * u_xx)


def analyse(model, pr, nx, nt, s):
    """All E6 quantities for one model on an nx x nt grid; arrays of length nt unless noted."""
    L, T, nu = pr["L"], pr["T"], pr["nu"]
    x, t = np.linspace(0, L, nx), np.linspace(0, T, nt)
    X, Tt = np.meshgrid(x, t, indexing="ij")                       # shape (nx, nt)
    u, ux, r = (a.reshape(nx, nt) for a in model_fields(model, X.ravel(), Tt.ravel(), nu))
    ue, uxe = exact.u_exact_np(X, Tt, s), exact_ux(s, X, Tt)
    e = u - ue
    e_norm = np.sqrt(_trapz(e ** 2, x, axis=0))                     # ||e(t)||_2 over x
    r_norm = np.sqrt(_trapz(r ** 2, x, axis=0))                     # ||r(s)||_2 over x
    B = e_norm[0] + _cumtrapz(r_norm, t)                            # B(t) = ||e(0)|| + int_0^t ||r||
    return dict(t=t, e_norm=e_norm, r_norm=r_norm, B=B,
                g0=u[0], g1=u[-1],                                  # boundary traces u_theta(0,t), u_theta(L,t)
                E_pred=0.5 * _trapz(u ** 2, x, axis=0), E_exact=0.5 * _trapz(ue ** 2, x, axis=0),
                dE_pred=-nu * _trapz(ux ** 2, x, axis=0), dE_exact=-nu * _trapz(uxe ** 2, x, axis=0))


def summarize(a, e6):
    """Scalar summary of one analyse() result."""
    B, en = a["B"], a["e_norm"]
    viol = en - B
    E = a["E_pred"]
    inc = np.maximum(np.diff(E), 0.0).max() / max(E[0], 1e-300)
    return {"e_norm_T": en[-1], "B_T": B[-1], "ratio_T": en[-1] / B[-1], "max_ratio": float((en / B).max()),
            "bound_holds": bool(viol.max() <= e6["bound_rel_tol"] * B.max()), "max_violation": float(max(viol.max(), 0.0)),
            "e_norm_0": en[0], "r_int_T": B[-1] - en[0],
            "bc_max_x0": float(np.abs(a["g0"]).max()), "bc_max_xL": float(np.abs(a["g1"]).max()),
            "E_monotone": bool(inc <= e6["mono_rel_tol"]), "E_max_increase_rel": float(inc),
            "E_T_pred": E[-1], "E_T_exact": a["E_exact"][-1],
            "dE_pred_max": float(a["dE_pred"].max())}


def zero_function(pr, nx, nt, s):
    """Counterexample v == 0: r = 0, zero boundary values, wrong initial condition. B(t) = ||e(0)|| = ||u0||."""
    L, T = pr["L"], pr["T"]
    x, t = np.linspace(0, L, nx), np.linspace(0, T, nt)
    X, Tt = np.meshgrid(x, t, indexing="ij")
    e = -exact.u_exact_np(X, Tt, s)
    e_norm = np.sqrt(_trapz(e ** 2, x, axis=0))
    return {"e_norm_0": e_norm[0], "e_norm_T": e_norm[-1], "B_T": e_norm[0], "r_int_T": 0.0, "bc_max_x0": 0.0,
            "bc_max_xL": 0.0, "ratio_T": e_norm[-1] / e_norm[0], "max_ratio": float((e_norm / e_norm[0]).max())}


def mode_amplitudes(model, pr, s, n_list=(1, 3), nx=400, nt=201):
    """a_n(t) = (2/L) int_0^L u(x,t) sin(n pi x / L) dx for the network and for the exact solution.
    Same trapezoid rule for both, so the quadrature error cancels in the difference."""
    L, T = pr["L"], pr["T"]
    x, t = np.linspace(0, L, nx), np.linspace(0, T, nt)
    X, Tt = np.meshgrid(x, t, indexing="ij")
    u = metrics.predict(model, X, Tt)
    ue = exact.u_exact_np(X, Tt, s)
    out = {"t": t}
    for n in n_list:
        w = np.sin(n * np.pi * x / L)[:, None]
        out[f"a{n}_pred"] = 2.0 / L * _trapz(u * w, x, axis=0)
        out[f"a{n}_exact"] = 2.0 / L * _trapz(ue * w, x, axis=0)
    return out


def modes_main(run, results=paths.BASELINE):
    """E4 post-processing: mode amplitudes a_n(t), n = 1, 3, and their errors -> results/run_NNN/e4_modes.{csv,npz}."""
    import pandas as pd
    run_dir = paths.run_dir(results, run)
    rows, tr = [], {}
    for cj in sorted((run_dir / "cases").glob("*/config.json")):
        if not (cj.parent / "metrics.json").exists():
            continue
        model, case = experiments.load_case_model(cj.parent)
        pr = case["cfg"]["problem"]
        m = mode_amplitudes(model, pr, exact.get_series(pr))
        row = {"id": case["id"], "variant": case["variant"], "seed": case["seed"], "n_obs": case["n_obs"], "sigma": case["sigma"]}
        for n in (1, 3):
            err = m[f"a{n}_pred"] - m[f"a{n}_exact"]
            row.update({f"a{n}_err_max": float(np.abs(err).max()), f"a{n}_err_T": float(err[-1]),
                        f"a{n}_rel_err_max": float(np.abs(err).max() / max(np.abs(m[f"a{n}_exact"]).max(), 1e-300))})
        rows.append(row)
        for k, v in m.items():
            tr[f"{case['id']}|{k}"] = v
    pd.DataFrame(rows).to_csv(run_dir / "e4_modes.csv", index=False)
    np.savez_compressed(run_dir / "e4_modes.npz", **tr)
    print(f"E4 modes: {len(rows)} cases -> {run_dir / 'e4_modes.csv'}")


def main(argv=None):
    pointstore.restore()
    import pandas as pd
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=int, required=True)
    ap.add_argument("--results-dir", default=str(paths.BASELINE))
    ap.add_argument("--modes", action="store_true", help="E4: mode amplitudes a_n(t) instead of the E6 estimate")
    a = ap.parse_args(argv)
    if a.modes:
        return modes_main(a.run, a.results_dir)
    run_dir = paths.run_dir(a.results_dir, a.run)
    e6 = cfgmod.load_config()["e6"]
    rows, traces = [], {}
    for cj in sorted((run_dir / "cases").glob("*/config.json")):
        cdir = cj.parent
        if not (cdir / "metrics.json").exists():
            continue
        model, case = experiments.load_case_model(cdir)
        pr = case["cfg"]["problem"]
        s = exact.get_series(pr)
        base = analyse(model, pr, e6["nx"], e6["nt"], s)
        fine = analyse(model, pr, (e6["nx"] - 1) * e6["refine"] + 1, (e6["nt"] - 1) * e6["refine"] + 1, s)   # grid sensitivity
        row = {"id": case["id"], "block": case["block"], "variant": case["variant"], "seed": case["seed"],
               "n_obs": case["n_obs"], "sigma": case["sigma"], "w_pde": case["cfg"]["train"]["w_pde"]}
        row.update(summarize(base, e6))
        fs = summarize(fine, e6)
        row.update(B_T_fine=fs["B_T"], e_norm_T_fine=fs["e_norm_T"], rel_diff_B_T=abs(fs["B_T"] - row["B_T"]) / row["B_T"],
                   rel_diff_e_T=abs(fs["e_norm_T"] - row["e_norm_T"]) / max(row["e_norm_T"], 1e-300))
        rows.append(row)
        for k, v in base.items():
            traces[f"{case['id']}|{k}"] = v
    out = run_dir / "e6"
    out.mkdir(exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "e6_summary.csv", index=False)
    if rows:     # per variant: median over seeds of ||e(T)|| / B(T) and the number of models for which the bound holds
        keys = ["block", "variant", "w_pde", "n_obs", "sigma"]
        g = df.groupby(keys, dropna=False)
        tab = g.agg(n=("ratio_T", "size"), median_ratio_T=("ratio_T", "median"), median_e_T=("e_norm_T", "median"),
                    median_B_T=("B_T", "median"), bound_holds=("bound_holds", "sum"), E_monotone=("E_monotone", "sum")).reset_index()
        tab.to_csv(out / "e6_by_variant.csv", index=False)
    np.savez_compressed(out / "e6_traces.npz", **traces)
    if rows:
        pr = json.loads(next((run_dir / "cases").glob("*/config.json")).read_text())["cfg"]["problem"]
        z = zero_function(pr, e6["nx"], e6["nt"], exact.get_series(pr))
        (out / "zero_function.json").write_text(json.dumps(z, indent=1, default=float))
    print(f"E6: {len(rows)} cases -> {out}")


if __name__ == "__main__":
    main()
