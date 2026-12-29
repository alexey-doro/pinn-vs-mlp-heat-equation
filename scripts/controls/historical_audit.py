"""The earlier 126-entry audit: error bound with and without the boundary lift, and the instantaneous energy balance.

e = u_theta - u*, r = u_theta,t - nu u_theta,xx. Original bound ||e(0)|| + int_0^t ||r||, which assumes zero boundary
traces. With the lift b(x,t) = (1 - x/L) e(0,t) + x/L e(L,t):
  ||e(t)|| <= ||e(0) - b(0)|| + int_0^t ||r - b_t|| + ||b(t)||.
Energy E = 1/2 int u^2: E' = -nu int u_x^2 + int u r + nu [u u_x]; the sum is compared with int u u_t.
Stored weights are evaluated in float64 on the grid [e6] of configs/default.toml and on its refinement; space norms and
time integrals are trapezoidal. This is separate from the later audits (scripts/baseline/e6.py, scripts/analysis/bounds.py).

Writes results/controls/tables/{historical_audit.csv, historical_audit_summary.csv}.
"""
import hashlib

import numpy as np
import pandas as pd
import torch

import controls_common as C
from heatpinn import config as cfgmod
from heatpinn import exact


def cumtrapz(y, x):
    return np.concatenate([[0.0], np.cumsum(0.5 * (y[1:] + y[:-1]) * np.diff(x))])


def model_fields(model, x, t, nu):
    """u, u_x, u_t, r of the network at flat points (autograd)."""
    X = torch.as_tensor(x, dtype=torch.float64).requires_grad_(True)
    Tt = torch.as_tensor(t, dtype=torch.float64).requires_grad_(True)
    u = model(X, Tt)
    u_t, u_x = torch.autograd.grad(u, (Tt, X), torch.ones_like(u), create_graph=True)
    u_xx, = torch.autograd.grad(u_x, X, torch.ones_like(u_x))
    return [a.detach().numpy() for a in (u, u_x, u_t, u_t - nu * u_xx)]


def analyse(model, pr, nx, nt, u_star):
    """Time series of both bounds and of the energy balance; u_star(x, t) is the exact solution."""
    L, T, nu = pr["L"], pr["T"], pr["nu"]
    x, t = np.linspace(0, L, nx), np.linspace(0, T, nt)
    X, Tt = np.meshgrid(x, t, indexing="ij")
    u, ux, ut, r = (a.reshape(nx, nt) for a in model_fields(model, X.ravel(), Tt.ravel(), nu))
    e = u - u_star(X, Tt)

    def integral(a):
        return np.trapezoid(a, x, axis=0)

    def norm(a):
        return np.sqrt(integral(a * a))

    def lift(a):
        return (1 - X / L) * a[0] + X / L * a[-1]

    b = lift(u)                                            # exact boundary values are zero
    out = dict(t=t, e_norm=norm(e), B=norm(e)[0] + cumtrapz(norm(r), t),
               B_corrected=norm(e - b)[0] + cumtrapz(norm(r - lift(ut)), t) + norm(b),
               diffusion=-nu * integral(ux ** 2), source=integral(u * r),
               boundary=nu * (u[-1] * ux[-1] - u[0] * ux[0]), rate=integral(u * ut))
    out["balance_error"] = out["rate"] - out["diffusion"] - out["source"] - out["boundary"]
    return out


def summarize(a, rel_tol):
    """Scalars of one analyse() result; a bound is violated above rel_tol times its maximum."""
    en, B, Bc = a["e_norm"], a["B"], a["B_corrected"]
    return {"e_T": en[-1], "B_T": B[-1], "B_corrected_T": Bc[-1],
            "max_ratio": float((en / np.maximum(B, 1e-300)).max()), "max_excess": float(max(0.0, (en - B).max())),
            "violated": int((en - B).max() > rel_tol * B.max()),
            "corrected_max_ratio": float((en / np.maximum(Bc, 1e-300)).max()),
            "corrected_excess": float(max(0.0, (en - Bc).max())),
            "corrected_fail": int((en - Bc).max() > rel_tol * Bc.max()),
            "balance_max_abs": float(np.abs(a["balance_error"]).max()),
            **{k + "_T": float(a[k][-1]) for k in ("diffusion", "source", "boundary", "rate")},
            "balance_sum_T": float(a["diffusion"][-1] + a["source"][-1] + a["boundary"][-1])}


def weights_key(cdir):
    with np.load(cdir / "weights.npz") as w:
        return hashlib.sha256(b"".join(k.encode() + w[k].tobytes() for k in sorted(w.files))).hexdigest()[:16]


def main():
    e6 = cfgmod.load_config()["e6"]
    fine_grid = tuple((e6[k] - 1) * e6["refine"] + 1 for k in ("nx", "nt"))
    rows = []
    for run in C.OPT["historical_audit"]["runs"]:
        for cdir in sorted((C.paths.run_dir(C.paths.BASELINE, run) / "cases").iterdir()):
            model, case = C.load(cdir)
            model.double()
            pr = case["cfg"]["problem"]
            s = exact.get_series(pr)

            def u_star(x, t):
                return exact.u_exact_np(x, t, s)

            coarse = summarize(analyse(model, pr, e6["nx"], e6["nt"], u_star), e6["bound_rel_tol"])
            fine = summarize(analyse(model, pr, *fine_grid, u_star), e6["bound_rel_tol"])
            rows.append({"run": f"run_{run:03d}", "id": case["id"], "block": case["block"], "variant": case["variant"],
                         "seed": case["seed"], "n_obs": case["n_obs"], "sigma": case["sigma"],
                         "w_pde": case["cfg"]["train"]["w_pde"], "weights_sha": weights_key(cdir), **coarse,
                         **{k + "_fine": v for k, v in fine.items()}})
    df = pd.DataFrame(rows)
    C.save_table(df, "historical_audit.csv")

    def total(g, run):
        return {"run": run, "entries": len(g), "unique_weights": g.weights_sha.nunique(), "violations": int(g.violated.sum()),
                "max_excess": g.max_excess.max(), "max_ratio": g.max_ratio.max(),
                "corrected_fail": int(g.corrected_fail.sum()), "corrected_fail_fine": int(g.corrected_fail_fine.sum()),
                "corrected_max_ratio": g.corrected_max_ratio.max(), "corrected_max_ratio_fine": g.corrected_max_ratio_fine.max(),
                "balance_max_abs_fine": g.balance_max_abs_fine.max()}

    summ = pd.DataFrame([total(g, run) for run, g in df.groupby("run")] + [total(df, "total")])
    C.save_table(summ, "historical_audit_summary.csv")
    print(summ.to_string(index=False))


if __name__ == "__main__":
    main()
