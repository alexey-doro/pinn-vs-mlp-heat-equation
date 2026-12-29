"""Reduced models of the R1 plateau: amplitude only (b = nu pi^2) and amplitude plus decay rate.

u = a exp(-b t) sin(pi x) satisfies both boundary conditions. With unit weights for data and initial condition
  a(b) = (mean_D(y phi_b) + C) / (A + C + lambda (k - b)^2 H),   k = nu pi^2,
and b is chosen by the training objective alone (never by the test error). Writes results/controls/tables/plateau.csv
for the data sets of the E3 loss-weight sweep.
"""
import numpy as np
import pandas as pd

import controls_common as C


def reduced(P, lam, sigma, nu, opt):
    k = nu * np.pi ** 2
    y = P["P1_y"]
    ic = np.mean(np.sin(np.pi * P["P2_x"]) ** 2)

    def cost(b):
        f = np.exp(-b * P["P1_t"]) * np.sin(np.pi * P["P1_x"])
        h = np.exp(-b * P["P4_t"]) * np.sin(np.pi * P["P4_x"])
        den = np.mean(f * f) + ic + lam * (b - k) ** 2 * np.mean(h * h)
        a = (np.mean(f * y) + ic) / den
        return np.mean((a * f - y) ** 2) + ic * (a - 1) ** 2 + lam * (b - k) ** 2 * a * a * np.mean(h * h), a, den

    grid = np.linspace(opt["b_min"], opt["b_max"], opt["scan_points"])
    mid = min(grid, key=lambda b: cost(b)[0])
    lo, hi = max(opt["b_min"], mid - opt["half_width"]), min(opt["b_max"], mid + opt["half_width"])
    for _ in range(opt["iterations"]):
        left, right = (2 * lo + hi) / 3, (lo + 2 * hi) / 3
        if cost(left)[0] < cost(right)[0]:
            hi = right
        else:
            lo = left
    b = (lo + hi) / 2
    _, a, _ = cost(b)
    _, fixed, den = cost(k)
    var = sigma ** 2 * (den - ic) / (len(y) * den ** 2)          # conditional variance of the fixed-b amplitude

    def mse(a, b):
        return np.mean((a * np.exp(-b * P["P5_t"]) * np.sin(np.pi * P["P5_x"]) - P["P5_u"]) ** 2)

    return dict(a_fixed=fixed, conditional_var=var, expected_mse=var * np.mean(P["P5_u"] ** 2),
                fixed_rmse=np.sqrt(mse(fixed, k)), a=a, b=b, free_rmse=np.sqrt(mse(a, b)))


def sweep_table():
    """R1 models of the E3 loss-weight sweep (MLP at lambda = 0, PINN otherwise)."""
    frames = [C.metrics_table(C.paths.run_dir(C.paths.BASELINE, n)) for n in C.OPT["runs"]["E3"]]
    long = pd.concat(frames, ignore_index=True)
    return long[long.block.str.match("E3[ab]_") & (long.regime == "R1")]


def main():
    rows = []
    for r in sweep_table().to_dict("records"):
        cdir = C.case_folder(r)
        fit = reduced(C.points(cdir), r["w_pde"], r["sigma"], C.config(cdir)["problem"]["nu"], C.OPT["reduced"])
        rows.append(dict(seed=r["seed"], w_pde=r["w_pde"], network=r["rmse"], **fit, bc_rmse=r["bc_rmse"],
                         res_rms=r["res_rms"], run=r["run"], id=r["id"]))
    df = pd.DataFrame(rows)
    C.save_table(df, "plateau.csv")
    print(df.groupby("w_pde")[["network", "fixed_rmse", "free_rmse", "bc_rmse"]].mean().round(6).to_string())


if __name__ == "__main__":
    main()
