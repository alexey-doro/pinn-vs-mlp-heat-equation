"""I14, I15: wrong diffusion coefficient nu_m in the physics term (profile A, L = T = 1). No training.

u_m = exp(-nu_m pi^2 t) sin(pi x) solves the wrong PDE exactly. Inner product: mean over the test grid P5
(errors) or the residual points P6 (residuals), as in metrics.evaluate.
"""
import numpy as np
import pandas as pd

import common as C
from heatpinn import metrics

E3_RUNS = ("run_004", "run_005", "run_008")        # models with nu_m = nu*: MLP, PINN lambda in E7, physics_only


def F(z):
    """(1 - exp(-z)) / z, F(0) = 1."""
    z = np.asarray(z, float)
    return np.where(z == 0, 1.0, -np.expm1(-z) / np.where(z == 0, 1.0, z))


def rmse_closed(nu_m, nu_s):
    a, b = nu_m * np.pi ** 2, nu_s * np.pi ** 2
    return float(np.sqrt(max(0.5 * (F(2 * a) + F(2 * b) - 2 * F(a + b)), 0.0)))


def u_wrong(x, t, nu_m):
    return np.exp(-nu_m * np.pi ** 2 * t) * np.sin(np.pi * x)


def select(rows, lambdas):
    """run_013 plus unique models with nu_m = nu* from E2/E3 (MLP, the E7 lambdas, physics_only)."""
    out, seen = [], set()
    for r in rows:
        if r["run"] == "run_013":
            out.append(r)
        elif r["run"] in E3_RUNS and r["variant"] in ("mlp", "pinn", "physics_only") and r["ic"] == "A" \
                and (r["w_pde"] == 0 or r["w_pde"] in lambdas) and r["weights_hash"] not in seen:
            seen.add(r["weights_hash"])
            out.append(r)
    return out


def one_model(row):
    model, case = C.load(row)
    pr, tr = case["cfg"]["problem"], case["cfg"]["train"]
    nu_s, nu_m = pr["nu"], tr.get("nu_pde", 0.0) or pr["nu"]
    P = C.points(row)
    X, T, U = P["P5_x"].ravel(), P["P5_t"].ravel(), P["P5_u"].ravel()
    u = metrics.predict(model, X, T)
    um = u_wrong(X, T, nu_m)
    ms = lambda a: float(np.mean(a ** 2))
    total, fit, model_err = ms(u - U), ms(u - um), ms(um - U)
    cross = 2 * float(np.mean((u - um) * (um - U)))
    _, u_t, _, u_xx = C.fields(model, P["P6_x"], P["P6_t"])
    r_m, r_s, q = u_t - nu_m * u_xx, u_t - nu_s * u_xx, (nu_m - nu_s) * u_xx
    cross_r = 2 * float(np.mean(r_m * q))
    if row["w_data"] == 0:
        regime = "no data"
    else:
        regime = {(20, 0.05): "R1", (200, 0.0): "R2"}.get((row["n_obs"], row["sigma"]), "other")
    head = {**C.keys(row), "regime": regime}
    err = {**head, "rmse_theta_star": np.sqrt(total), "rmse_theta_m": np.sqrt(fit), "rmse_m_star": np.sqrt(model_err),
           "mse_theta_star": total, "mse_theta_m": fit, "mse_m_star": model_err, "cross": cross,
           "cos_fit_model_error": cross / (2 * np.sqrt(fit * model_err)) if fit * model_err > 0 else np.nan}
    res = {**head, "rms_r_m": np.sqrt(ms(r_m)), "rms_r_star": np.sqrt(ms(r_s)), "rms_q": np.sqrt(ms(q)),
           "ms_r_star": ms(r_s), "ms_r_m": ms(r_m), "ms_q": ms(q), "cross": cross_r}
    idn = {**head, "max_abs_identity_defect": float(np.abs(r_s - r_m - q).max()),
           "error_decomposition_defect": total - fit - model_err - cross,
           "residual_decomposition_defect": ms(r_s) - ms(r_m) - ms(q) - cross_r,
           "rel_diff_rmse_vs_series1": abs(np.sqrt(total) - row["rmse"]) / row["rmse"]}
    return err, res, idn


def analytical(rows, err, nu_values, nu_s):
    P = C.points(rows[0])
    X, T, U = P["P5_x"].ravel(), P["P5_t"].ravel(), P["P5_u"].ravel()
    x, t = np.linspace(0, 1, 2001), np.linspace(0, 1, 2001)
    XX, TT = np.meshgrid(x, t, indexing="ij")
    out = []
    for nu in nu_values:
        sq = (u_wrong(XX, TT, nu) - u_wrong(XX, TT, nu_s)) ** 2
        numeric = np.sqrt(np.trapezoid(np.trapezoid(sq, x, axis=0), t))
        row = {"nu_m": nu, "delta_nu": nu - nu_s, "rmse_continuous": rmse_closed(nu, nu_s),
               "rmse_numeric_2001": numeric, "rmse_on_test_grid": float(np.sqrt(np.mean((u_wrong(X, T, nu) - U) ** 2))),
               "rmse_mirrored_nu": rmse_closed(2 * nu_s - nu, nu_s)}
        d = err[(err.regime == "no data") & (err.variant == "physics_only") & np.isclose(err.nu_m, nu)]
        d = d.drop_duplicates("seed")
        for seed in (42, 43, 44):
            v = d[d.seed == seed]
            row[f"physics_only_rmse_s{seed}"] = v.rmse_theta_star.iloc[0] if len(v) else np.nan
        row["physics_only_rmse_mean"] = d.rmse_theta_star.mean()
        out.append(row)
    return pd.DataFrame(out)


def figures(an, err, res, nu_s):
    plt = C.pyplot()
    nu = np.linspace(0.03, 0.10, 200)
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    mean = err.groupby(["regime", "variant", "w_pde", "nu_m"]).rmse_theta_star.mean()
    for ax, reg in zip(axs, ("R1", "R2")):
        ax.plot(nu, [rmse_closed(v, nu_s) for v in nu], "k", label="analytical u_m vs u*")
        ax.plot(an.nu_m, an.physics_only_rmse_mean, "o", color=C.STYLE["physics_only"], label="physics_only (no data)")
        for lam, mark in zip((0.1, 1, 10, 100), "v s D ^".split()):
            if (reg, "pinn", lam) in mean.index.droplevel(3):
                d = mean.loc[reg, "pinn", lam]
                ax.plot(d.index, d.values, marker=mark, lw=1, label=f"PINN lambda={lam:g}")
        ax.axhline(mean.loc[reg, "mlp", 0.0].iloc[0], color=C.STYLE["MLP"], ls="--", label="MLP (mean)")
        ax.set_yscale("log"); ax.set_xlabel("nu_m"); ax.set_title(f"{reg}: RMSE to u*, mean over seeds")
    axs[0].set_ylabel("RMSE"); axs[1].legend(fontsize=6)
    C.save_fig(fig, "G16_wrong_physics_error")

    fig, axs = plt.subplots(2, 2, figsize=(10, 6), sharex=True)
    g = err.groupby(["regime", "w_pde", "nu_m"])[["mse_theta_star", "mse_theta_m", "mse_m_star", "cross"]].mean()
    for row, reg in zip(axs, ("R1", "R2")):
        for ax, lam in zip(row, (1.0, 100.0)):
            d = g.loc[reg, lam]
            for col, lab in (("mse_theta_star", "total"), ("mse_theta_m", "||u - u_m||^2"),
                             ("mse_m_star", "||u_m - u*||^2"), ("cross", "cross term")):
                ax.plot(d.index, d[col], marker="o", lw=1, label=lab)
            ax.axhline(0, color="gray", lw=0.5); ax.set_title(f"{reg}, PINN lambda={lam:g}"); ax.set_xlabel("nu_m")
    axs[0, 0].legend(fontsize=7); fig.tight_layout()
    C.save_fig(fig, "G17_wrong_physics_decomposition")

    fig, axs = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    d = res[res.run == "run_013"]
    for ax, reg in zip(axs, ("R1", "R2")):
        for lam, g in d[d.regime == reg].groupby("w_pde"):
            ax.scatter(g.rms_r_m, g.rms_r_star, s=14, label=f"lambda={lam:g}")
        nd = d[d.regime == "no data"]
        ax.scatter(nd.rms_r_m, nd.rms_r_star, s=14, color=C.STYLE["physics_only"], label="physics_only")
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("RMS r_m (model PDE)"); ax.set_title(reg)
    axs[0].set_ylabel("RMS r* (true PDE)"); axs[0].legend(fontsize=7)
    C.save_fig(fig, "G18_true_vs_model_residual")


def main():
    reg = C.registry()
    lambdas = sorted({r["w_pde"] for r in reg if r["run"] == "run_013"})
    nu_values = sorted({r["nu_m"] for r in reg if r["run"] == "run_013"} | {0.05})
    rows = select(reg, lambdas)
    res_ = C.pmap(one_model, rows)
    err, res, idn = (pd.DataFrame([o[i] for o in res_]) for i in range(3))
    nu_s = 0.05
    an = analytical(rows, err, nu_values, nu_s)
    C.save_table(an, "e7_analytical_comparison.csv")
    C.save_table(err, "e7_error_decomposition.csv")
    C.save_table(res, "e7_residual_decomposition.csv")
    C.save_table(idn, "e7_identity_checks.csv")
    figures(an, err, res, nu_s)
    print(f"{len(rows)} models")
    print(an[["nu_m", "rmse_continuous", "rmse_numeric_2001", "rmse_on_test_grid", "physics_only_rmse_mean",
              "rmse_mirrored_nu"]].to_string(index=False))
    print(idn[["max_abs_identity_defect", "error_decomposition_defect", "residual_decomposition_defect",
               "rel_diff_rmse_vs_series1"]].abs().max().to_string())
    cols = ["rmse_theta_star", "rmse_theta_m", "cos_fit_model_error"]
    print(err.groupby(["regime", "variant", "w_pde", "nu_m"])[cols].mean().loc[["R1", "R2"]].round(5).to_string())
    print(res.groupby(["regime", "w_pde", "nu_m"])[["rms_r_m", "rms_r_star"]].mean().loc[["R1", "R2"]].round(5).to_string())


if __name__ == "__main__":
    main()
