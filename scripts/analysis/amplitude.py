"""I17, I18: amplitude plateau of the profile-A models. No network training.

Projection: a = <u, u*> / ||u*||^2 (space-time, mean over the test grid P5).
One-parameter model a u*: it has zero residual for nu_m = nu*, so lambda does not enter.
Two-parameter model u = a exp(-b t) sin(pi x): the discrete training loss of each case is minimised over (a, b).
"""
import json

import numpy as np
import pandas as pd
import torch

import common as C
from heatpinn import metrics

MAIN_LAMBDAS = (1.0, 10.0, 100.0, 1000.0, 10000.0)


def analytical_a(P, w_data, w_ic, sigma):
    """a = 1 + w_d Z / (w_d S_d + w_IC S_0) with the realised noise, and its conditional standard deviation."""
    phi = P["P1_u_true"]
    eps = P["P1_y"] - phi
    S_d, S_0 = float(np.mean(phi ** 2)), float(np.mean(np.sin(np.pi * P["P2_x"]) ** 2))
    Z = float(np.mean(phi * eps))
    den = w_data * S_d + w_ic * S_0
    if den <= 0:
        return {"S_d": S_d, "S_0": S_0, "Z": Z, "a_analytical": np.nan, "a_std_given_X": np.nan}
    return {"S_d": S_d, "S_0": S_0, "Z": Z, "a_analytical": 1 + w_data * Z / den,
            "a_std_given_X": float(np.sqrt(w_data ** 2 * sigma ** 2 * S_d / (phi.size * den ** 2)))}


def two_param_fit(P, tr, nu_s, nu_m, max_iter):
    """Minimise the training loss over (a, c); b = nu_m pi^2 + c / sqrt(max(lambda, 1)) keeps the problem well scaled."""
    t = {k: torch.as_tensor(P[k], dtype=torch.float64) for k in
         ("P1_x", "P1_t", "P1_y", "P2_x", "P2_u", "P3_x", "P3_t", "P4_x", "P4_t")}
    lam, k2 = tr["w_pde"], nu_m * np.pi ** 2
    scale = 1.0 / np.sqrt(max(lam, 1.0))
    p = torch.tensor([1.0, (nu_s * np.pi ** 2 - k2) / scale], dtype=torch.float64, requires_grad=True)

    def u(x, tt, a, b):
        return a * torch.exp(-b * tt) * torch.sin(np.pi * x)

    def loss():
        a, b = p[0], k2 + scale * p[1]
        out = tr["w_ic"] * torch.mean((a * torch.sin(np.pi * t["P2_x"]) - t["P2_u"]) ** 2)
        out = out + tr["w_bc"] * torch.mean(u(t["P3_x"], t["P3_t"], a, b) ** 2)
        if tr["w_data"] != 0:
            out = out + tr["w_data"] * torch.mean((u(t["P1_x"], t["P1_t"], a, b) - t["P1_y"]) ** 2)
        if lam != 0:
            out = out + lam * torch.mean(((k2 - b) * u(t["P4_x"], t["P4_t"], a, b)) ** 2)
        return out

    opt = torch.optim.LBFGS([p], lr=1.0, max_iter=max_iter, tolerance_grad=1e-14, tolerance_change=1e-18,
                            history_size=20, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        value = loss()
        value.backward()
        return value

    opt.step(closure)
    value = closure()
    q = p.detach()
    return float(q[0]), float(k2 + scale * q[1]), float(value.detach()), float(p.grad.abs().max())


def one_model(row):
    model, case = C.load(row)
    pr, tr = case["cfg"]["problem"], case["cfg"]["train"]
    nu_s, nu_m = pr["nu"], tr.get("nu_pde", 0.0) or pr["nu"]
    P = C.points(row)
    X, T, U = P["P5_x"].ravel(), P["P5_t"].ravel(), P["P5_u"].ravel()
    u = metrics.predict(model, X, T)
    norm2 = float(np.mean(U ** 2))
    a = float(np.mean(u * U) / norm2)
    total, amp, rest = float(np.mean((u - U) ** 2)), (a - 1) ** 2 * norm2, float(np.mean((u - a * U) ** 2))
    head = {**C.keys(row), "w_data": tr["w_data"], "w_ic": tr["w_ic"], "steps": row["steps"],
            "unique": not row["duplicate_of"]}
    proj = {**head, "a_theta": a, "norm_u_star": np.sqrt(norm2), "mse": total, "mse_amplitude": amp,
            "mse_non_amplitude": rest, "amplitude_fraction": amp / total, "decomposition_defect": total - amp - rest,
            "rmse": np.sqrt(total)}
    pred = None
    if nu_m == nu_s:
        an = analytical_a(P, tr["w_data"], tr["w_ic"], row["sigma"])
        rmse_an = abs(an["a_analytical"] - 1) * np.sqrt(norm2)
        pred = {**head, **an, "a_theta": a, "rmse_analytical": rmse_an, "rmse_amplitude_pinn": np.sqrt(amp),
                "rmse_pinn": np.sqrt(total), "mse_ratio_analytical_to_pinn": rmse_an ** 2 / total}
    a2, b2, loss2, grad2 = two_param_fit(P, tr, nu_s, nu_m, C.OPT["two_param"]["max_iter"])
    net_loss = json.loads((C.case_path(row) / "metrics.json").read_text())["final_loss"]     # float32, series 1
    u2 = a2 * np.exp(-b2 * T) * np.sin(np.pi * X)
    two = {**head, "a": a2, "b": b2, "b_exact": nu_s * np.pi ** 2, "loss": loss2, "max_abs_grad": grad2,
           "network_final_loss": net_loss, "network_to_two_param_loss": net_loss / loss2 if loss2 > C.OPT["two_param"]["loss_floor"] else np.nan,
           "rmse_two_param": float(np.sqrt(np.mean((u2 - U) ** 2))), "rmse_pinn": np.sqrt(total),
           "rmse_two_param_to_pinn": float(np.sqrt(np.mean((u2 - u) ** 2)))}
    return proj, pred, two


def regime(df):
    r = np.select([(df.n_obs == 20) & (df.sigma == 0.05), (df.n_obs == 200) & (df.sigma == 0.0)], ["R1", "R2"], "other")
    return np.where(df.w_data == 0, "no data", r)


def figures(summ, pred, two):
    plt = C.pyplot()
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.4))
    for ax, reg in zip(axs, ("R1", "R2")):
        d = summ[summ.regime == reg].sort_values("w_pde")
        x = np.arange(len(d))
        ax.bar(x, d.mse_amplitude, label="amplitude part", color="#4c72b0")
        ax.bar(x, d.mse_non_amplitude, bottom=d.mse_amplitude, label="rest", color="#c7c7c7")
        ax.set_xticks(x, [f"{v:g}" for v in d.w_pde]); ax.set_yscale("log"); ax.set_xlabel("lambda"); ax.set_title(reg)
    axs[0].set_ylabel("mean squared error (mean over seeds)"); axs[0].legend(fontsize=7)
    C.save_fig(fig, "G13_amplitude_decomposition")

    for name, col, frame, label in (("G14_amplitude_model_vs_pinn", "rmse_analytical", pred, "one-parameter model a u*"),
                                    ("G15_two_parameter_model_vs_pinn", "rmse_two_param", two, "two-parameter model")):
        fig, axs = plt.subplots(1, 2, figsize=(9, 3.4))
        for ax, reg in zip(axs, ("R1", "R2")):
            d = frame[(frame.regime == reg) & frame.main_series]
            for seed, g in d.groupby("seed"):
                g = g.sort_values("w_pde")
                line, = ax.plot(g.w_pde, g.rmse_pinn, marker="o", lw=1, label=f"network, seed {seed}")
                ax.plot(g.w_pde, g[col], marker="x", ls="--", lw=1, color=line.get_color(), label=f"{label}, seed {seed}")
            ax.set_xscale("symlog", linthresh=0.01); ax.set_yscale("log"); ax.set_xlabel("lambda"); ax.set_title(reg)
        axs[0].set_ylabel("RMSE"); axs[1].legend(fontsize=6)
        C.save_fig(fig, name)


def main():
    rows = [r for r in C.registry() if r["ic"] == "A"]
    res = C.pmap(one_model, rows)
    proj = pd.DataFrame([o[0] for o in res])
    pred = pd.DataFrame([o[1] for o in res if o[1] is not None])
    two = pd.DataFrame([o[2] for o in res])
    for df in (proj, pred, two):
        df.insert(4, "regime", regime(df))
        # main series of the figures and of the summary: E3 lambda sweep (data = IC = BC = 1, 20000 steps, nu_m = nu*)
        df["main_series"] = df.run.isin(["run_005", "run_008", "run_009"]) & df.block.str.match(r"E3[ab]_") \
            & (df.nu_m == 0.05)
    summ = proj[proj.main_series].groupby(["regime", "w_pde"], as_index=False).agg(
        n_seeds=("seed", "nunique"), a_theta_mean=("a_theta", "mean"), rmse_mean=("rmse", "mean"),
        mse_amplitude=("mse_amplitude", "mean"), mse_non_amplitude=("mse_non_amplitude", "mean"),
        amplitude_fraction_mean=("amplitude_fraction", "mean"))
    for frame, cols in ((pred, ["a_analytical", "rmse_analytical"]), (two, ["rmse_two_param"])):
        add = frame[frame.main_series].groupby(["regime", "w_pde"], as_index=False)[cols].mean()
        summ = summ.merge(add.rename(columns={c: c + "_mean" for c in cols}), on=["regime", "w_pde"])
    C.save_table(proj, "amplitude_projection.csv")
    C.save_table(pred, "amplitude_analytical_prediction.csv")
    C.save_table(two, "two_parameter_model_results.csv")
    C.save_table(summ, "amplitude_error_summary.csv")
    figures(summ, pred, two)

    print(f"{len(rows)} profile-A models; max decomposition defect {proj.decomposition_defect.abs().max():.1e}; "
          f"max two-param gradient {two.max_abs_grad.max():.1e}")
    print(summ.round(5).to_string(index=False))
    m = pred[pred.main_series & (pred.regime == "R1")]
    print(m[["seed", "w_pde", "a_theta", "a_analytical", "a_std_given_X", "rmse_pinn", "rmse_analytical"]]
          .sort_values(["w_pde", "seed"]).round(5).to_string(index=False))


if __name__ == "__main__":
    main()
