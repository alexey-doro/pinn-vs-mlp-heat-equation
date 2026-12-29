"""Paired comparisons of the control experiments and figures F21, F22. Reads saved metrics only.

Tables in results/controls/tables/: E7_paired.csv (every wrong-diffusivity model with its matched MLP and
correct-nu PINN), E7_cells.csv (means over seeds), wins.csv, controls.csv, controls_summary.csv.

"Original L2 control" = run_015 (Adam weight decay 1e-4, alpha = 5e-5). It is not the strengthened L2 baseline
of the extension stage (alpha = 1e-3, results/extensions/tables/regularized_baselines.csv).
"""
import numpy as np
import pandas as pd

import controls_common as C

COLOR = {"MLP": "#d95f02", "L2": "#127872", "PINN": "#1f4e9c"}
PAIRED_COLUMNS = ["run", "id", "series", "regime", "variant", "seed", "n_obs", "sigma", "w_pde", "nu_m", "steps", "rmse",
                  "res_rms", "res_rms_nustar", "true_nu", "delta_true_nu", "mlp", "delta_mlp", "analytic_grid",
                  "analytic_continuous"]
CONTROL_COLUMNS = ["run", "id", "series", "variant", "seed", "n_obs", "sigma", "w_pde", "weight_decay", "steps",
                   "time_budget_s", "train_time_s", "overshoot_s", "rmse", "res_rms"]


def load(name):
    """Metrics of one series, checked against the reference protocol (nu = 0.05, L = T = 1, 100 x 100 test grid)."""
    if name == "E3":
        table = pd.concat([C.metrics_table(C.paths.run_dir(C.paths.BASELINE, n)) for n in C.OPT["runs"]["E3"]],
                          ignore_index=True)
    else:
        table = C.metrics_table(C.run_dir(name))
    for r in table.to_dict("records"):
        cfg = C.config(C.case_folder(r))
        pr = cfg["problem"]
        ic = "high_harmonic" if name == "harmonic" else "A"
        want = C.OPT["regimes"].get(r.get("regime"))
        if ((pr["ic"], pr["nu"], pr["L"], pr["T"]) != (ic, 0.05, 1, 1) or cfg["data"]["test_grid"] != [100, 100]
                or cfg["data"]["time_warp_power_test"] != 1
                or (want and (r["n_obs"], r["sigma"]) != (want["n_obs"], want["sigma"]))):
            raise ValueError(f"incompatible reference protocol in {r['run']} {r['id']}")
    return table.assign(series=name)


def same_data(a, b):
    x, y = C.points(C.case_folder(a)), C.points(C.case_folder(b))
    return all(np.array_equal(x[k], y[k]) for k in ("P1_x", "P1_t", "P1_y", "P4_x", "P4_t"))


def analytic_errors(nu_m, nu=0.05):
    """RMSE between the exact solutions for nu_m and nu: on the test grid and in the continuum."""
    t = np.linspace(0, 1, 100)
    sin2 = np.mean(np.sin(np.pi * np.linspace(0, 1, 100)) ** 2)
    grid = np.sqrt(sin2 * np.mean((np.exp(-nu_m * np.pi ** 2 * t) - np.exp(-nu * np.pi ** 2 * t)) ** 2))

    def F(z):
        return -np.expm1(-z) / z

    a, b = nu_m * np.pi ** 2, nu * np.pi ** 2
    return float(grid), float(np.sqrt(0.5 * (F(2 * a) - 2 * F(a + b) + F(2 * b))))


def pair_e7(long):
    """Each wrong-nu PINN with the correct-nu PINN and the MLP of the same regime, budget and seed."""
    out = []
    for name, controls in (("E7_short", load("short_controls")), ("E7", long)):
        table = load(name).rename(columns={"axis:train.nu_pde": "nu_m"})
        for r in table.to_dict("records"):
            if r["variant"] == "physics_only":
                r["analytic_grid"], r["analytic_continuous"] = analytic_errors(r["nu_m"])
            else:
                g = controls[(controls.seed == r["seed"]) & (controls.regime == r["regime"])]
                for key, w in (("true_nu", r["w_pde"]), ("mlp", 0.0)):
                    ref = g[g.w_pde == w].iloc[0].to_dict()
                    if (ref["steps"], ref["n_obs"], ref["sigma"]) != (r["steps"], r["n_obs"], r["sigma"]):
                        raise ValueError(f"unmatched control for {r['id']}")
                    if not same_data(r, ref):
                        raise ValueError(f"unpaired data for {r['id']}")
                    r[key], r["delta_" + key] = ref["rmse"], r["rmse"] - ref["rmse"]
            out.append(r)
    return pd.DataFrame(out)[PAIRED_COLUMNS]


def cells(pairs):
    g = pairs[pairs.variant == "pinn"].groupby(["steps", "regime", "nu_m", "w_pde"], as_index=False)
    out = g.agg(seeds=("seed", "size"), pinn_rmse=("rmse", "mean"), mlp_rmse=("mlp", "mean"),
                true_nu_rmse=("true_nu", "mean"), seeds_better_than_mlp=("delta_mlp", lambda x: int((x < 0).sum())),
                seeds_better_than_true=("delta_true_nu", lambda x: int((x < 0).sum())))
    out["cell_beats_mlp"] = (out.pinn_rmse < out.mlp_rmse).astype(int)
    return out


def figure_controls(other, plateau):
    plt = C.pyplot()
    fig, axs = plt.subplots(2, 2, figsize=(11, 7.8), layout="constrained")
    panels = [("Sparse noisy samples (R1), 20,000 steps",
               [("E2", "mlp", "MLP", "MLP"), ("regularized", "mlp", "MLP + weight decay 1e-4\n(original L2 control)", "L2"),
                ("E2", "pinn", "PINN", "PINN")]),
              ("Equal training time (R1), 10 seconds",
               [("equal_time", "mlp", "MLP", "MLP"), ("equal_time", "pinn", "PINN", "PINN")]),
              ("Mode 24, N = 50 clean observations",
               [("harmonic", "mlp", "MLP", "MLP"), ("harmonic", "pinn", "PINN", "PINN")])]
    for ax, (title, groups) in zip(axs.flat[:3], panels):
        for j, (series, variant, _, color) in enumerate(groups):
            d = other[(other.series == series) & (other.variant == variant) & (other.n_obs != 200)].rmse
            ax.scatter(j + np.linspace(-.08, .08, len(d)), d, color=COLOR[color], s=28)
            ax.hlines(d.mean(), j - .21, j + .21, color=COLOR[color], lw=2.5)
        ax.set(xticks=range(len(groups)), xticklabels=[g[2] for g in groups], yscale="log", ylabel="RMSE", title=title,
               xlim=(-.5, len(groups) - .5))
    ax = axs[1, 1]
    m = plateau[plateau.w_pde > 0].groupby("w_pde")[["network", "fixed_rmse", "free_rmse"]].mean()
    for col, label, color, style in (("network", "PINN", COLOR["PINN"], "o-"),
                                     ("fixed_rmse", "Amplitude only", COLOR["MLP"], "s--"),
                                     ("free_rmse", "Amplitude and decay rate", COLOR["L2"], "^:")):
        ax.loglog(m.index, m[col], style, label=label, color=color)
    ax.set(title="Reduced models (R1)", xlabel="Physics weight λ", ylabel="Mean RMSE")
    ax.legend(fontsize=8)
    for ax in axs.flat:
        ax.grid(axis="y", alpha=.2, which="both")
    fig.suptitle("Additional controls   /   points: seeds 42–44     bars: arithmetic means", fontsize=14)
    C.save_fig(fig, "F21_controls")


def figure_budget(pairs):
    plt = C.pyplot()
    fig, axs = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for ax, reg in zip(axs, ("R1", "R2")):
        d = pairs[(pairs.regime == reg) & (pairs.w_pde == .1) & (pairs.variant == "pinn")]
        for (steps, g), color, marker in zip(d.groupby("steps"), (COLOR["MLP"], COLOR["PINN"]), ("s", "o")):
            m = g.groupby("nu_m").rmse.mean()
            m.loc[.05] = g.true_nu.mean()                      # matched correct-nu PINN
            m = m.sort_index()
            ax.semilogy(m.index, m.values, marker + "-", color=color, label=f"PINN, {int(steps):,} steps")
            ax.axhline(g.mlp.mean(), ls="--", color=color, label=f"MLP, {int(steps):,} steps")
        ax.axvline(.05, color="0.6", lw=.8, ls=":")
        ax.set(title=f"{reg}, λ = 0.1", xlabel="Diffusivity in the residual term (true value 0.05)", ylabel="Mean RMSE")
    fig.legend(*axs[0].get_legend_handles_labels(), loc="outside lower center", ncols=4, fontsize=8)
    C.save_fig(fig, "F22_E7_budget")


def main():
    base = load("E2")
    base = base[((base.n_obs == 20) & (base.sigma == .05)) | ((base.n_obs == 200) & (base.sigma == 0))].copy()
    long = load("E3")
    long = long[long.block.str.match("E3[ab]_")].copy()

    pairs = pair_e7(long)
    C.save_table(pairs, "E7_paired.csv")
    C.save_table(cells(pairs), "E7_cells.csv")
    wins = pairs[pairs.variant == "pinn"].groupby(["steps", "regime"]).agg(
        cases=("seed", "size"), beats_mlp=("delta_mlp", lambda x: int((x < 0).sum())),
        beats_true=("delta_true_nu", lambda x: int((x < 0).sum()))).reset_index()
    C.save_table(wins, "wins.csv")

    other = pd.concat([base, load("regularized"), load("harmonic"), load("equal_time")], ignore_index=True)
    for col in ("weight_decay", "time_budget_s"):
        other[col] = other[col].fillna(0.0)                   # series 1 has no such options
    other["overshoot_s"] = np.where(other.time_budget_s > 0, other.train_time_s - other.time_budget_s, np.nan)
    C.save_table(other[CONTROL_COLUMNS], "controls.csv")
    summary = other.groupby(["series", "n_obs", "variant"]).agg(
        seeds=("seed", "size"), rmse=("rmse", "mean"), sd=("rmse", "std"), residual=("res_rms", "mean"),
        seconds=("train_time_s", "mean"), steps=("steps", "mean")).reset_index()
    C.save_table(summary, "controls_summary.csv")
    print(summary.to_string(index=False))
    print(wins.to_string(index=False))

    plateau = pd.read_csv(C.TABLES / "plateau.csv")                 # written by reduced_models.py
    figure_controls(other, plateau)
    figure_budget(pairs)


if __name__ == "__main__":
    main()
