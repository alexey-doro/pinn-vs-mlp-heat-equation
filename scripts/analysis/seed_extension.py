"""I7: ten seeds for the key configurations. Development seeds 42-44 and confirmation seeds 45-51 (stage2/results/
run_008) are summarised separately. No training. Needs tables/gate2_model_records.csv (tables_gate2.py).

q_s = RMSE_reference,s / RMSE_model,s on the same seed (q > 1: the model is better than the reference).
The 95 % interval of the geometric mean ratio is a paired t-interval of log q over the confirmation seeds; it assumes
roughly normal log ratios and covers the randomness of seed (data, initialisation, collocation) only.
"""
import numpy as np
import pandas as pd

import common as C

T = C.paths.TABLES
DEV, CONF = (42, 43, 44), tuple(range(45, 52))
NAMES = {"mlp": "MLP", "strengthened_mlp": "strengthened MLP (early stop)", "regularized_mlp": "MLP + L2 1e-3",
         "pinn": "PINN", "pinn_hard": "PINN hard IC+BC", "pinn_compensated": "PINN (1,100,100,1000)",
         "physics_only": "physics_only", "hard_physics_only": "physics_only hard IC+BC"}
COLS = ["run", "id", "seed", "rmse", "ic_rmse", "bc_rmse", "res_rms"]


def dev_models(rec):
    """Seeds 42-44 of each I7 configuration, among the models trained earlier with the same protocol."""
    sel = pd.read_csv(T / "baseline_selected_models.csv")
    hard = pd.read_csv(T / "hard_constraints_comparison.csv")
    sweep = pd.read_csv(T / "loss_weight_sweep.csv")
    out = []
    for regime, n, sigma in (("R1", 20, 0.05), ("R2", 200, 0.0)):
        e2 = rec[(rec.run == "run_004") & rec.block.eq("E2") & (rec.n_obs == n) & np.isclose(rec.sigma, sigma)]
        role = lambda name: sel[(sel.regime == regime) & (sel.model == "MLP") & (sel.role == name)]
        picks = {"mlp": e2[e2.w_pde == 0], "pinn": e2[e2.w_pde == 1], "strengthened_mlp": role("strengthened_es"),
                 "pinn_hard": hard[(hard.regime == regime) & (hard.constraint == "hard_ic_bc") & (hard.model == "pinn")
                                   & (hard.w_pde == 1)],
                 "pinn_compensated": sweep[(sweep.regime == regime) & (sweep.config == "compensated_physics")]}
        if regime == "R1":
            picks["regularized_mlp"] = role("regularized_final")
        out += [p[COLS].assign(regime=regime, config=k) for k, p in picks.items()]
    nodata = {"physics_only": rec[(rec.run == "run_005") & rec.block.eq("E3c_nodata") & rec.variant.eq("physics_only")],
              "hard_physics_only": hard[(hard.regime == "A_nodata") & (hard.constraint == "hard_ic_bc")]}
    out += [p[COLS].assign(regime="A_nodata", config=k) for k, p in nodata.items()]
    return pd.concat(out, ignore_index=True)


def confirmation_models(rec):
    new = rec[rec.run == "s2_run_008"].copy()
    new["regime"] = new.block.str.removeprefix("I7_")
    early = new.variant == "strengthened_mlp"                 # the strengthened MLP is the early-stopped record
    new = new[np.where(early, new.state == "early_stopped", new.state == "final")]
    return new.rename(columns={"variant": "config"})[COLS + ["regime", "config"]]


def summary(models):
    rows = []
    for (regime, config, group), g in models.groupby(["regime", "config", "group"], sort=False):
        v = g.set_index("seed").rmse.sort_index()
        rows.append({"regime": regime, "config": config, "group": group, "n_seeds": len(v), "mean": v.mean(),
                     "std": v.std(ddof=1), "median": v.median(), "min": v.min(), "max": v.max(),
                     **{f"mean_{c}": g[c].mean() for c in ("ic_rmse", "bc_rmse", "res_rms")},
                     "rmse_by_seed": ";".join(f"{s}:{x:.6g}" for s, x in v.items())})
    return pd.DataFrame(rows)


def paired(models):
    rows, t = [], C.OPT["extended"]["t_975"]
    for (regime, group), g in models.groupby(["regime", "group"], sort=False):
        w = g.pivot(index="seed", columns="config", values="rmse")
        refs = ["physics_only"] if regime == "A_nodata" else ["mlp", "strengthened_mlp", "regularized_mlp", "pinn"]
        for ref in [r for r in refs if r in w]:
            for model in w.columns:
                if model == ref:
                    continue
                lq = np.log(w[ref] / w[model])
                row = {"regime": regime, "group": group, "model": model, "reference": ref, "n_pairs": len(lq),
                       "geometric_mean_ratio": float(np.exp(lq.mean())), "min_ratio": float(np.exp(lq.min())),
                       "max_ratio": float(np.exp(lq.max())), "seeds_model_better": int((lq > 0).sum()),
                       "mean_difference": float((w[ref] - w[model]).mean())}
                if group == "confirmation":
                    half = t * lq.std(ddof=1) / np.sqrt(len(lq))
                    row.update(ci95_low=float(np.exp(lq.mean() - half)), ci95_high=float(np.exp(lq.mean() + half)))
                rows.append(row)
    return pd.DataFrame(rows)


def figure(models):
    plt = C.pyplot()
    colors = {k: C.STYLE["MLP"] for k in ("mlp", "strengthened_mlp", "regularized_mlp")}
    colors.update({k: C.STYLE["PINN"] for k in ("pinn", "pinn_hard", "pinn_compensated")})
    colors.update({k: C.STYLE["physics_only"] for k in ("physics_only", "hard_physics_only")})
    titles = {"R1": "R1: N = 20, sigma = 0.05", "R2": "R2: N = 200, sigma = 0", "A_nodata": "no data"}
    fig, axs = plt.subplots(1, 3, figsize=(12, 4.4), gridspec_kw={"width_ratios": [6, 5, 2.2]})
    for ax, (regime, title) in zip(axs, titles.items()):
        here = [c for c in NAMES if ((models.regime == regime) & (models.config == c)).any()]
        for i, c in enumerate(here):
            for k, (group, mark, filled) in enumerate((("development", "o", False), ("confirmation", "s", True))):
                v = models[(models.regime == regime) & (models.config == c) & (models.group == group)].rmse
                x = i + 0.28 * (k - 0.5)
                ax.plot(np.full(v.size, x), v, mark, ms=4, color=colors[c], mfc=colors[c] if filled else "none",
                        ls="none")
                ax.plot([x - 0.11, x + 0.11], [np.exp(np.log(v).mean())] * 2, color="black", lw=1.2)
        ax.set_xticks(range(len(here)), [NAMES[c] for c in here], rotation=35, ha="right", fontsize=7)
        ax.set_yscale("log")
        ax.set_title(title)
        ax.grid(axis="y", lw=0.3, alpha=0.5)
    axs[0].set_ylabel("test RMSE")
    axs[0].legend(handles=[plt.Line2D([], [], marker="o", ls="none", mfc="none", color="gray", label="seeds 42-44"),
                           plt.Line2D([], [], marker="s", ls="none", color="gray", label="seeds 45-51"),
                           plt.Line2D([], [], color="black", label="geometric mean")], fontsize=7)
    fig.tight_layout()
    C.save_fig(fig, "G21_extended_seeds")


def main():
    rec = pd.read_csv(T / "gate2_model_records.csv")
    dev, conf = dev_models(rec), confirmation_models(rec)
    for (regime, config), g in conf.groupby(["regime", "config"]):
        d = dev[(dev.regime == regime) & (dev.config == config)]
        if sorted(g.seed) != list(CONF) or sorted(d.seed) != list(DEV):
            raise LookupError(f"seeds of {regime} {config}: {sorted(d.seed)} / {sorted(g.seed)}")
    models = pd.concat([dev.assign(group="development"), conf.assign(group="confirmation")], ignore_index=True)
    all10 = models.assign(group="all_ten")
    s, p = summary(pd.concat([models, all10])), paired(models)
    C.save_table(s, "extended_seed_comparison.csv")
    C.save_table(p, "extended_seed_paired.csv")
    figure(models)
    print(s[["regime", "config", "group", "n_seeds", "mean", "median", "min", "max"]].to_string(index=False))
    print(p[["regime", "group", "model", "reference", "geometric_mean_ratio", "seeds_model_better", "n_pairs",
             "ci95_low", "ci95_high"]].to_string(index=False))


if __name__ == "__main__":
    main()
