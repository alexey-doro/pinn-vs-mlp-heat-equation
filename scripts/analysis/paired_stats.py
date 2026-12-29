"""I20: descriptive and paired statistics over seeds of the saved models. No training.

Setting = problem and data of a case; method = loss weights, nu_m and collocation window. Identical settings,
methods and seeds that occur in several runs are counted once. Three seeds: descriptive statistics only.
d_s = RMSE_MLP,s - RMSE_method,s, q_s = RMSE_MLP,s / RMSE_method,s (q > 1: the method is better than the MLP).
"""
import json

import numpy as np
import pandas as pd

import common as C

SETTING = ["ic", "n_obs", "sigma", "grid", "obs_t_range", "bc_t_range", "steps"]
METHOD = ["variant", "w_data", "w_ic", "w_bc", "w_pde", "nu_m", "colloc_t_range"]


def load_rows():
    metrics = {r: pd.read_csv(C.paths.run_dir(C.paths.BASELINE, r) / "metrics.csv").set_index("id")
               for r in {m["run"] for m in C.registry()}}
    out = []
    for r in C.registry():
        cfg = json.loads((C.case_path(r) / "config.json").read_text())["cfg"]
        d, m = cfg["data"], metrics[r["run"]].loc[r["id"]]
        out.append({**{k: r[k] for k in ("run", "id", "seed", "variant", "w_data", "w_ic", "w_bc", "w_pde", "nu_m",
                                         "ic", "n_obs", "sigma", "grid", "steps")},
                    **{k: str(d[k]) for k in ("obs_t_range", "bc_t_range", "colloc_t_range")},
                    "rmse": m["rmse"], "rmse_future": m["rmse_w1"] if str(d["obs_t_range"]) != "[0.0, 1.0]" else np.nan})
    df = pd.DataFrame(out)
    return df.drop_duplicates(SETTING + METHOD + ["seed"]).reset_index(drop=True)


def stats(df, metric):
    rows = []
    for setting, g in df.dropna(subset=[metric]).groupby(SETTING, sort=False):
        ref = g[(g.w_pde == 0) & (g.w_data == 1) & (g.w_ic == 1) & (g.w_bc == 1)].set_index("seed")[metric]
        for method, h in g.groupby(METHOD, sort=False):
            v = h.set_index("seed")[metric].sort_index()
            row = {**dict(zip(SETTING, setting)), **dict(zip(METHOD, method)), "metric": metric, "n_seeds": len(v),
                   "mean": v.mean(), "std": v.std(ddof=1) if len(v) > 1 else np.nan, "median": v.median(),
                   "min": v.min(), "max": v.max(), "values_by_seed": ";".join(f"{s}:{x:.8g}" for s, x in v.items())}
            both = v.index.intersection(ref.index)
            if len(both):
                d, q = ref[both] - v[both], ref[both] / v[both]
                row.update(n_pairs=len(both), ratio_of_means=ref[both].mean() / v[both].mean(), mean_of_ratios=q.mean(),
                           geometric_mean_ratio=float(np.exp(np.log(q).mean())), seeds_better_than_mlp=int((d > 0).sum()),
                           d_by_seed=";".join(f"{s}:{x:.8g}" for s, x in d.items()),
                           q_by_seed=";".join(f"{s}:{x:.6g}" for s, x in q.items()),
                           log_q_by_seed=";".join(f"{s}:{x:.6g}" for s, x in np.log(q).items()))
            rows.append(row)
    return pd.DataFrame(rows)


def figures(df):
    plt = C.pyplot()
    full = df[(df.ic == "A") & (df.grid == "") & (df.obs_t_range == "[0.0, 1.0]") & (df.steps == 20000)
              & (df.colloc_t_range == "[0.0, 1.0]") & (df.w_data == 1) & (df.w_ic == 1) & (df.w_bc == 1)
              & (df.nu_m == 0.05)]
    ref = full[full.w_pde == 0].set_index(["n_obs", "sigma", "seed"]).rmse
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.5))
    one = full[full.w_pde == 1]
    for sigma, mark, color in ((0.0, "o", "#1f4e9c"), (0.05, "s", "#d95f02")):
        h = one[one.sigma == sigma].set_index(["n_obs", "sigma", "seed"])
        q = (ref.reindex(h.index) / h.rmse).reset_index(name="q")
        axs[0].scatter(q.n_obs * (1.0 + 0.04 * (sigma > 0)), q.q, marker=mark, color=color, label=f"sigma={sigma:g}")
    axs[0].set_xscale("log"); axs[0].set_xlabel("N"); axs[0].set_title("lambda = 1, every seed")
    for (n, sigma), color in (((20, 0.05), "#1f4e9c"), ((200, 0.0), "#2ca02c")):
        h = full[(full.n_obs == n) & (full.sigma == sigma) & (full.w_pde > 0)].set_index(["n_obs", "sigma", "seed"])
        q = (ref.reindex(h.index) / h.rmse).to_frame("q").assign(lam=h.w_pde).reset_index()
        for seed, g in q.groupby("seed"):
            g = g.sort_values("lam")
            axs[1].plot(g.lam, g.q, marker="o", lw=1, color=color, label=f"N={n}, sigma={sigma:g}" if seed == 42 else None)
    axs[1].set_xscale("log"); axs[1].set_xlabel("lambda"); axs[1].set_title("lambda sweep, every seed")
    for ax in axs:
        ax.axhline(1, color="gray", lw=0.8); ax.set_yscale("log"); ax.legend(fontsize=7)
    axs[0].set_ylabel("RMSE MLP / RMSE PINN (> 1: PINN better)")
    C.save_fig(fig, "G21_paired_seed_comparisons")


def main():
    df = load_rows()
    out = pd.concat([stats(df, "rmse"), stats(df, "rmse_future")], ignore_index=True)
    C.save_table(out, "paired_statistics.csv")
    figures(df)
    p = out[(out.metric == "rmse") & (out.variant == "pinn") & (out.w_pde == 1) & (out.nu_m == 0.05)
            & (out.ic == "A") & (out.grid == "") & (out.steps == 20000) & (out.obs_t_range == "[0.0, 1.0]")]
    print(len(df), "unique (setting, method, seed);", len(out), "rows")
    print(p[["n_obs", "sigma", "n_pairs", "mean", "ratio_of_means", "geometric_mean_ratio", "seeds_better_than_mlp",
             "q_by_seed"]].sort_values(["sigma", "n_obs"]).to_string(index=False))
    f = out[(out.metric == "rmse_future")]
    print(f[["bc_t_range", "colloc_t_range", "w_pde", "mean", "geometric_mean_ratio", "seeds_better_than_mlp"]].to_string(index=False))


if __name__ == "__main__":
    main()
