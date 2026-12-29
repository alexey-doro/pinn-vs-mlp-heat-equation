"""I3: regularized_baselines.csv and the coefficient selection. Selection uses PV only; test columns are reported,
never used to choose. Usage: python -B scripts/analysis/table_checkpoints_regularized.py [run folder]"""
import sys

import pandas as pd

import common

run = common.paths.resolve_run(sys.argv[1] if len(sys.argv) > 1 else "stage2/results/run_003")
m = pd.read_csv(run / "metrics.csv")
m["model"] = m["w_pde"].map(lambda w: "PINN" if w > 0 else "MLP")
keys = ["regime", "model", "reg_type", "reg_weight"]
values = ["pv_mse_final", "es_pv_mse", "es_step", "rmse", "pt_rmse", "es_rmse", "es_pt_rmse", "oracle_rmse"]
t = m.groupby(keys)[values].mean()
t["n_seeds"] = m.groupby(keys).size()
t["es_triggered"] = m.groupby(keys)["es_triggered"].sum()
t = t.reset_index()
# selected_*: smallest mean PV loss per regime and model; the grid includes the unregularised case
t["selected_final"] = t.index.isin(t.groupby(["regime", "model"])["pv_mse_final"].idxmin())
t["selected_es"] = t.index.isin(t.groupby(["regime", "model"])["es_pv_mse"].idxmin())
for kind in ("l2", "adamw"):
    sub = t[t.reg_type.isin([kind, "none"])]
    t[f"best_{kind}_final"] = t.index.isin(sub.groupby(["regime", "model"])["pv_mse_final"].idxmin())
    t[f"best_{kind}_es"] = t.index.isin(sub.groupby(["regime", "model"])["es_pv_mse"].idxmin())
common.save_table(t, "regularized_baselines.csv")

if __name__ == "__main__":
    fmt = lambda v: f"{v:.3g}"
    cols = ["regime", "model", "reg_type", "reg_weight", "pv_mse_final", "rmse", "es_pv_mse", "es_rmse", "es_step",
            "oracle_rmse"]
    for name, mask in (("unregularised", t.reg_type == "none"), ("selected, final model", t.selected_final),
                       ("selected, early-stopped", t.selected_es)):
        print(f"\n## {name}")
        print(t[mask][cols].to_string(index=False, float_format=fmt))
    ref = m[m.reg_type == "none"]
    old = pd.concat(pd.read_csv(common.paths.run_dir(common.paths.BASELINE, r) / "metrics.csv") for r in ("run_004",))
    j = ref.merge(old, on=["seed", "n_obs", "sigma", "w_pde"], suffixes=("", "_s1"))
    print("\nunregularised = series 1 (rmse):", len(j), bool((j.rmse == j.rmse_s1).all()))
    print("loss spikes:", int(m.last_on_spike.sum()), list(m[m.last_on_spike].id))
