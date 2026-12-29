"""I1: optimizer_comparison.csv from the Adam continuation (run_005) and the loss-scaled L-BFGS (run_006).
The unscaled L-BFGS results of run_005 are kept as a separate variant with their history length (S40)."""
import pandas as pd

import common

R = common.ROOT


def load(run):
    m = pd.read_csv(common.paths.run_dir(common.paths.EXTENSIONS, run) / "metrics.csv")
    m["case"] = m["block"].str.replace("I1_", "", n=1)
    return m


a, b = load("run_005"), load("run_006")
parents = {r: pd.read_csv(common.paths.resolve_run(r) / "metrics.csv").set_index("id") for r in a["parent_run"].unique()}
cols = ["rmse", "pt_rmse", "res_rms", "ic_rmse", "bc_rmse", "final_loss"]
rows = []
for name, m in (("adam_continued", a[a.continue_opt == "adam"]), ("lbfgs_unscaled", a[a.continue_opt == "lbfgs"]),
                ("lbfgs_scaled", b)):
    for r in m.to_dict("records"):
        rows.append({"case": r["case"], "seed": r["seed"], "optimizer": name, "grad_evals": r["grad_evals"],
                     "history_len": r["lbfgs_history_len"] if "lbfgs" in name else None,
                     "train_time_s": r["train_time_s"], "parent_run": r["parent_run"], "parent_id": r["parent_id"],
                     **{c: r[c] for c in cols}})
        if name == "lbfgs_scaled":                                    # the parent, once per case and seed
            p = parents[r["parent_run"]].loc[r["parent_id"]]
            rows.append({"case": r["case"], "seed": r["seed"], "optimizer": "adam_original", "parent_run": r["parent_run"],
                         "parent_id": r["parent_id"], **{c: p[c] for c in cols if c in p}})
t = pd.DataFrame(rows).sort_values(["case", "optimizer", "seed"])
common.save_table(t, "optimizer_comparison.csv")

if __name__ == "__main__":
    g = t.groupby(["case", "optimizer"])[["rmse", "final_loss"]].mean().unstack()
    print(g.to_string(float_format=lambda v: f"{v:.2e}"))
    s = t[t.optimizer == "lbfgs_scaled"]
    print("\nscaled L-BFGS history: min", int(s.history_len.min()), "max", int(s.history_len.max()),
          "| empty:", int((s.history_len == 0).sum()), "| evaluations min/max", s.grad_evals.min(), s.grad_evals.max())
    print(s[s.history_len < 50][["case", "seed", "history_len", "grad_evals"]].to_string(index=False))
    print(b.stop_reason.value_counts().to_dict())
