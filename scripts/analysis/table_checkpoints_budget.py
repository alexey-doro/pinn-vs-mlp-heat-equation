"""I21: all_checkpoints_metrics.csv of the 40000-step runs (stage2/results/run_007)."""
import pandas as pd

import common

run = common.paths.run_dir(common.paths.EXTENSIONS, "run_007")
m = pd.read_csv(run / "metrics.csv")
rows = []
for r in m.to_dict("records"):
    case = run / "cases" / r["id"]
    ck = pd.read_csv(case / "checkpoints.csv")
    log = pd.read_csv(case / "log.csv").set_index("step")
    val = pd.read_csv(case / "validation.csv").set_index("step")
    for c in ck.to_dict("records"):
        k = c["step"]
        rows.append({"regime": r["regime"], "variant": r["variant"], "seed": r["seed"], **c,
                     "train_loss": log["loss"].get(k), "lr": log["lr"].get(k), "pv_mse": val["pv_mse"].get(k)})
t = pd.DataFrame(rows)
common.save_table(t, "all_checkpoints_metrics.csv")

if __name__ == "__main__":
    for col in ("rmse", "train_loss"):
        print(f"\n## mean {col} over seeds")
        g = t.pivot_table(index=["regime", "variant"], columns="step", values=col)
        print(g.to_string(float_format=lambda v: f"{v:.1e}"))
    print("\nloss spikes:", list(m[m.last_on_spike].id))
