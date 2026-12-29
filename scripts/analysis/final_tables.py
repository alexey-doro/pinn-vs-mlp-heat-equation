"""Step-3 summary tables: all_models_metrics.csv (one row per model, with identifiers) and
training_cost_summary.csv (recorded training times; I6, a controlled sequential timing, was not run)."""
import json

import numpy as np
import pandas as pd

import common as C

T = C.paths.TABLES


def identifiers(rec):
    rows = []
    for r in rec[["run", "id"]].to_dict("records"):
        case = json.loads((C.case_path(r) / "config.json").read_text())
        cfg, tr = case["cfg"], case["cfg"]["train"]
        s2 = cfg.get("suite", {}).get("s2", {})
        rows.append({**r, "series": "stage2" if C.is_s2(r) else "series1", "profile": cfg["problem"]["ic"],
                     "architecture": f"2-{'x'.join([str(cfg['model']['width'])] * cfg['model']['hidden_layers'])}-1 "
                                     f"{cfg['model']['activation']}",
                     "constraint_type": s2.get("ansatz", "none"), "optimizer": s2.get("continue_opt") or "adam",
                     "precision": "float64" if s2.get("continue_opt") else tr["dtype"], "device": "cpu",
                     "N_IC": cfg["data"]["n_ic"], "N_BC": cfg["data"]["n_bc"], "N_collocation": cfg["data"]["n_colloc"],
                     "nu_true": cfg["problem"]["nu"], "lr_schedule": tr["lr_schedule"],
                     "checkpoint": "early_stopped" if r["id"].endswith(C.ES) else "final"})
    return pd.DataFrame(rows)


def cost(rec):
    d = rec[(rec.state == "final") & rec.train_time_s.notna()].copy()
    d["family"] = np.select([d.w_pde == 0, d.ansatz.fillna("none") != "none"], ["MLP", "PINN hard ansatz"], "PINN")
    d["optimizer"] = d.continue_opt.fillna("").replace("", "adam")
    d["steps"] = (d.steps / 100).round().astype(int) * 100            # L-BFGS stops a few calls past 2000
    g = d.groupby(["run", "family", "optimizer", "steps"], as_index=False)
    out = g.agg(n_models=("train_time_s", "size"), train_time_mean_s=("train_time_s", "mean"),
                train_time_min_s=("train_time_s", "min"), train_time_max_s=("train_time_s", "max"),
                train_time_total_s=("train_time_s", "sum"), rmse_median=("rmse", "median"),
                res_rms_median=("res_rms", "median"))
    return out.assign(timing="recorded with 7 parallel workers, 1 torch thread each; not controlled")


def main():
    rec = pd.read_csv(T / "gate2_model_records.csv", low_memory=False)
    full = rec.merge(identifiers(rec), on=["run", "id"])
    C.save_table(full, "all_models_metrics.csv")
    C.save_table(cost(rec), "training_cost_summary.csv")
    print(len(full), "rows in all_models_metrics")


if __name__ == "__main__":
    main()
