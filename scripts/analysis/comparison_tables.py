"""Gate-2 tables. Reads saved results and post-processing tables only; no training.

gate2_model_records.csv joins, per model, the run metrics with the bound, energy, amplitude and final-gradient
tables (series 1 from the Gate-1 tables, series 2 from the new_* tables). The other tables are selections of it.
"""
import numpy as np
import pandas as pd

import common as C

T = C.paths.TABLES
S2 = C.paths.EXTENSIONS
KEY = ["run", "id"]
METRICS = ["rmse", "pt_rmse", "es_rmse", "ic_rmse", "bc_rmse", "ic_max_err", "bc_max_err", "res_rms", "final_loss",
           "final_L_data", "final_L_IC", "final_L_BC", "final_L_PDE", "final_val_mse", "train_time_s", "validation_s",
           "diagnostic_s", "loss_evals", "grad_evals", "closure_calls", "stop_reason", "lbfgs_history_len"]


def read(name):
    return pd.read_csv(T / name)


def bound_cols(df):
    w = df.pivot_table(index=KEY, columns="bound", values=["B_T", "max_ratio", "violated"], aggfunc="first")
    e = df.groupby(KEY).e_T.first()
    out = pd.DataFrame({"e_T": e, "B_original_T": w[("B_T", "original")], "B_lift_exp_T": w[("B_T", "lift_exp")],
                        "max_ratio_original": w[("max_ratio", "original")],
                        "violated_original": w[("violated", "original")],
                        "violated_lift_exp": w[("violated", "lift_exp")]})
    return out.reset_index()


def final_gradients():
    """Last diagnostic row of every series-2 case."""
    rows = []
    for run in C.S2_RUNS:
        for f in sorted((C.paths.run_dir(S2, run) / "cases").glob("*/diagnostics.csv")):
            d = pd.read_csv(f)
            last = d.iloc[-1]
            parts = last[["gn_w_data", "gn_w_ic", "gn_w_bc", "gn_w_pde", "gn_reg"]].astype(float).sum()
            rows.append({"run": f"s2_{run}", "id": f.parent.name, "cos_r_other": last.cos_pde_other,
                         "ratio_r_to_other": last.ratio_pde_other, "gn_total": last.gn_total,
                         "total_over_sum_of_parts": last.gn_total / parts if parts > 0 else np.nan,
                         "gradient_step": last.step})
    return pd.DataFrame(rows)


def records():
    base = pd.DataFrame(C.registry() + C.registry_s2())
    base = base[["run", "id", "block", "variant", "seed", "n_obs", "sigma", "w_pde", "nu_m", "ic", "steps"]]
    mets = []
    for run in base.run.unique():
        folder = C.paths.run_dir(S2, run[3:]) if run.startswith("s2_") else C.paths.run_dir(C.paths.BASELINE, run)
        m = pd.read_csv(folder / "metrics.csv")
        extra = [c for c in ["w_data", "w_ic", "w_bc", "regime", "ansatz", "reg_type", "reg_weight",
                             "continue_opt"] if c in m]
        final = m[["id"] + extra + [c for c in METRICS if c in m]].assign(run=run)
        mets.append(final)
        es_cols = {f"es_{c}": c for c in METRICS if f"es_{c}" in m}
        if es_cols:                                                  # metrics of the early-stopped weights
            es = m[["id"] + extra + list(es_cols)].rename(columns=es_cols).assign(run=run)
            mets.append(es.assign(id=es.id + C.ES))
    out = base.merge(pd.concat(mets, ignore_index=True), on=KEY, how="left")
    out["state"] = np.where(out.id.str.endswith(C.ES), "early_stopped", "final")

    bounds = bound_cols(pd.concat([read("e6_corrected_summary.csv"), read("new_e6_summary.csv")]))
    energy = pd.concat([read("energy_summary.csv"), read("new_energy_summary.csv")])
    energy = energy[KEY + ["monotone", "P_E", "int_R", "int_B", "growth_cause", "max_abs_E_minus_exact"]]
    traces = pd.concat([read("e6_boundary_traces_check.csv"), read("new_e6_boundary_traces.csv")])
    traces = traces[KEY + ["max_abs_g0", "max_abs_g1"]]
    amp = pd.concat([read("amplitude_projection.csv"), read("new_amplitude_projection.csv")])
    amp = amp[KEY + ["a_theta", "amplitude_fraction"]]
    ana = pd.concat([read("amplitude_analytical_prediction.csv"), read("new_amplitude_analytical_prediction.csv")])
    ana = ana[KEY + ["a_analytical", "rmse_analytical"]]
    two = pd.concat([read("two_parameter_model_results.csv"), read("new_amplitude_two_parameter.csv")])
    two = two[KEY + ["rmse_two_param", "network_to_two_param_loss"]]
    g1 = read("gradient_diagnostics.csv")
    g1 = g1.rename(columns={"Gn_total": "gn_total"})[KEY + ["cos_r_other", "ratio_r_to_other", "gn_total",
                                                            "total_over_sum_of_parts"]]
    grads = pd.concat([g1, final_gradients()])
    for t in (bounds, energy, traces, amp, ana, two, grads):
        out = out.merge(t.drop_duplicates(KEY), on=KEY, how="left")
    return out


def pick(rec, run, cid, **tags):
    r = rec[(rec.run == run) & (rec.id == cid)]
    if len(r) != 1:
        raise LookupError(f"{len(r)} records for {run} {cid}")
    return {**r.iloc[0].to_dict(), **tags}


def planned(task):
    p = pd.read_csv(C.paths.REGISTRY / "PLANNED_RUNS.csv")
    return p[p.tasks == task]


def loss_weight_sweep(rec):
    new = rec[rec.run == "s2_run_002"]
    rows = [{**r, "config": r["variant"], "reused": False} for r in new.to_dict("records")]
    for p in planned("I25").query("new_training == False").to_dict("records"):
        rows.append(pick(rec, p["reuse_run"], p["reuse_id"], config=p["config"], regime=p["regime"], reused=True))
    return pd.DataFrame(rows).sort_values(["regime", "config", "seed"])


def hard_constraints(rec):
    rows = []
    for r in rec[rec.run == "s2_run_004"].to_dict("records"):
        regime = {"B": "B_n20"}.get(r["block"].removeprefix("I2_"), r["block"].removeprefix("I2_"))
        rows.append({**r, "regime": regime, "constraint": r["ansatz"], "reused": False})
    for p in planned("I2").query("new_training == False").to_dict("records"):
        rows.append(pick(rec, p["reuse_run"], p["reuse_id"], regime=p["regime"], constraint="soft", reused=True))
    t = pd.DataFrame(rows)
    kind = np.where(t.w_pde == 0, "mlp", "pinn")
    t["model"] = np.where(t.regime == "A_nodata", "physics_only", kind)
    return t.sort_values(["regime", "model", "w_pde", "constraint", "seed"])


def selected_models(rec):
    """Original, regularized (L2, final) and strengthened (early-stopped, PV-selected) models per regime and seed."""
    sel = read("regularized_baselines.csv")
    i3 = rec[rec.run == "s2_run_003"]
    rows = []
    for regime in ("R1", "R2"):
        for model in ("MLP", "PINN"):
            s = sel[(sel.regime == regime) & (sel.model == model)]
            sub = i3[(i3.regime == regime) & ((i3.w_pde > 0) == (model == "PINN"))]
            choices = [("original", s[s.reg_type == "none"].iloc[0], "final"),
                       ("regularized_final", s[s.selected_final].iloc[0], "final"),
                       ("best_l2_final", s[s.best_l2_final].iloc[0], "final"),
                       ("strengthened_es", s[s.selected_es].iloc[0], "early_stopped")]
            for role, c, state in choices:
                m = sub[(sub.reg_type == c.reg_type) & np.isclose(sub.reg_weight, c.reg_weight) & (sub.state == state)]
                if len(m) != 3:
                    raise LookupError(f"{len(m)} models for {regime} {model} {role}")
                rows += [{**r, "role": role, "model": model} for r in m.to_dict("records")]
    return pd.DataFrame(rows).sort_values(["regime", "model", "role", "seed"])


def wrong_physics_vs_strengthened(rec, selected):
    """E7 claim: wrong-nu PINNs (series 1, run_013) against the original and the strengthened MLP, per seed."""
    w = rec[(rec.run == "run_013") & rec.block.isin(["E7_R1", "E7_R2"])].copy()
    w["regime"] = w.block.str.removeprefix("E7_")
    out = []
    for role in ("original", "regularized_final", "strengthened_es"):
        ref = selected[(selected.role == role) & (selected.model == "MLP")].set_index(["regime", "seed"]).rmse
        ratio = w.join(ref.rename("mlp_rmse"), on=["regime", "seed"])
        g = ratio.assign(better=ratio.rmse < ratio.mlp_rmse).groupby(["regime", "nu_m", "w_pde"])
        out.append(g.agg(pinn_rmse=("rmse", "mean"), mlp_rmse=("mlp_rmse", "mean"),
                         seeds_pinn_better=("better", "sum"), n_seeds=("better", "size")).reset_index()
                   .assign(mlp=role))
    return pd.concat(out, ignore_index=True)


def checkpoints_vs_separate(rec):
    """I21 checkpoints of one 40000-step schedule against series-1 runs with their own schedules (R1)."""
    ck = read("all_checkpoints_metrics.csv")
    ck = ck[(ck.regime == "R1") & ck.step.isin([5000, 20000, 40000])]
    names = {"mlp": ("mlp", 0.0), "pinn_l1": ("pinn", 1.0), "physics_only": ("physics_only", 1.0)}
    sep = pd.concat([rec[(rec.run == "run_007") & rec.block.eq("ES_R1")],
                     rec[(rec.run == "run_004") & (rec.n_obs == 20) & (rec.sigma == 0.05) & rec.block.eq("E2")],
                     rec[(rec.run == "run_005") & rec.block.eq("E3c_nodata")]])
    rows = []
    for name, (variant, lam) in names.items():
        a = ck[ck.variant == name]
        if a.empty:
            raise LookupError(f"no checkpoints for {name}: {sorted(ck.variant.unique())}")
        b = sep[(sep.variant == variant) & (sep.w_pde == lam)]
        for r in a.to_dict("records"):
            o = b[(b.seed == r["seed"]) & (b.steps == r["step"])]
            if len(o) != 1:
                raise LookupError(f"{len(o)} separate runs for {name} seed {r['seed']} step {r['step']}")
            rows.append({"variant": name, "seed": r["seed"], "step": r["step"], "rmse_checkpoint": r["rmse"],
                         "rmse_own_schedule": o.rmse.iloc[0], "res_rms_checkpoint": r["res_rms"],
                         "res_rms_own_schedule": o.res_rms.iloc[0], "own_schedule_run": o.run.iloc[0]})
    return pd.DataFrame(rows)


def gradient_dynamics():
    frames = []
    for run in C.S2_RUNS:
        m = pd.read_csv(C.paths.run_dir(S2, run) / "metrics.csv")
        keep = ["id", "block", "regime", "variant", "seed", "w_data", "w_ic", "w_bc", "w_pde", "ansatz", "reg_type",
                "reg_weight", "continue_opt"]
        for r in m[[c for c in keep if c in m]].to_dict("records"):
            f = C.paths.run_dir(S2, run) / "cases" / r["id"] / "diagnostics.csv"
            if f.exists():
                frames.append(pd.read_csv(f).assign(run=f"s2_{run}", **{k: v for k, v in r.items()}))
    return pd.concat(frames, ignore_index=True)


def main():
    rec = records()
    C.save_table(rec, "gate2_model_records.csv")
    C.save_table(loss_weight_sweep(rec), "loss_weight_sweep.csv")
    C.save_table(hard_constraints(rec), "hard_constraints_comparison.csv")
    sel = selected_models(rec)
    C.save_table(sel, "baseline_selected_models.csv")
    C.save_table(wrong_physics_vs_strengthened(rec, sel), "wrong_physics_vs_strengthened_mlp.csv")
    C.save_table(checkpoints_vs_separate(rec), "checkpoints_vs_separate_schedules.csv")
    C.save_table(gradient_dynamics(), "gradient_dynamics.csv")
    cost = rec[rec.run.str.startswith("s2_") & (rec.state == "final")]
    C.save_table(cost[["run", "id", "block", "variant", "seed", "steps", "train_time_s", "validation_s",
                       "diagnostic_s", "loss_evals", "grad_evals", "closure_calls", "stop_reason"]],
                 "training_cost_per_model.csv")
    missing = rec[rec.rmse.isna() | rec.B_lift_exp_T.isna() | rec.monotone.isna()]
    print(f"{len(rec)} records; without rmse/bound/energy: {len(missing)}")


if __name__ == "__main__":
    main()
