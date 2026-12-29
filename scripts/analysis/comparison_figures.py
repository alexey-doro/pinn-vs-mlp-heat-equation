"""Figures G01, G03-G06 from the saved Gate-2 tables. Points are single seeds, horizontal ticks are seed means."""
import numpy as np
import pandas as pd

import common as C

T = C.paths.TABLES
MLP, PINN, PHYS = C.STYLE["MLP"], C.STYLE["PINN"], C.STYLE["physics_only"]
REGIME = {"R1": "R1: N = 20, sigma = 0.05", "R2": "R2: N = 200, sigma = 0"}


def read(name):
    return pd.read_csv(T / name)


def dots(ax, x, values, color, marker="o", label=None, filled=True):
    """Seeds as points, their mean as a horizontal tick."""
    v = np.asarray(values, float)
    ax.plot(np.full(v.size, x), v, marker, ms=4, color=color, mfc=color if filled else "none", ls="none", label=label)
    ax.plot([x - 0.12, x + 0.12], [v.mean()] * 2, color=color, lw=1.5)


def categories(ax, names, rotation=35):
    ax.set_xticks(range(len(names)), names, rotation=rotation, ha="right", fontsize=7)
    ax.set_yscale("log")
    ax.grid(axis="y", lw=0.3, alpha=0.5)


def legend_once(ax, **kw):
    h, l = ax.get_legend_handles_labels()
    u = dict(zip(l, h))
    ax.legend(u.values(), u.keys(), **kw)


def g01(plt):
    t = read("optimizer_comparison.csv")
    lams = [1, 10, 100, 1000, 10000]
    order = {r: [f"{r}_mlp"] + [f"{r}_pinn_l{v}" for v in lams] for r in ("R1", "R2")}
    order["A, no data"] = ["A_nodata_physics_only", "A_nodata_pde_only"]
    names = {r: ["MLP"] + [f"PINN {v}" for v in lams] for r in ("R1", "R2")}
    names["A, no data"] = ["physics_only", "pde_only"]
    opts = [("adam_original", "Adam, 20000 steps (original)", "#555555", "o"),
            ("adam_continued", "+ Adam, 2000 gradient evaluations", "#1f78b4", "s"),
            ("lbfgs_scaled", "+ L-BFGS, 2000 closure calls (loss scale 1e6)", "#e31a1c", "^")]
    fig, axs = plt.subplots(2, 3, figsize=(12, 6.2), gridspec_kw={"width_ratios": [6, 6, 2.6]})
    for row, (col, label) in enumerate((("rmse", "test RMSE"), ("final_loss", "training loss (own objective)"))):
        for ax, reg in zip(axs[row], order):
            for i, case in enumerate(order[reg]):
                for k, (opt, lab, color, mark) in enumerate(opts):
                    v = t[(t.case == case) & (t.optimizer == opt)][col]
                    dots(ax, i + 0.24 * (k - 1), v, color, mark, lab)
            categories(ax, names[reg])
            if row == 0:
                ax.set_title(REGIME.get(reg, reg))
        axs[row, 0].set_ylabel(label)
    h, l = axs[0, 0].get_legend_handles_labels()
    u = dict(zip(l, h))
    fig.legend(u.values(), u.keys(), loc="lower center", ncol=3, fontsize=8, bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout()
    C.save_fig(fig, "G01_optimizer_comparison")


def g03(plt):
    t = read("hard_constraints_comparison.csv")
    cfgs = [("MLP", "mlp", 0), ("PINN 1", "pinn", 1), ("PINN 100", "pinn", 100), ("PINN 1000", "pinn", 1000)]
    styles = {"soft": ("soft", "o", False), "hard_ic": ("hard IC only", "v", True),
              "hard_bc": ("hard BC only", "^", True), "hard_ic_bc": ("hard IC + BC", "s", True)}
    groups = {"R1": [(n, "R1", m, l) for n, m, l in cfgs], "R2": [(n, "R2", m, l) for n, m, l in cfgs],
              "no data / profile B": [("physics_only", "A_nodata", "physics_only", 1), ("PINN, B", "B_n20", "pinn", 1)]}
    floor = 1e-9                                             # exact zero cannot be drawn on a log axis
    fig, axs = plt.subplots(3, 3, figsize=(11, 8), sharey="row", gridspec_kw={"width_ratios": [4, 4, 2.4]})
    rows = [("rmse", "test RMSE"), ("ic_rmse", "IC RMSE"), ("bc_rmse", "BC RMSE")]
    for r, (col, label) in enumerate(rows):
        for ax, (gname, items) in zip(axs[r], groups.items()):
            for i, (_, reg, model, lam) in enumerate(items):
                sub = t[(t.regime == reg) & (t.model == model) & ((t.w_pde == lam) | (model == "physics_only"))]
                present = [k for k in styles if (sub.constraint == k).any()]
                for j, k in enumerate(present):
                    lab, mark, filled = styles[k]
                    color = {"mlp": MLP, "pinn": PINN, "physics_only": PHYS}[model]
                    v = np.maximum(sub[sub.constraint == k][col], floor)
                    dots(ax, i + 0.2 * (j - (len(present) - 1) / 2), v, color, mark, lab, filled)
            categories(ax, [n for n, *_ in items])
            if r == 0:
                ax.set_title(REGIME.get(gname, gname))
        axs[r, 0].set_ylabel(label)
    handles = [plt.Line2D([], [], marker=m, ls="none", color="black", mfc="black" if f else "none", label=l)
               for l, m, f in styles.values()]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=8, bbox_to_anchor=(0.5, -0.02))
    fig.text(0.99, -0.02, "values below 1e-9 (exact zero) are drawn at 1e-9", ha="right", fontsize=6)
    fig.tight_layout()
    C.save_fig(fig, "G03_hard_constraints")


def g04(plt):
    t, sel = read("regularized_baselines.csv"), read("baseline_selected_models.csv")
    coefs = [0.0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2]
    fig, axs = plt.subplots(2, 3, figsize=(12, 6.4), gridspec_kw={"width_ratios": [4, 4, 3.6]}, sharey="row")
    for row, reg in enumerate(("R1", "R2")):
        for ax, kind in zip(axs[row][:2], ("l2", "adamw")):
            for model, color in (("MLP", MLP), ("PINN", PINN)):
                s = t[(t.regime == reg) & (t.model == model) & t.reg_type.isin([kind, "none"])].sort_values("reg_weight")
                x = np.array([coefs.index(v) for v in s.reg_weight])
                ax.plot(x, s.rmse, "o-", color=color, lw=1, ms=4, label=f"{model}, final (mean of 3 seeds)")
                ax.plot(x, s.es_rmse, "s--", color=color, lw=1, ms=4, mfc="none", label=f"{model}, early-stopped")
                for flag, col in ((f"best_{kind}_final", "rmse"), (f"best_{kind}_es", "es_rmse")):
                    m = s[s[flag]]
                    ax.plot([coefs.index(v) for v in m.reg_weight], m[col], "*", ms=12, color=color, mec="black",
                            mew=0.5, label="selected by validation (PV)")
            ax.set_xticks(range(len(coefs)), ["0"] + [f"{v:.0e}" for v in coefs[1:]], fontsize=7)
            ax.set_yscale("log")
            ax.set_title(f"{REGIME[reg]}: {'explicit L2' if kind == 'l2' else 'AdamW decay'}", fontsize=8)
            ax.set_xlabel("coefficient (diagnostic sweep)")
        roles = [("original", "original"), ("regularized_final", "regularized\n(final)"),
                 ("strengthened_es", "selected\nearly stop")]
        ax = axs[row][2]
        for i, (role, _) in enumerate(roles):
            for k, (model, color) in enumerate((("MLP", MLP), ("PINN", PINN))):
                v = sel[(sel.regime == reg) & (sel.role == role) & (sel.model == model)].rmse
                dots(ax, i + 0.3 * (k - 0.5), v, color, label=model)
        categories(ax, [n for _, n in roles], rotation=0)
        ax.set_title(f"{REGIME[reg]}: PV-selected models, seeds", fontsize=8)
        axs[row, 0].set_ylabel("test RMSE")
    h, l = axs[0, 0].get_legend_handles_labels()
    u = dict(zip(l, h))
    fig.legend(u.values(), u.keys(), loc="lower center", ncol=5, fontsize=7, bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout()
    C.save_fig(fig, "G04_regularized_baselines")


def g05(plt):
    t, sep = read("all_checkpoints_metrics.csv"), read("checkpoints_vs_separate_schedules.csv")
    style = {"mlp": ("MLP", MLP, "-"), "regularized_mlp": ("MLP + L2 1e-3", MLP, "--"),
             "pinn_l1": ("PINN 1", PINN, "-"), "pinn_l100": ("PINN 100", "#6a3d9a", "-"),
             "pinn_l1000": ("PINN 1000", "#56b4e9", "-"), "physics_only": ("physics_only", PHYS, "-")}
    cols = [("rmse", "test RMSE"), ("train_loss", "training loss (own objective)"),
            ("pv_mse", "validation MSE (PV)"), ("res_rms", "residual RMS")]
    fig, axs = plt.subplots(len(cols), 2, figsize=(9, 10.5), sharex=True, sharey="row")
    for c, reg in enumerate(("R1", "R2")):
        for r, (col, label) in enumerate(cols):
            ax = axs[r, c]
            for v, (lab, color, ls) in style.items():
                s = t[(t.regime == reg) & (t.variant == v)]
                if s.empty:
                    continue
                ax.plot(s.step, s[col], ".", ms=3, color=color, alpha=0.6)
                ax.plot(s.groupby("step")[col].mean(), ls, color=color, lw=1.3, label=lab)
                if col == "rmse" and reg == "R1" and v in ("mlp", "pinn_l1", "physics_only"):
                    o = sep[sep.variant == v]
                    ax.plot(o.step, o.rmse_own_schedule, "x", color=color, ms=6, label=f"{lab}: own schedule")
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.grid(lw=0.3, alpha=0.5)
            if c == 0:
                ax.set_ylabel(label)
        axs[0, c].set_title(REGIME[reg])
        axs[-1, c].set_xlabel("Adam step (one 40000-step cosine schedule)")
    axs[0, 0].legend(fontsize=6, ncol=2)
    fig.tight_layout()
    C.save_fig(fig, "G05_checkpoints")


def g06(plt):
    t = read("loss_weight_sweep.csv")
    order = ["baseline", "data_low", "data_high", "ic_low", "ic_high", "bc_low", "bc_high", "strong_conditions",
             "strong_physics", "compensated_physics", "scaling_control", "ic_only_compensated", "bc_only_compensated"]
    names = []
    for c in order:
        w = t[t.config == c].iloc[0]
        names.append(f"{c} ({w.w_data:g},{w.w_ic:g},{w.w_bc:g},{w.w_pde:g})")
    cols = [("rmse", "test RMSE"), ("ic_rmse", "IC RMSE"), ("bc_rmse", "BC RMSE"), ("res_rms", "residual RMS")]
    fig, axs = plt.subplots(len(cols), 1, figsize=(9, 10), sharex=True)
    for ax, (col, label) in zip(axs, cols):
        for i, c in enumerate(order):
            for k, (reg, mark, filled) in enumerate((("R1", "o", True), ("R2", "s", False))):
                v = t[(t.config == c) & (t.regime == reg)][col]
                dots(ax, i + 0.3 * (k - 0.5), v, PINN if reg == "R1" else "#e31a1c", mark, REGIME[reg], filled)
        categories(ax, names)
        ax.set_ylabel(label)
    legend_once(axs[0], fontsize=7)
    axs[0].set_title("PINN loss weights (data, IC, BC, PDE); diagnostic sweep on test error, not model selection",
                     fontsize=9)
    fig.tight_layout()
    C.save_fig(fig, "G06_loss_weights")


def main():
    plt = C.pyplot()
    for f in (g01, g03, g04, g05, g06):
        f(plt)


if __name__ == "__main__":
    main()
