"""I19, final point: gradients of the loss components of the saved models. No training.

Diagnostic set = the training points of the model. Gradients in float64 of the float32-trained weights.
g_j = raw gradient, G_j = w_j g_j, G_r = G_pde, G_other = G_data + G_ic + G_bc. A cosine with a zero vector is NA.
Past gradient cosines cannot be rebuilt (no checkpoints); only the norm history of the E3 logs exists.
"""
import itertools

import numpy as np
import pandas as pd
import torch

import common as C
from heatpinn import train

NAMES = ["data", "ic", "bc", "pde"]


def cosine(a, b):
    na, nb = float(a.norm()), float(b.norm())
    return float(a @ b) / (na * nb) if na > 0 and nb > 0 else np.nan


def diagnostics(model, D, tr, nu):
    """Norms and cosines; a component whose point set is not used (w_data = 0) is NA."""
    params = list(model.parameters())
    terms = train.loss_terms(model, D, tr, nu, True)
    g = {k: train._grad_vec(terms[k], params) for k in NAMES if terms[k] is not None}
    w = {k: tr[f"w_{k}"] for k in NAMES}
    G = {k: w[k] * g[k] for k in g}
    zero = torch.zeros_like(g["ic"])
    G_r, G_other = G["pde"], sum((G[k] for k in ("data", "ic", "bc") if k in G), zero)
    total = G_r + G_other
    nr, no = float(G_r.norm()), float(G_other.norm())
    parts = sum(float(v.norm()) for v in G.values())
    out = {f"L_{k}": float(terms[k].detach()) if terms[k] is not None else np.nan for k in NAMES}
    out.update({f"gn_{k}": float(g[k].norm()) if k in g else np.nan for k in NAMES})
    out.update({f"Gn_{k}": float(G[k].norm()) if k in G else np.nan for k in NAMES})
    out.update(Gn_other=no, Gn_total=float(total.norm()), ratio_r_to_other=nr / no if no > 0 else np.nan,
               cos_r_other=cosine(G_r, G_other),
               total_over_sum_of_parts=float(total.norm()) / parts if parts > 0 else np.nan)
    for a, b in itertools.combinations(NAMES, 2):
        out[f"cos_{a}_{b}"] = cosine(g[a], g[b]) if a in g and b in g else np.nan
    return out


def one_model(row):
    model, case = C.load(row)
    tr = case["cfg"]["train"]
    D = train._tensors(C.points(row), torch.float64)
    return {**C.keys(row), "w_data": tr["w_data"], "w_ic": tr["w_ic"], "w_bc": tr["w_bc"], "ic": row["ic"],
            "steps": row["steps"], "unique": not row["duplicate_of"],
            **diagnostics(model, D, tr, train.nu_model(case["cfg"]))}


def figures(df):
    plt = C.pyplot()
    e3 = df[df.run.isin(["run_005", "run_008", "run_009"]) & df.block.str.match(r"E3[ab]_")]
    regs = (("R1", e3[e3.n_obs == 20]), ("R2", e3[e3.n_obs == 200]))

    fig, axs = plt.subplots(2, 4, figsize=(13, 5.5), sharex=True)
    for row, (reg, d) in zip(axs, regs):
        lams = [0.0, 1.0, 100.0, 10000.0]
        for lam, color in zip(lams, ("#d95f02", "#1f4e9c", "#7b3294", "black")):
            r = d[(d.w_pde == lam) & (d.seed == 42)].iloc[0]
            log = pd.read_csv(C.paths.run_dir(C.paths.BASELINE, r.run) / "cases" / r.id / "log.csv")
            for ax, col in zip(row, ("L_data", "L_IC", "L_BC", "L_PDE")):
                ax.plot(log.step, log[col], lw=1, color=color, label=f"lambda={lam:g}")
                ax.set_yscale("log"); ax.set_title(f"{reg} {col} (seed 42)")
        for ax in row:
            ax.set_xlabel("step")
    axs[0, 0].legend(fontsize=7); fig.tight_layout()
    C.save_fig(fig, "G07_loss_components")

    fig, axs = plt.subplots(2, 4, figsize=(14, 6))
    for row, (reg, d) in zip(axs, regs):
        m = d.groupby("w_pde").median(numeric_only=True)
        for col, lab in (("Gn_data", "data"), ("Gn_ic", "IC"), ("Gn_bc", "BC"), ("Gn_pde", "PDE"), ("Gn_total", "total")):
            row[0].plot(m.index, m[col], marker="o", lw=1, label=lab)
        pos = m[m.index > 0]                                    # undefined without the PDE term
        row[1].plot(pos.index, pos.ratio_r_to_other, marker="o", color="black")
        row[2].plot(pos.index, pos.cos_r_other, marker="o", color="black"); row[2].set_ylim(-1.05, 1.05)
        for ax, title in zip(row, ("weighted gradient norms", "|G_r| / |G_other|", "cos(G_r, G_other)")):
            ax.set_xlabel("lambda"); ax.set_title(f"{reg}: {title}")
        row[0].set_xscale("symlog", linthresh=0.01); row[1].set_xscale("log"); row[2].set_xscale("log")
        row[0].set_yscale("log")
        for lam, color in zip((1.0, 1000.0), ("#1f4e9c", "black")):        # history of the norm ratio from the logs
            r = d[(d.w_pde == lam) & (d.seed == 42)].iloc[0]
            log = pd.read_csv(C.paths.run_dir(C.paths.BASELINE, r.run) / "cases" / r.id / "log.csv")
            row[3].plot(log.step, log.gn_ratio, lw=0.8, color=color, label=f"lambda={lam:g}")
        row[3].set_yscale("log"); row[3].set_xlabel("step"); row[3].set_title(f"{reg}: norm ratio during training")
    axs[0, 0].legend(fontsize=7); axs[0, 3].legend(fontsize=7); fig.tight_layout()
    C.save_fig(fig, "G08_gradient_norms_cosines")


def main():
    df = pd.DataFrame(C.pmap(one_model, C.registry()))
    C.save_table(df, "gradient_diagnostics.csv")
    figures(df)
    e3 = df[df.run.isin(["run_005", "run_008", "run_009"]) & df.block.str.match(r"E3[ab]_")]
    cols = ["ratio_r_to_other", "cos_r_other", "total_over_sum_of_parts", "Gn_total", "cos_data_ic"]
    print(len(df), "models")
    print(e3.groupby(["n_obs", "w_pde"])[cols].median().to_string(float_format=lambda v: f"{v:.3g}"))


if __name__ == "__main__":
    main()
