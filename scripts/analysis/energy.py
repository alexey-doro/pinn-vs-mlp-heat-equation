"""I9, I10: energy balance E' = -D + R + B of the saved models. No training.

E = 1/2 int u^2, E' = int u u_t, D = nu* int u_x^2, R = int u r*, B = nu* [u u_x]_0^L, r* = u_t - nu* u_xx.
The identity is exact pointwise, so the defect E' + D - R - B measures quadrature error only.
"""
import numpy as np
import pandas as pd

import common as C

TERMS = ["E", "dE", "D", "R", "B"]


def balance(g, series):
    nu, x = series.nu, g["x"]
    wx = C.weights(x.size, x[1] - x[0])
    u, ux = g["u"], g["u_x"]
    r = g["u_t"] - nu * g["u_xx"]
    out = {"t": g["t"], "E": 0.5 * wx @ u ** 2, "dE": wx @ (u * g["u_t"]), "D": nu * (wx @ ux ** 2),
           "R": wx @ (u * r), "B": nu * (u[-1] * ux[-1] - u[0] * ux[0])}
    out["defect"] = out["dE"] + out["D"] - out["R"] - out["B"]
    return out


def one_model(row):
    model, case = C.load(row)
    series, T = C.series_of(case), case["cfg"]["problem"]["T"]
    levels, o = C.OPT["grid"]["levels"], C.OPT["energy"]
    finest = C.grid_fields(model, series.L, T, levels[-1])
    res = {n: balance(C.subsample(finest, n), series) for n in levels}
    a, b = res[levels[-1]], res[levels[-2]]
    step = (a["t"].size - 1) // (b["t"].size - 1)
    tol = o["tol_factor"] * np.abs(a["dE"][::step] - b["dE"]).max() + o["abs_floor"]
    ue, ue_t, ue_x = C.exact_fields(series, finest["x"], finest["t"])
    wx = C.weights(finest["x"].size, finest["x"][1] - finest["x"][0])
    E_ex, dE_ex, D_ex = 0.5 * wx @ ue ** 2, wx @ (ue * ue_t), series.nu * (wx @ ue_x ** 2)
    t, dE = a["t"], a["dE"]
    integ = lambda f: float(np.trapezoid(f, t))
    pos = dE > tol                                          # times of resolved energy growth
    over = lambda f: integ(np.where(pos, f, 0.0))
    R_up, B_up = over(a["R"]), over(a["B"])
    if not pos.any():
        cause = "none"
    else:                                                   # which source terms feed the growth
        cause = "R+B" if R_up > 0 and B_up > 0 else ("R" if R_up > 0 else "B" if B_up > 0 else "unresolved")
    summary = {**C.keys(row), "E0": a["E"][0], "E_T": a["E"][-1], "E_T_exact": E_ex[-1],
               "max_abs_E_minus_exact": np.abs(a["E"] - E_ex).max(), "P_E": integ(np.maximum(dE, 0.0)),
               "max_dE": dE.max(), "tol_dE": tol, "growth_fraction": float(pos.mean()), "monotone": bool(not pos.any()),
               "int_D": integ(a["D"]), "int_R": integ(a["R"]), "int_B": integ(a["B"]),
               "growth_int_dE": over(dE), "growth_int_minus_D": -over(a["D"]), "growth_int_R": R_up,
               "growth_int_B": B_up, "growth_cause": cause, "max_abs_defect": np.abs(a["defect"]).max()}
    conv = [{**C.keys(row), "grid": n, "max_abs_defect": np.abs(v["defect"]).max(), "E_T": v["E"][-1],
             "P_E": float(np.trapezoid(np.maximum(v["dE"], 0.0), v["t"]))} for n, v in res.items()]
    ts = None
    if row["in_e6"]:
        every = C.OPT["bounds"]["store_every"]
        ts = pd.DataFrame({**C.keys(row), "t": t[::every], **{k: a[k][::every] for k in TERMS + ["defect"]},
                           "E_exact": E_ex[::every], "dE_exact": dE_ex[::every], "D_exact": D_ex[::every]})
    return summary, conv, ts


def figures(summary, ts, conv):
    plt = C.pyplot()
    grow = summary[summary.in_e6 & ~summary.monotone].sort_values("P_E", ascending=False)
    pick = lambda r: ts[(ts.run == r.run) & (ts.id == r.id)]
    name = lambda r: f"{r.run} {r.block} {r.variant} l={r.w_pde:g} N={r.n_obs} s{r.seed}"

    shown = list(grow.head(4).itertuples())
    fig, axs = plt.subplots(len(shown), 4, figsize=(13, 2.5 * len(shown)), squeeze=False)
    for ax, r in zip(axs, shown):
        d = pick(r)
        ax[0].plot(d.t, d.E, color=C.STYLE["PINN" if r.w_pde > 0 else "MLP"], label="model")
        ax[0].plot(d.t, d.E_exact, "k--", label="exact"); ax[0].set_title(name(r), fontsize=8); ax[0].set_ylabel("E(t)")
        for y, lab, c in ((d.dE, "E'", "black"), (-d.D, "-D", "#1f77b4"), (d.R, "R", "#ca0020"), (d.B, "B", "#008837")):
            ax[1].plot(d.t, y, label=lab, color=c, lw=1)
        ax[1].axhline(0, color="gray", lw=0.5)
        ax[2].plot(d.t, d.defect, color="black", lw=1); ax[2].set_ylabel("balance defect")
        acc = np.r_[0, np.cumsum(0.5 * (np.maximum(d.dE, 0).values[1:] + np.maximum(d.dE, 0).values[:-1]) * np.diff(d.t))]
        ax[3].plot(d.t, acc, color="black"); ax[3].set_ylabel("accumulated growth")
        for a in ax:
            a.set_xlabel("t")
    axs[0, 0].legend(fontsize=7); axs[0, 1].legend(fontsize=7, ncol=4)
    fig.tight_layout()
    C.save_fig(fig, "G09_energy_balance")

    fig, ax = plt.subplots(figsize=(4.5, 3))
    g = conv.groupby("grid").max_abs_defect
    ax.loglog(g.max().index, g.max().values, "o-", label="max over models")
    ax.loglog(g.median().index, g.median().values, "s-", label="median")
    ax.set_xlabel("grid nodes per axis"); ax.set_ylabel("max |E' + D - R - B|"); ax.legend()
    C.save_fig(fig, "G09_energy_balance_convergence")


def main():
    res = C.pmap(one_model, C.registry())
    summary = pd.DataFrame([o[0] for o in res])
    conv = pd.DataFrame([r for o in res for r in o[1]])
    ts = pd.concat([o[2] for o in res if o[2] is not None], ignore_index=True)
    C.save_table(summary, "energy_summary.csv")
    C.save_table(conv, "energy_balance_convergence.csv")
    C.save_table(ts, "energy_timeseries.csv")
    figures(summary, ts, conv)
    print(conv.groupby("grid").max_abs_defect.max())
    g = summary[~summary.monotone]
    print(f"models with resolved energy growth: {len(g)} of {len(summary)} (E6: {int(g.in_e6.sum())})")
    print(g.groupby(["growth_cause", "variant"]).size())
    print(g[g.in_e6][["run", "block", "variant", "w_pde", "n_obs", "seed", "P_E", "growth_int_minus_D", "growth_int_R",
                      "growth_int_B", "growth_cause"]].to_string(index=False))


if __name__ == "__main__":
    main()
