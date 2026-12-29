"""I11, I12, I13, I24: corrected error bounds for the saved models. No training.

e = u - u*, r = u_t - nu* u_xx, g0, g1 = e at x = 0, L, b = (1 - x/L) g0 + (x/L) g1 (boundary lifting).
w = e - b has zero boundary values and solves w_t - nu* w_xx = r - b_t, hence the lifted bounds.
"""
import numpy as np
import pandas as pd

import common as C

BOUNDS = ["original", "simple", "lift", "lift_exp"]


def lifting(x, L, g0, g1):
    s = x[:, None] / L
    return (1 - s) * g0[None, :] + s * g1[None, :]


def exp_convolution(f, t, alpha):
    """I(t) = int_{t[0]}^t exp(-alpha (t - s)) f(s) ds, trapezoidal rule on the product."""
    out = np.zeros_like(f)
    for k in range(1, f.size):
        d = t[k] - t[k - 1]
        q = np.exp(-alpha * d)
        out[k] = q * out[k - 1] + 0.5 * d * (q * f[k - 1] + f[k])
    return out


def error_fields(g, series):
    """e, r (nx, nt) and the boundary traces with their time derivatives."""
    ue, ue_t, _ = C.exact_fields(series, g["x"], g["t"])
    u_b = ue[[0, -1]]                                        # exact boundary values (zero up to round-off)
    ut_b = ue_t[[0, -1]]
    return {"e": g["u"] - ue, "r": g["u_t"] - series.nu * g["u_xx"],
            "g": g["u"][[0, -1]] - u_b, "g_t": g["u_t"][[0, -1]] - ut_b}


def bounds(g, series, rule="trapz", i0=0):
    """The four bounds on [t[i0], T], starting from the error at t[i0]. All norms are spatial L2(0, L)."""
    x, t = g["x"], g["t"][i0:]
    f = error_fields(g, series)
    e, r = f["e"][:, i0:], f["r"][:, i0:]
    L, wx = series.L, C.weights(x.size, x[1] - x[0], rule)
    norm = lambda a: np.sqrt(wx @ a ** 2)                     # same rule for every term, so triangle inequalities hold
    b = lifting(x, L, *f["g"][:, i0:])
    b_t = lifting(x, L, *f["g_t"][:, i0:])
    alpha = series.nu * np.pi ** 2 / L ** 2
    en, nb, nbt, nr, nf = norm(e), norm(b), norm(b_t), norm(r), norm(r - b_t)
    w0 = norm(e[:, :1] - b[:, :1])[0]
    B = {"original": en[0] + C.cumtrapz(nr, t)}
    B["simple"] = B["original"] + nb[0] + nb + C.cumtrapz(nbt, t)
    B["lift"] = w0 + C.cumtrapz(nf, t) + nb
    B["lift_exp"] = np.exp(-alpha * (t - t[0])) * w0 + exp_convolution(nf, t, alpha) + nb
    parts = {"initial": np.exp(-alpha * (t - t[0])) * w0, "residual_minus_bt": exp_convolution(nf, t, alpha),
             "residual": exp_convolution(nr, t, alpha), "b_t": exp_convolution(nbt, t, alpha), "boundary": nb}
    return {"t": t, "e": en, "B": B, "parts": parts, "g": f["g"][:, i0:], "g_t": f["g_t"][:, i0:]}


def tolerance(fine, coarse, name):
    o = C.OPT["bounds"]
    step = (fine["t"].size - 1) // (coarse["t"].size - 1)
    d = np.abs(fine["e"][::step] - coarse["e"]) + np.abs(fine["B"][name][::step] - coarse["B"][name])
    return o["tol_factor"] * d.max() + o["abs_floor"]


def violation_stats(res, name, tol):
    t, e, B = res["t"], res["e"], res["B"][name]
    diff = e - B
    ratio = np.where(B > C.OPT["bounds"]["ratio_floor"], e / np.maximum(B, C.OPT["bounds"]["ratio_floor"]), np.nan)
    corr = B[-1] - res["B"]["original"][-1]
    return {"bound": name, "e_T": e[-1], "B_T": B[-1], "max_excess": diff.max(), "max_positive_excess": max(diff.max(), 0.0),
            "t_max_excess": t[diff.argmax()], "max_ratio": np.nanmax(ratio), "median_ratio": np.nanmedian(ratio),
            "ratio_T": ratio[-1], "violation_fraction": float(np.mean(diff > tol)), "tol": tol,
            "violated": bool(np.any(diff > tol)), "correction_abs_T": corr,
            "correction_rel_T": corr / res["B"]["original"][-1]}


def one_model(row):
    model, case = C.load(row)
    series, T = C.series_of(case), case["cfg"]["problem"]["T"]
    levels, every = C.OPT["grid"]["levels"], C.OPT["bounds"]["store_every"]
    finest = C.grid_fields(model, series.L, T, levels[-1])
    res = {(n, rule): bounds(C.subsample(finest, n), series, rule) for n in levels for rule in ("trapz", "simpson")}
    fine, coarse = res[(levels[-1], "trapz")], res[(levels[-2], "trapz")]
    out = {"summary": [], "convergence": [], "series": None, "extrap": [], "extrap_series": None}
    for name in BOUNDS:
        out["summary"].append({**C.keys(row), **violation_stats(fine, name, tolerance(fine, coarse, name))})
    for (n, rule), a in res.items():
        out["convergence"].append({**C.keys(row), "grid": n, "rule": rule, "e_T": a["e"][-1],
                                   **{f"B_{b}_T": a["B"][b][-1] for b in BOUNDS},
                                   **{f"max_excess_{b}": float((a["e"] - a["B"][b]).max()) for b in BOUNDS}})
    g, gt, t = fine["g"], fine["g_t"], fine["t"]
    fd = np.gradient(g, t, axis=1)                            # independent check of the autograd traces' derivatives
    out["trace_check"] = {**C.keys(row), "max_abs_g0": np.abs(g[0]).max(), "max_abs_g1": np.abs(g[1]).max(),
                          "max_abs_g_t": np.abs(gt).max(), "max_fd_minus_autograd_g_t": np.abs(fd - gt)[:, 1:-1].max()}
    if row["in_e6"]:
        out["series"] = pd.DataFrame({**C.keys(row), "t": t[::every], "e_norm": fine["e"][::every],
                                      **{f"B_{b}": fine["B"][b][::every] for b in BOUNDS},
                                      "abs_g0": np.abs(g[0][::every]), "abs_g1": np.abs(g[1][::every])})
    if row["block"].startswith(("R1_", "R2_", "R3_")):        # E5 runs: extrapolation interval [t0, T]
        t0 = C.OPT["bounds"]["e5_t0"]
        ev = {}
        for n in levels[-2:]:
            sub = C.subsample(finest, n)
            i0 = int(np.flatnonzero(np.isclose(sub["t"], t0))[0])
            ev[n] = bounds(sub, series, "trapz", i0)
        a, b = ev[levels[-1]], ev[levels[-2]]
        for name in BOUNDS:
            st = violation_stats(a, name, tolerance(a, b, name))
            out["extrap"].append({**C.keys(row), "setting": "V1" if row["run"] == "run_006" else "V2", "t0": t0,
                                  "e_t0": a["e"][0], **st, **{f"exp_{k}_T": v[-1] for k, v in a["parts"].items()}})
        out["extrap_series"] = pd.DataFrame({**C.keys(row), "setting": "V1" if row["run"] == "run_006" else "V2",
                                             "t": a["t"][::every], "e_norm": a["e"][::every],
                                             **{f"B_{k}": a["B"][k][::every] for k in BOUNDS}})
    return out


def figures(summary, ts, conv, extrap_ts, violators):
    plt = C.pyplot()
    colors = {"original": "black", "simple": "#7b3294", "lift": "#008837", "lift_exp": "#ca0020"}

    def panel(ax, d, title):
        ax.plot(d.t, d.e_norm, color="#1f4e9c", lw=2, label=r"$\|e(t)\|$")
        for b in BOUNDS:
            ax.plot(d.t, d[f"B_{b}"], color=colors[b], lw=1, ls="--" if b == "original" else "-", label=f"B {b}")
        ax.set_yscale("log"); ax.set_xlabel("t"); ax.set_title(title, fontsize=8)

    def grid_of(rows, name, cols=4):
        n = len(rows)
        fig, axs = plt.subplots((n + cols - 1) // cols, cols, figsize=(3.4 * cols, 2.7 * ((n + cols - 1) // cols)),
                                squeeze=False)
        for ax in axs.ravel()[n:]:
            ax.axis("off")
        for ax, (title, d) in zip(axs.ravel(), rows):
            panel(ax, d, title)
        axs[0, 0].legend(fontsize=6)
        fig.tight_layout()
        C.save_fig(fig, name)

    pick = lambda run, cid: ts[(ts.run == run) & (ts.id == cid)]
    short = lambda r, c: f"{r} {c.split('__')[0]} {c.split('__')[1]} l={pick(r, c).w_pde.iloc[0]:g} s{pick(r, c).seed.iloc[0]}"
    base = [("run_004", f"E2__{v}__n020__sig0.05") for v in ("mlp__w_pde=0.0__seed42", "pinn__w_pde=1.0__seed42")]
    base += [("run_004", f"E2__{v}__n200__sig0.0") for v in ("mlp__w_pde=0.0__seed42", "pinn__w_pde=1.0__seed42")]
    grid_of([(short(r, c), pick(r, c)) for r, c in base], "G10_corrected_bounds", cols=2)
    grid_of([(short(r, c), pick(r, c)) for r, c in violators], "G11_original_e6_violations")

    fig, axs = plt.subplots(1, len(BOUNDS), figsize=(3.4 * len(BOUNDS), 2.8), sharey=True)
    ref = conv[(conv.rule == "trapz") & (conv.grid == conv.grid.max())].set_index(["run", "id"])
    for ax, b in zip(axs, BOUNDS):
        for rule, mark in (("trapz", "o"), ("simpson", "s")):
            d = conv[conv.rule == rule].set_index(["run", "id"])
            d = d[~((d.grid == d.grid.max()) & (rule == "trapz"))]
            rel = ((d[f"B_{b}_T"] - ref[f"B_{b}_T"]).abs() / ref[f"B_{b}_T"]).groupby(d.grid)
            ax.plot(rel.max().index, rel.max().values, marker=mark, label=f"{rule}, max over models")
            ax.plot(rel.median().index, rel.median().values, marker=mark, ls=":", label=f"{rule}, median")
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("grid nodes per axis"); ax.set_title(f"B {b} (T)")
    axs[0].set_ylabel("relative difference to 801 trapz"); axs[0].legend(fontsize=6)
    C.save_fig(fig, "G12_quadrature_convergence")

    d = extrap_ts[extrap_ts.seed == 42]
    rows = [(f"{s} {blk}", g) for (s, blk), g in d.groupby(["setting", "block"])]
    grid_of(rows, "G24_extrapolation_bounds", cols=3)


def main():
    rows = C.registry()
    res = C.pmap(one_model, rows)
    summary = pd.DataFrame([r for o in res for r in o["summary"]])
    conv = pd.DataFrame([r for o in res for r in o["convergence"]])
    ts = pd.concat([o["series"] for o in res if o["series"] is not None], ignore_index=True)
    extrap = pd.DataFrame([r for o in res for r in o["extrap"]])
    extrap_ts = pd.concat([o["extrap_series"] for o in res if o["extrap_series"] is not None], ignore_index=True)
    traces = pd.DataFrame([o["trace_check"] for o in res])

    old = pd.concat([pd.read_csv(p).assign(run=p.parts[-3]) for p in [f for d in C.paths.run_dirs(C.paths.BASELINE) for f in d.glob("e6/e6_summary.csv")]])
    viol = old[~old.bound_holds.astype(bool)]
    violators = list(zip(viol.run, viol.id))
    new_viol = summary[summary.violated & (summary.bound != "original")]
    wanted = set(violators) | set(zip(new_viol.run, new_viol.id)) \
        | set(zip(summary[summary.violated].run, summary[summary.violated].id))
    detailed = summary[[k in wanted for k in zip(summary.run, summary.id)]].copy()
    detailed["violated_in_series1"] = [k in set(violators) for k in zip(detailed.run, detailed.id)]
    detailed = detailed.merge(traces[["run", "id", "max_abs_g0", "max_abs_g1"]], on=["run", "id"])

    C.save_table(summary, "e6_corrected_summary.csv")
    C.save_table(ts, "e6_corrected_timeseries.csv")
    C.save_table(detailed, "e6_violations_detailed.csv")
    C.save_table(conv, "e6_quadrature_convergence.csv")
    C.save_table(traces, "e6_boundary_traces_check.csv")
    C.save_table(extrap, "extrapolation_bounds.csv")
    C.save_table(extrap_ts, "extrapolation_bounds_timeseries.csv")
    figures(summary, ts, conv, extrap_ts, violators)

    print(f"{len(rows)} models; violated counts by bound (all / E6 models):")
    for b in BOUNDS:
        s = summary[summary.bound == b]
        print(f"  {b}: {int(s.violated.sum())} / {int(s[s.in_e6].violated.sum())}, median B_T/e_T {np.median(s.B_T / s.e_T):.2f}")
    d = detailed[detailed.violated_in_series1]
    print(d.pivot_table(index=["run", "w_pde", "seed", "block"], columns="bound", values="max_ratio").round(3).to_string())


if __name__ == "__main__":
    main()
