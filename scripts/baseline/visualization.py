"""Figures from saved results only. Part 1: F1-F6 and the point-set table P1-P8.

Usage:  python scripts/baseline/visualization.py --run 2 [--figs F1,F2,...] [--f1-both]
Figures go to <run folder>/figures/, cross-run figures to figures/baseline/summary/, as PNG (dpi 200) and PDF. Nothing here trains or uses test data
for selection; P5/P6 are used only to draw maps of the saved models.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

from heatpinn import config as cfgmod
from heatpinn import data
from heatpinn import exact
from heatpinn import experiments
from heatpinn import metrics
from heatpinn import paths
from heatpinn import pointstore

RESULTS = paths.BASELINE                                   # changed by --results-dir
# one colour/marker per model, identical in every figure
STYLE = {"MLP": dict(color="#d95f02", marker="s"), "PINN": dict(color="#1f4e9c", marker="o")}
C_OBS, C_COLL, C_IC, C_BC = "#1f77b4", "#2ca02c", "#ff7f0e", "#9467bd"
plt.rcParams.update({"font.size": 9, "axes.grid": False, "figure.dpi": 100})


def save(fig, figdir, name):
    if Path(figdir) == paths.BASELINE / "summary":          # cross-run figures live apart from their CSV tables
        figdir = paths.FIGURES / "baseline" / "summary"
        figdir.mkdir(parents=True, exist_ok=True)
    figdir.mkdir(parents=True, exist_ok=True)
    fig.savefig(figdir / f"{name}.png", dpi=200, bbox_inches="tight")
    fig.savefig(figdir / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def kind(cfg):
    """Model kind of a case: 'MLP' if w_pde = 0, 'PINN' if data + PDE, else other (e.g. physics_only)."""
    tr = cfg["train"]
    if tr["w_pde"] == 0:
        return "MLP"
    return "PINN" if tr["w_data"] > 0 else "physics_only"


def load_cases(run_dir):
    out = []
    for p in sorted((run_dir / "cases").glob("*/config.json")):
        if (p.parent / "metrics.json").exists():
            c = json.loads(p.read_text())
            c["dir"] = p.parent
            c["kind"] = kind(c["cfg"])
            out.append(c)
    return out


# ------------------------------------------------------------------ point-set table P1-P8
def point_table(P):
    """Rows (set, name, size, x range, t range) from a points dict."""
    spec = [("P1", "observations", "P1_x", "P1_t"), ("P2", "initial condition", "P2_x", "P2_t"),
            ("P3", "boundary", "P3_x", "P3_t"), ("P4", "collocation", "P4_x", "P4_t"),
            ("P5", "test grid", "P5_x", "P5_t"), ("P6", "residual points", "P6_x", "P6_t"),
            ("P7", "validation", "P7_x", "P7_t"), ("P8a", "dense IC", "P8_ic_x", "P8_ic_t"),
            ("P8b", "dense BC", "P8_bc_x", "P8_bc_t")]
    rows = []
    for sid, name, kx, kt in spec:
        x, t = np.asarray(P[kx]).ravel(), np.asarray(P[kt]).ravel()
        rows.append((sid, name, x.size, f"[{x.min():.4g}, {x.max():.4g}]", f"[{t.min():.4g}, {t.max():.4g}]"))
    return rows


def write_point_table(P, path, title=""):
    lines = [f"### {title}" if title else "", "| set | name | size | x range | t range |", "|---|---|---|---|---|"]
    lines += [f"| {a} | {b} | {c} | {d} | {e} |" for a, b, c, d, e in point_table(P)]
    Path(path).write_text("\n".join(lines) + "\n")


# ------------------------------------------------------------------ F1
def fig_f1(P, cfg, layout, grid, figdir, name):
    """Points in the (x,t) domain: observations (blue circles), collocation (green crosses), IC and BC markers."""
    L, T = cfg["problem"]["L"], cfg["problem"]["T"]
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    ax.scatter(P["P4_x"], P["P4_t"], marker="x", s=9, c=C_COLL, lw=0.6, label=f"collocation P4 (n={len(P['P4_x'])})")
    ax.scatter(P["P2_x"], P["P2_t"], marker="^", s=18, c=C_IC, label=f"initial condition P2 (n={len(P['P2_x'])})")
    ax.scatter(P["P3_x"], P["P3_t"], marker="s", s=10, c=C_BC, label=f"boundary P3 (n={len(P['P3_x'])})")
    ax.scatter(P["P1_x"], P["P1_t"], marker="o", s=34, facecolors="none", edgecolors=C_OBS, lw=1.4,
               label=f"observations P1 (n={len(P['P1_x'])})", zorder=5)
    if layout == "sensors":
        xs, ts = np.unique(P["P1_x"]), np.unique(P["P1_t"])
        for k, xv in enumerate(xs, 1):
            ax.axvline(xv, color=C_OBS, lw=0.4, ls=":")
        for j, tv in enumerate(ts, 1):
            ax.axhline(tv, color=C_OBS, lw=0.4, ls=":")
        ax.set_xticks(xs); ax.set_xticklabels([f"$x_{{{k}}}$" for k in range(1, len(xs) + 1)], fontsize=7)
        sec = ax.secondary_yaxis("right")
        sec.set_yticks(ts); sec.set_yticklabels([f"$t_{{{j}}}$" for j in range(1, len(ts) + 1)], fontsize=6)
        ttl = f"layout 'sensors': S={len(xs)} positions x M={len(ts)} times, grid {grid}"
    else:
        ttl = "layout 'random' (nested subsample of a pool of 200)"
    ax.set_xlim(-0.03 * L, 1.03 * L); ax.set_ylim(-0.03 * T, 1.03 * T)
    ax.set_xlabel("x"); ax.set_ylabel("t")
    ax.set_title(f"F1. Training points, {ttl}\nP5 test grid {np.shape(P['P5_x'])}, P6 residual points "
                 f"n={len(P['P6_x'])}, P7 validation n={len(P['P7_x'])}, P8 IC/BC metric points "
                 f"{len(P['P8_ic_x'])}+{len(P['P8_bc_x'])}", fontsize=8)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, fontsize=7, frameon=False)
    save(fig, figdir, name)


def f1_all(cases, figdir):
    """F1 for every distinct data configuration of the run."""
    seen = set()
    for c in cases:
        key = (c["seed"], c["n_obs"], c["sigma"], str(c["grid"]), json.dumps(c["cfg"]["data"], sort_keys=True))
        if key in seen:
            continue
        seen.add(key)
        P = np.load(c["dir"] / "points.npz")
        layout = c["cfg"]["data"]["obs_layout"]
        tag = f"seed{c['seed']}_n{c['n_obs']:03d}_sig{c['sigma']}" + (f"_grid{c['grid']}" if c["grid"] else "")
        write_point_table(P, figdir / f"point_table_{tag}.md", f"{layout}, seed {c['seed']}, N={len(P['P1_x'])}")
        fig_f1(P, c["cfg"], layout, c["grid"], figdir, f"F1_points_{layout}_{tag}")


def f1_both(run_dir, cases, figdir):
    """F1 for BOTH layouts, built from the run's resolved config (random: as in the run; sensors: grid [5,10], N=50)."""
    base = cfgmod.load_config(run_dir / "config_resolved.toml")
    seed = cases[0]["seed"]
    s = exact.get_series(base["problem"])
    for layout, n_obs, grid in (("random", cases[0]["n_obs"] or 50, None), ("sensors", 50, [5, 10])):
        cfg = cfgmod.load_config(run_dir / "config_resolved.toml", [f"data.obs_layout={json.dumps(layout)}"])
        P = data.build_points(cfg, seed, n_obs, 0.0, grid, s)
        write_point_table(P, figdir / f"point_table_{layout}.md", f"{layout}, seed {seed}, N={len(P['P1_x'])}")
        fig_f1(P, cfg, layout, grid, figdir, f"F1_points_{layout}")


# ------------------------------------------------------------------ F2, F3 (exact solution)
def fig_f2(cfg, figdir):
    pr = cfg["problem"]; L, T = pr["L"], pr["T"]
    s = exact.get_series(pr)
    x, t = np.linspace(0, L, 201), np.linspace(0, T, 201)
    X, Tt = np.meshgrid(x, t, indexing="ij")
    U = exact.u_exact_np(X, Tt, s)
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4))
    im = a.pcolormesh(X, Tt, U, shading="auto", cmap="viridis")
    fig.colorbar(im, ax=a, label="u*(x,t)"); a.set_xlabel("x"); a.set_ylabel("t")
    a.set_title(f"Exact solution, profile '{pr['ic']}', nu={pr['nu']}")
    for tk in np.linspace(0, T, 6):
        b.plot(x, exact.u_exact_np(x, np.full_like(x, tk), s), label=f"t = {tk:.2f}")
    b.set_xlabel("x"); b.set_ylabel("u*(x,t_k)"); b.legend(fontsize=7); b.set_title("profiles at fixed times")
    save(fig, figdir, "F2_exact_solution")


def fig_f3(cfg, figdir):
    """Mode decay exp(-nu (n pi/L)^2 t), n = 1..4, at t = 1, table also saved as CSV."""
    pr = cfg["problem"]; nu, L = pr["nu"], pr["L"]
    n = np.arange(1, 5)
    t = 1.0
    f = np.exp(-nu * (n * np.pi / L) ** 2 * t)
    Path(figdir).mkdir(parents=True, exist_ok=True)
    (figdir / "F3_mode_decay.csv").write_text("n,exp(-nu (n pi/L)^2 t),t\n" + "\n".join(f"{a},{b:.6e},{t}" for a, b in zip(n, f)) + "\n")
    fig, ax = plt.subplots(figsize=(4.8, 3.6))
    bars = ax.bar(n, f, color="#4c72b0")
    for r, v in zip(bars, f):
        ax.text(r.get_x() + r.get_width() / 2, v, f"{v:.2e}", ha="center", va="bottom", fontsize=7)
    ax.set_yscale("log"); ax.set_xticks(n)
    ax.set_xlabel("mode n"); ax.set_ylabel(r"$\exp(-\nu (n\pi/L)^2 t)$")
    ax.set_title(f"F3. Mode decay at t = {t:g}, nu = {nu}")
    save(fig, figdir, "F3_mode_decay")


# ------------------------------------------------------------------ F4, F5 (model maps)
def _pairs(cases):
    """Groups (seed, n_obs, sigma, grid) holding both an MLP and a PINN case."""
    g = {}
    for c in cases:
        g.setdefault((c["seed"], c["n_obs"], c["sigma"], str(c["grid"]), c["block"]), {})[c["kind"]] = c
    return {k: v for k, v in g.items() if "MLP" in v and "PINN" in v}


def _maps(c):
    """Exact field, prediction and residual on the P5 grid (saved weights; no training)."""
    P = np.load(c["dir"] / "points.npz")
    model, _ = experiments.load_case_model(c["dir"])
    X, Tt, U = P["P5_x"], P["P5_t"], P["P5_u"]
    pred = metrics.predict(model, X, Tt)
    res = metrics.residual_np(model, X.ravel(), Tt.ravel(), c["cfg"]["problem"]["nu"]).reshape(X.shape)
    return X, Tt, U, pred, res


def fig_f4_f5(cases, figdir):
    for key, pr in _pairs(cases).items():
        tag = f"seed{key[0]}_n{key[1]:03d}_sig{key[2]}"
        maps = {k: _maps(pr[k]) for k in ("MLP", "PINN")}
        X, Tt, U = maps["MLP"][:3]
        vmin = min(U.min(), *(m[3].min() for m in maps.values())); vmax = max(U.max(), *(m[3].max() for m in maps.values()))
        emax = max(np.abs(m[3] - U).max() for m in maps.values())
        fig, axs = plt.subplots(2, 3, figsize=(12, 7), sharex=True, sharey=True)
        for i, k in enumerate(("MLP", "PINN")):
            _, _, _, pred, _ = maps[k]
            err = pred - U
            mse, rel, mx = np.mean(err ** 2), np.linalg.norm(err) / np.linalg.norm(U), np.abs(err).max()
            ims = [axs[i, 0].pcolormesh(X, Tt, U, shading="auto", vmin=vmin, vmax=vmax),
                   axs[i, 1].pcolormesh(X, Tt, pred, shading="auto", vmin=vmin, vmax=vmax),
                   axs[i, 2].pcolormesh(X, Tt, np.abs(err), shading="auto", vmin=0, vmax=emax, cmap="magma")]
            for ax, ttl in zip(axs[i], ("exact u*", f"{k} prediction", f"{k} |error|")):
                ax.set_title(ttl)
            axs[i, 0].set_ylabel(f"{k}\nt")
            axs[i, 2].text(0.02, 0.97, f"field MSE = {mse:.3e}\nrel. L2 = {rel:.3e}\nmax|err| = {mx:.3e}", transform=axs[i, 2].transAxes,
                           va="top", fontsize=7, color="w")
            fig.colorbar(ims[1], ax=axs[i, :2].tolist(), shrink=0.9, label="u")
            fig.colorbar(ims[2], ax=axs[i, 2], shrink=0.9, label="|u_theta - u*|")
        for ax in axs[1]:
            ax.set_xlabel("x")
        fig.suptitle(f"F4. exact | prediction | |error| ({tag}); first two columns share one scale, error column shares one scale across models")
        save(fig, figdir, f"F4_fields_{tag}")
        rmax = max(np.abs(m[4]).max() for m in maps.values())
        fig, axs = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
        for ax, k in zip(axs, ("MLP", "PINN")):
            im = ax.pcolormesh(X, Tt, maps[k][4], shading="auto", cmap="RdBu_r", vmin=-rmax, vmax=rmax)
            rms = np.sqrt(np.mean(maps[k][4] ** 2))
            ax.set_title(f"{k}: r = u_t - nu u_xx (RMS on P5 grid {rms:.2e})"); ax.set_xlabel("x")
        axs[0].set_ylabel("t"); fig.colorbar(im, ax=axs.tolist(), label="r_theta(x,t)")
        fig.suptitle(f"F5. PDE residual maps, common scale ({tag})")
        save(fig, figdir, f"F5_residual_{tag}")


# ------------------------------------------------------------------ F6
def fig_f6(cases, figdir):
    import pandas as pd
    for key, pr in _pairs(cases).items():
        tag = f"seed{key[0]}_n{key[1]:03d}_sig{key[2]}"
        fig, axs = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
        for ax, k in zip(axs, ("MLP", "PINN")):
            lg = pd.read_csv(pr[k]["dir"] / "log.csv")
            for col, lab, ls in (("L_data", "L_data", "-"), ("L_IC", "L_IC", "-"), ("L_BC", "L_BC", "-"),
                                 ("L_PDE", "L_PDE", "-"), ("loss", "total loss", "k--")):
                if col in lg and lg[col].notna().any():
                    ax.plot(lg["step"], lg[col], ls if len(ls) > 1 else ls, label=lab, lw=1.2)
            ax.plot(lg["step"], lg["val_mse"], ":", c="r", lw=1.6, label="validation MSE (P7, logging only)")
            ax.set_yscale("log"); ax.set_xlabel("step"); ax.set_title(k, color=STYLE[k]["color"]); ax.legend(fontsize=7)
        axs[0].set_ylabel("loss (mean squared error)")
        fig.suptitle(f"F6. Learning curves, training terms and validation ({tag})")
        save(fig, figdir, f"F6_curves_{tag}")


# ------------------------------------------------------------------ F9, F10 (E6 post-processing, see e6.py)
def _e6_selection(df):
    """Seed-42 (smallest seed) cases; in E2 only (N=50, sigma=0) and (N=20, sigma=0.05)."""
    d = df[df.seed == df.seed.min()]
    keep = ~d.block.eq("E2") | ((d.n_obs == 50) & (d.sigma == 0.0)) | ((d.n_obs == 20) & (d.sigma == 0.05))
    return d[keep]


def _lam_color(r, lams):
    """lambda scans: MLP orange; PINN lambdas on a sequential (viridis) scale by log10(lambda); other variants fixed colours."""
    if r.variant in EXTRA:
        return EXTRA[r.variant]["color"]
    if r.w_pde == 0:
        return STYLE["MLP"]["color"]
    pos = [w for w in lams if w > 0]
    if len(pos) < 2 or r.block.startswith(("E2", "E5")):
        return STYLE["PINN"]["color"]
    z = (np.log10(r.w_pde) - np.log10(min(pos))) / (np.log10(max(pos)) - np.log10(min(pos)))
    return plt.cm.viridis(0.9 * z)


def _label(r):
    return f"{r.variant}" + (f" lam={r.w_pde:g}" if r.block.startswith("E3a") else "") + (f" N={r.n_obs} s={r.sigma:g}" if r.block == "E2" else "")


def fig_f9_f10(run_dir, figdir):
    import pandas as pd
    df = pd.read_csv(run_dir / "e6" / "e6_summary.csv")
    tr = np.load(run_dir / "e6" / "e6_traces.npz")
    z = json.loads((run_dir / "e6" / "zero_function.json").read_text())
    sel = _e6_selection(df)
    blocks = list(dict.fromkeys(sel.block))
    fig, axs = plt.subplots(1, len(blocks), figsize=(5.2 * len(blocks), 4.4), squeeze=False)
    lams = sorted(sel.w_pde.unique())
    for ax, b in zip(axs[0], blocks):
        for _, r in sel[sel.block == b].iterrows():
            t, en, B = (tr[f"{r.id}|{k}"] for k in ("t", "e_norm", "B"))
            ax.plot(B, en, lw=1.3, label=_label(r), color=_lam_color(r, lams))
        lim = [min(ax.get_xlim()[0], ax.get_ylim()[0]), max(ax.get_xlim()[1], ax.get_ylim()[1])]
        ax.plot(lim, lim, "k--", lw=0.8, label="||e|| = B")
        ax.axvline(z["B_T"], color="gray", ls=":", lw=1, label="v=0: B = ||u0||")
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("B(t) = ||e(0)|| + int_0^t ||r|| ds"); ax.set_ylabel("||e(t)||_2")
        ax.set_title(f"{b}, seed {sel.seed.min()}", fontsize=9); ax.legend(fontsize=6)
    fig.suptitle("F9. ||e(t)||_2 against the residual bound B(t) (each curve runs over t in [0, T]; below the diagonal = bound holds)")
    save(fig, figdir, "F9_error_vs_residual_bound")
    fig, axs = plt.subplots(1, len(blocks), figsize=(5.2 * len(blocks), 4), squeeze=False)
    for ax, b in zip(axs[0], blocks):
        first = True
        for _, r in sel[sel.block == b].iterrows():
            t = tr[f"{r.id}|t"]
            if first:
                ax.plot(t, tr[f"{r.id}|E_exact"], "k", lw=2.2, label="exact"); first = False
            ax.plot(t, tr[f"{r.id}|E_pred"], lw=1.1, label=_label(r), color=_lam_color(r, lams))
        ax.set_yscale("log"); ax.set_xlabel("t"); ax.set_ylabel("E(t) = 1/2 int u^2 dx"); ax.set_title(f"{b}", fontsize=9); ax.legend(fontsize=6)
    fig.suptitle("F10. Energy E(t) of the exact solution and of the predictions")
    save(fig, figdir, "F10_energy")


# ------------------------------------------------------------------ F18 (E-S: sensitivity to S)
def fig_f18(es_run, e2_run, e3_run, outdir):
    """Error against S (log scales) for MLP, PINN, physics_only; mean +- std over seeds and single seeds.
    S = 20000 points come from E2 (N=20, sigma=0.05, MLP/PINN) and E3c_nodata (physics_only) - not retrained."""
    import pandas as pd
    a = pd.read_csv(paths.run_dir(RESULTS, es_run) / "metrics.csv")
    a = a.assign(S=a.steps)
    b = pd.read_csv(paths.run_dir(RESULTS, e2_run) / "metrics.csv")
    b = b[(b.n_obs == 20) & (b.sigma == 0.05)]
    b = b.assign(S=b.steps)
    c = pd.read_csv(paths.run_dir(RESULTS, e3_run) / "metrics.csv")
    c = c[c.variant == "physics_only"].assign(S=lambda d: d.steps)
    df = pd.concat([a, b, c])
    df = df[df.variant.isin(["mlp", "pinn", "physics_only"])]
    cols = {"mlp": STYLE["MLP"]["color"], "pinn": STYLE["PINN"]["color"], "physics_only": "#2ca02c"}
    mk = {"mlp": "s", "pinn": "o", "physics_only": "^"}
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    for ax, m in zip(axs, ("rmse", "rel_l2")):
        for v, g in df.groupby("variant"):
            ax.scatter(g.S * (1 + 0.02 * (list(cols).index(v) - 1)), g[m], s=14, color=cols[v], marker=mk[v], alpha=0.5)
            st = g.groupby("S")[m].agg(["mean", "std"]).reset_index()
            ax.errorbar(st.S * (1 + 0.02 * (list(cols).index(v) - 1)), st["mean"], st["std"], color=cols[v], marker=mk[v], capsize=3, label=v)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("S (training steps, cosine decay over S)"); ax.set_ylabel(m)
        ax.set_xticks([5000, 20000, 40000]); ax.set_xticklabels(["5000", "20000", "40000"]); ax.legend(fontsize=7)
    fig.suptitle("F18. Error against S, R1 (A, N=20, sigma=0.05): mean +- std over 3 seeds, small points = single seeds")
    save(fig, outdir, "F18_error_vs_S")
    tab = df.groupby(["variant", "S"])[["rmse", "rel_l2", "res_rms", "train_time_s"]].agg(["mean", "std"])
    tab.to_csv(Path(outdir) / "F18_error_vs_S.csv")
    return tab


# ================================================================== cross-run (series) figures F7, F8, F11-F17
# These combine several runs (one per suite); runs are found by their --desc in results/INDEX.csv (latest wins).
GREEN = "#2ca02c"        # physics_only (same in every figure)
EXTRA = {"physics_only": dict(color=GREEN, marker="^"), "pde_only": dict(color="#7f7f7f", marker="v"),
         "data_pde_no_conditions": dict(color="#8c564b", marker="D")}


def find_run(desc):
    import pandas as pd
    idx = pd.read_csv(RESULTS / "INDEX.csv")
    hit = idx[idx.description == desc]
    if hit.empty:
        raise SystemExit(f"no run with description '{desc}' in INDEX.csv")
    return int(hit.run_id.iloc[-1].split("_")[1])


def load_series_metrics():
    """One dataframe with all series needed for the cross-run figures; column 'suite' = run description, 'run' = run number."""
    import pandas as pd
    frames = []
    for name in ("E2", "E3_level1", "E3_level2", "E3_ext", "E5_V1", "E5_V2", "E4", "E2s", "E-S", "E7"):
        try:
            r = find_run(name)
        except SystemExit:
            continue
        d = pd.read_csv(paths.run_dir(RESULTS, r) / "metrics.csv")
        frames.append(d.assign(suite=name, run=r))
    return pd.concat(frames, ignore_index=True)


def regime_of(d):
    """Data regime of E3 rows: R1 (N=20, sigma=0.05), R2 (N=200, sigma=0)."""
    return np.where((d.n_obs == 20) & (d.sigma == 0.05), "R1", np.where((d.n_obs == 200) & (d.sigma == 0.0), "R2", "other"))


def _kind_color(variant, w_pde=None):
    if variant in EXTRA:
        return EXTRA[variant]
    return STYLE["MLP"] if (variant == "mlp" or w_pde == 0) else STYLE["PINN"]


def _ms(g, col):
    return g[col].mean(), g[col].std(ddof=1) if len(g) > 1 else 0.0


def fig_f13(D, out, metric="rmse"):
    """E2: error against N for each sigma (mean +- std, seed points) and paired differences PINN - MLP below."""
    E = D[D.suite == "E2"]
    sig = sorted(E.sigma.unique())
    fig, axs = plt.subplots(2, len(sig), figsize=(5.4 * len(sig), 7), squeeze=False)
    rows = []
    for j, sg in enumerate(sig):
        ax, ax2 = axs[0, j], axs[1, j]
        for kd, var in (("MLP", "mlp"), ("PINN", "pinn")):
            g = E[(E.sigma == sg) & (E.variant == var)]
            Ns = sorted(g.n_obs.unique())
            off = 0.97 if kd == "MLP" else 1.03
            ax.scatter(g.n_obs * off, g[metric], s=14, alpha=0.5, **{k: STYLE[kd][k] for k in ("color", "marker")})
            st = [_ms(g[g.n_obs == n], metric) for n in Ns]
            ax.errorbar(np.array(Ns) * off, [a for a, _ in st], [b for _, b in st], capsize=3, label=kd, **STYLE[kd])
        pm = E[(E.sigma == sg)].pivot_table(index=["n_obs", "seed"], columns="variant", values=metric).reset_index()
        pm["diff"] = pm.pinn - pm.mlp
        pm["ratio"] = pm.mlp / pm.pinn                 # > 1: PINN better
        ax2.axhline(1, color="k", lw=0.8)
        ax2.scatter(pm.n_obs, pm["ratio"], s=18, color="#444")
        st = pm.groupby("n_obs")["ratio"].agg(["mean", "std"]).reset_index()
        ax2.errorbar(st.n_obs, st["mean"], st["std"], color="#444", capsize=3, marker="o")
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xticks(sorted(E.n_obs.unique())); ax.set_xticklabels(sorted(E.n_obs.unique()))
        ax.set_ylabel(metric); ax.set_title(f"sigma = {sg:g}"); ax.legend(fontsize=8)
        low = (st["mean"] - st["std"]).min()                 # mean - std of skewed ratios can be negative
        if low <= 0:                                         # linear below 1 so that the whole bar stays visible
            ax2.set_yscale("symlog", linthresh=1)
            ax2.set_ylim(bottom=1.4 * min(low, -0.5))
        else:
            ax2.set_yscale("log")
        ax2.set_xscale("log"); ax2.set_xticks(sorted(E.n_obs.unique())); ax2.set_xticklabels(sorted(E.n_obs.unique()))
        ax2.set_xlabel("N (observations)"); ax2.set_ylabel(f"MLP / PINN, {metric} (per seed)")
        rows.append(pm.assign(sigma=sg))
    fig.suptitle(f"E2: {metric} against N (mean +- std over 3 seeds, dots = seeds); below: paired ratio MLP / PINN, (sym)log scale (> 1 = PINN better)")
    save(fig, out, f"F13_error_vs_N_{metric}")
    import pandas as pd
    pd.concat(rows).to_csv(out / f"F13_paired_{metric}.csv", index=False)


def _lambda_table(D):
    """Rows of the lambda scans E3a (R1) / E3b (R2): MLP = lambda 0, PINN lambda = 1 ... 1e4 (E3 runs only)."""
    X = D[D.suite.isin(["E3_level1", "E3_level2", "E3_ext"]) & D.block.str.match(r"E3[ab]_R[12]")].copy()
    X["regime"] = regime_of(X)
    return X


def fig_f14(D, out, metric="rmse"):
    X = _lambda_table(D)
    po = D[(D.variant == "physics_only") & D.suite.isin(["E3_level1"])]
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, rg, ttl in zip(axs, ("R1", "R2"), ("R1: N=20, sigma=0.05", "R2: N=200, sigma=0")):
        g = X[X.regime == rg]
        lam = g[g.w_pde > 0]
        for w, gg in lam.groupby("w_pde"):
            ax.scatter([w] * len(gg), gg[metric], s=14, alpha=0.5, **{k: STYLE["PINN"][k] for k in ("color", "marker")})
        st = lam.groupby("w_pde")[metric].agg(["mean", "std"]).reset_index()
        ax.errorbar(st.w_pde, st["mean"], st["std"], color=STYLE["PINN"]["color"], marker="o", capsize=3, label="PINN (lambda)")
        m = g[g.w_pde == 0][metric]
        ax.axhline(m.mean(), color=STYLE["MLP"]["color"], ls="--", label=f"MLP (lambda = 0), mean of 3 seeds")
        ax.scatter([1e-2 * 0.55] * len(m), m, s=14, color=STYLE["MLP"]["color"], marker="s", alpha=0.6)
        ax.axhline(po[metric].mean(), color=GREEN, ls=":", label="physics_only (no observations)")
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(4e-3, 2e4); ax.set_xlabel("lambda (w_pde)"); ax.set_title(ttl)
        ax.legend(fontsize=7)
    axs[0].set_ylabel(metric)
    fig.suptitle(f"E3a/E3b: {metric} against lambda (mean +- std over 3 seeds, dots = seeds)")
    save(fig, out, f"F14_error_vs_lambda_{metric}")


def _e7_table(D, nu_true=0.05):
    """E7 rows with column nu_m. nu_m = nu* rows (correct nu) come from E3 (same protocol): PINN lambda in the E7 list, physics_only (E3c_nodata).
    Returns (rows, mlp) where mlp = E3 lambda = 0 rows per regime."""
    E = D[D.suite == "E7"].copy()
    E["nu_m"] = E["axis:train.nu_pde"]
    E["regime"] = np.where(E.block == "E7_R1", "R1", np.where(E.block == "E7_R2", "R2", "nodata"))
    lams = sorted(E[E.variant == "pinn"].w_pde.unique())
    X = _lambda_table(D)
    ref = X[(X.w_pde.isin(lams))].assign(nu_m=nu_true)
    po = D[(D.suite == "E3_level1") & (D.variant == "physics_only") & (D.block == "E3c_nodata")].assign(nu_m=nu_true, regime="nodata")
    mlp = X[X.w_pde == 0]
    return pd_concat([E, ref, po]), mlp


def pd_concat(frames):
    import pandas as pd
    return pd.concat(frames, ignore_index=True, sort=False)


def physics_only_curve(nu_m, nu_true=0.05):
    """RMSE(nu_m) = sqrt(1/2 int_0^1 (exp(-nu_m pi^2 t) - exp(-nu* pi^2 t))^2 dt): the exact solution of the model PDE with nu_m
    (profile A, IC sin(pi x)) against the true solution; mean of sin^2 over x is 1/2."""
    t = np.linspace(0.0, 1.0, 20001)
    f = (np.exp(-np.asarray(nu_m)[:, None] * np.pi ** 2 * t) - np.exp(-nu_true * np.pi ** 2 * t)) ** 2
    return np.sqrt(0.5 * np.trapezoid(f, t, axis=1))


def fig_f19(D, out, metric="rmse"):
    R, mlp = _e7_table(D)
    rows = []
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.4), sharey=True)
    nus = np.array(sorted(R.nu_m.unique()))
    fine = np.linspace(nus.min(), nus.max(), 200)
    cols = plt.cm.Blues(np.linspace(0.35, 1.0, 4))
    for ax, rg, ttl in zip(axs, ("R1", "R2"), ("R1: N=20, sigma=0.05", "R2: N=200, sigma=0")):
        m = mlp[mlp.regime == rg][metric]
        ax.axhline(m.mean(), color=STYLE["MLP"]["color"], ls="--", label="MLP (independent of nu_m, E3 lambda = 0)")
        ax.axhspan(m.min(), m.max(), color=STYLE["MLP"]["color"], alpha=0.12)
        g = R[(R.variant == "pinn") & (R.regime == rg)]
        for c, (lam, gl) in zip(cols, g.groupby("w_pde")):
            st = gl.groupby("nu_m")[metric].agg(["mean", "std"]).reset_index()
            ax.errorbar(st.nu_m, st["mean"], st["std"], color=c, marker="o", capsize=2, label=f"PINN lambda = {lam:g}")
            ax.scatter(gl.nu_m, gl[metric], s=8, color=c, alpha=0.4)
            rows += [dict(regime=rg, model=f"pinn_lambda={lam:g}", nu_m=r.nu_m, mean=r["mean"], std=r["std"]) for _, r in st.iterrows()]
        po = R[R.variant == "physics_only"]
        st = po.groupby("nu_m")[metric].agg(["mean", "std"]).reset_index()
        ax.errorbar(st.nu_m, st["mean"], st["std"], color=GREEN, marker="^", capsize=2, ls="none", label="physics_only (trained)")
        ax.scatter(po.nu_m, po[metric], s=8, color=GREEN, alpha=0.4)
        if metric == "rmse":
            ax.plot(fine, physics_only_curve(fine), color=GREEN, ls=":", label="physics_only, analytic limit")
        rows += [dict(regime=rg, model="physics_only", nu_m=r.nu_m, mean=r["mean"], std=r["std"]) for _, r in st.iterrows()]
        ax.axvline(0.05, color="k", lw=0.6, ls=":")
        ax.set_yscale("log"); ax.set_xlabel("nu_m (nu* = 0.05, dotted line)"); ax.set_title(ttl); ax.legend(fontsize=6.5)
    axs[0].set_ylabel(metric)
    fig.suptitle(f"F19. E7: {metric} against the wrong nu_m in the PDE term (mean +- std over 3 seeds, dots = seeds); nu_m = 0.05 points come from E3")
    save(fig, out, f"F19_error_vs_nu_m_{metric}")
    import pandas as pd
    pd.DataFrame(rows).to_csv(out / f"F19_table_{metric}.csv", index=False)


def fig_f20(D, out, metric="rmse"):
    R, mlp = _e7_table(D)
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
    nus = sorted(R.nu_m.unique())
    rows = []
    allv = R[R.variant == "pinn"].groupby(["regime", "w_pde", "nu_m"])[metric].mean()
    norm = LogNorm(vmin=allv.min(), vmax=allv.max())
    for ax, rg, ttl in zip(axs, ("R1", "R2"), ("R1: N=20, sigma=0.05", "R2: N=200, sigma=0")):
        g = R[(R.variant == "pinn") & (R.regime == rg)]
        A = g.pivot_table(index="w_pde", columns="nu_m", values=metric, aggfunc="mean")
        base = mlp[mlp.regime == rg][metric].mean()
        im = ax.imshow(A.values, origin="lower", aspect="auto", cmap="viridis", norm=norm)
        for i in range(A.shape[0]):
            for j in range(A.shape[1]):
                ax.text(j, i, f"{A.values[i, j]:.2g}", ha="center", va="center", fontsize=7, color="w" if A.values[i, j] < np.sqrt(norm.vmin * norm.vmax) else "k")
        ratio = np.log10(base / A.values)                      # > 0: PINN better than the MLP (mean over seeds)
        if ratio.min() < 0 < ratio.max():
            ax.contour(np.arange(A.shape[1]), np.arange(A.shape[0]), ratio, levels=[0.0], colors="red", linewidths=2)
        else:
            ax.text(0.5, 1.02, "no contour: PINN " + ("better" if ratio.min() >= 0 else "worse") + " than MLP in every cell", transform=ax.transAxes, ha="center", fontsize=7, color="red")
        ax.set_xticks(range(A.shape[1])); ax.set_xticklabels([f"{v:g}" for v in A.columns])
        ax.set_yticks(range(A.shape[0])); ax.set_yticklabels([f"{v:g}" for v in A.index])
        ax.set_xlabel("nu_m (nu* = 0.05)"); ax.set_ylabel("lambda"); ax.set_title(f"{ttl}; MLP {metric} = {base:.3g}")
        rows.append(A.assign(regime=rg, mlp_mean=base).reset_index())
    fig.colorbar(im, ax=axs, label=f"PINN {metric} (mean of 3 seeds)")
    fig.suptitle("F20. E7: PINN RMSE over (lambda, nu_m); red contour: PINN RMSE = MLP RMSE (PINN better inside the region it encloses)")
    save(fig, out, f"F20_heatmap_{metric}")
    import pandas as pd
    pd.concat(rows).to_csv(out / f"F20_table_{metric}.csv", index=False)


def fig_f15(D, out):
    X = _lambda_table(D)
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.4), sharey=False)
    for ax, rg, ttl in zip(axs, ("R1", "R2"), ("R1: N=20, sigma=0.05", "R2: N=200, sigma=0")):
        g = X[X.regime == rg]
        for _, r in g.iterrows():
            kd = "MLP" if r.w_pde == 0 else "PINN"
            ax.scatter(r.res_rms, r.rmse, s=22, **STYLE[kd])
            ax.annotate(f"{r.w_pde:g}", (r.res_rms, r.rmse), fontsize=5.5, xytext=(2, 2), textcoords="offset points")
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("test residual RMS (P6)"); ax.set_ylabel("test RMSE (P5)"); ax.set_title(ttl)
        ax.scatter([], [], label="MLP (lambda = 0)", **STYLE["MLP"]); ax.scatter([], [], label="PINN", **STYLE["PINN"]); ax.legend(fontsize=7)
    fig.suptitle("F15. Test residual against test error; one point = one (lambda, seed), labels = lambda")
    save(fig, out, "F15_residual_vs_error")


def fig_f16(D, out):
    """E3c: variants of the loss, error and residual, in R1 and R2 where applicable."""
    import pandas as pd
    X = D[D.suite.isin(["E2", "E3_level1", "E3_level2"])].copy()
    X["regime"] = regime_of(X)
    rows = []
    for rg in ("R1", "R2"):
        g = X[(X.regime == rg)]
        sel = [("mlp", g[(g.variant == "mlp") & (g.suite == "E2")]), ("pinn", g[(g.variant == "pinn") & (g.w_pde == 1.0) & (g.suite == "E2")]),
               ("physics_only", X[X.variant == "physics_only"]), ("pde_only", X[X.variant == "pde_only"]),
               ("data_pde_no_conditions", g[g.variant == "data_pde_no_conditions"])]
        for name, d in sel:
            if len(d):
                rows.append(dict(regime=rg, variant=name, n=len(d), **{f"{m}_{s}": getattr(d[m], s)() for m in ("rmse", "res_rms", "ic_rmse", "bc_rmse") for s in ("mean", "std")}))
    T = pd.DataFrame(rows)
    T.to_csv(out / "F16_loss_variants.csv", index=False)
    fig, axs = plt.subplots(2, 2, figsize=(11, 7), squeeze=False)
    for j, rg in enumerate(("R1", "R2")):
        t = T[T.regime == rg]
        for i, m in enumerate(("rmse", "res_rms")):
            ax = axs[i, j]
            cols = [_kind_color(v, 0 if v == "mlp" else 1)["color"] for v in t.variant]
            ax.bar(range(len(t)), t[f"{m}_mean"], yerr=t[f"{m}_std"], color=cols, capsize=3)
            ax.set_xticks(range(len(t))); ax.set_xticklabels(t.variant, rotation=20, fontsize=7)
            ax.set_yscale("log"); ax.set_ylabel("test RMSE (P5)" if m == "rmse" else "test residual RMS (P6)")
            ax.set_title(f"{rg}: " + ("N=20, sigma=0.05" if rg == "R1" else "N=200, sigma=0"), fontsize=9)
    fig.suptitle("F16. E3c: loss variants (mean +- std, 3 seeds; physics_only and pde_only do not use observations, shown in both regimes)")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, out, "F16_loss_variants")


def fig_f17(D, out):
    E = D[D.suite == "E2"]
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for kd, var in (("MLP", "mlp"), ("PINN", "pinn")):
        g = E[E.variant == var]
        ax.scatter(g.train_time_s, g.rmse, s=22, alpha=0.7, label=kd, **STYLE[kd])
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("training time, s (no evaluation; 7 workers in parallel)"); ax.set_ylabel("test RMSE (P5)")
    ax.legend(); ax.set_title("F17. E2: training time against error (all N, sigma, seeds)")
    save(fig, out, "F17_time_vs_error")


def fig_f8(D, out):
    """Per series: every run as a dot, plus mean, median and worst case; the same three numbers go to a CSV table."""
    import pandas as pd
    D = D.copy()
    D["group"] = D.variant + np.where(D.variant == "pinn", " lam=" + D.w_pde.map("{:g}".format), "")
    D.loc[D.variant == "mlp", "group"] = "mlp"
    series = {"E2": ["E2"], "E3a_R1": ["E3_level1", "E3_ext"], "E3b_R2": ["E3_level2", "E3_ext"], "E3c": ["E3_level1", "E3_level2"],
              "E5_V1": ["E5_V1"], "E5_V2": ["E5_V2"], "E4": ["E4"], "E2s": ["E2s"]}
    tabs = []
    fig, axs = plt.subplots(2, 4, figsize=(20, 8)); axs = axs.ravel()
    for ax, (name, suites) in zip(axs, series.items()):
        d = D[D.suite.isin(suites)]
        if name == "E3a_R1":
            d = d[d.block.str.startswith("E3a")]
        elif name == "E3b_R2":
            d = d[d.block.str.startswith("E3b")]
        elif name == "E3c":
            d = d[d.block.str.startswith("E3c")]
        if name == "E2":
            d = d.assign(group=d.group + " N=" + d.n_obs.astype(str) + " s=" + d.sigma.map("{:g}".format))
        elif name in ("E4", "E2s"):
            d = d.assign(group=d.group + " N=" + d.n_obs.astype(str))
        elif name.startswith("E5"):
            d = d.assign(group=d.regime + " " + d.variant)
        groups = list(dict.fromkeys(d.sort_values(["w_pde", "n_obs", "sigma", "group"]).group))
        for i, gname in enumerate(groups):
            v = d[d.group == gname].rmse.values
            ax.scatter([i] * len(v), v, s=12, color="#555", alpha=0.7, zorder=3)
            ax.hlines(v.mean(), i - 0.3, i + 0.3, color="#1f77b4", lw=2, label="mean" if i == 0 else None)
            ax.hlines(np.median(v), i - 0.3, i + 0.3, color="#2ca02c", lw=2, ls="--", label="median" if i == 0 else None)
            ax.scatter([i], [v.max()], marker="x", s=50, color="r", zorder=4, label="worst" if i == 0 else None)
            tabs.append(dict(series=name, group=gname, n=len(v), mean=v.mean(), median=np.median(v), worst=v.max(),
                             rel_l2_mean=d[d.group == gname].rel_l2.mean(), rel_l2_median=d[d.group == gname].rel_l2.median(), rel_l2_worst=d[d.group == gname].rel_l2.max()))
        ax.set_xticks(range(len(groups))); ax.set_xticklabels(groups, rotation=70, fontsize=6, ha="right")
        ax.set_yscale("log"); ax.set_title(name); ax.set_ylabel("test RMSE")
        if name == "E2":
            ax.legend(fontsize=7)
    fig.suptitle("F8. Per series: each run (dot), mean, median and worst case of the test RMSE")
    fig.tight_layout()
    save(fig, out, "F8_series_summary")
    pd.DataFrame(tabs).to_csv(out / "F8_series_summary.csv", index=False)


def fig_f7(out, seed=42):
    """E3: loss components and gradient norms against step for each lambda (R1, seed 42) and each E3c variant."""
    import pandas as pd
    items = []                                           # (title, log.csv path)
    for suite in ("E3_level1", "E3_ext"):
        r = find_run(suite)
        for p in sorted((paths.run_dir(RESULTS, r) / "cases").glob(f"*seed{seed}__*")):
            c = json.loads((p / "config.json").read_text())
            if c["block"].startswith(("E3a", "E3c", "E3b")) and (p / "metrics.json").exists():
                items.append((c["block"], c["variant"], c["cfg"]["train"]["w_pde"], p))
    r2 = find_run("E3_level2")
    for p in sorted((paths.run_dir(RESULTS, r2) / "cases").glob(f"E3b*seed{seed}__*")):
        c = json.loads((p / "config.json").read_text())
        items.append((c["block"], c["variant"], c["cfg"]["train"]["w_pde"], p))
    def sortkey(it): return (it[0][:3] + ("R2" if "R2" in it[0] else "R1" if "R1" in it[0] else it[0]), it[2], it[1])
    for tag, sel in (("R1_and_E3c", lambda b: ("R1" in b) or b == "E3c_nodata"), ("R2", lambda b: "R2" in b)):
        its = sorted([i for i in items if sel(i[0])], key=lambda i: (i[0], i[2], i[1]))
        fig, axs = plt.subplots(len(its), 2, figsize=(11, 2.1 * len(its)), squeeze=False)
        for i, (blk, var, w, p) in enumerate(its):
            lg = pd.read_csv(p / "log.csv")
            a, b = axs[i]
            for col in ("L_data", "L_IC", "L_BC", "L_PDE"):
                if col in lg and lg[col].notna().any():
                    a.plot(lg.step, lg[col], lw=0.9, label=col)
            a.set_yscale("log"); a.set_ylabel(f"{var}\nlam={w:g}", fontsize=7)
            for col in ("gn_data", "gn_ic", "gn_bc", "gn_pde"):
                if col in lg and lg[col].notna().any():
                    b.plot(lg.step, lg[col], lw=0.8, label=col)
            if lg.gn_ratio.notna().any():
                b.plot(lg.step, lg.gn_ratio, "k--", lw=0.9, label="ratio ||grad(lam L_PDE)|| / ||grad(non-PDE)||")
            b.set_yscale("log")
            if i == 0:
                a.legend(fontsize=6, ncol=4); b.legend(fontsize=5, ncol=3)
        axs[-1, 0].set_xlabel("step"); axs[-1, 1].set_xlabel("step")
        axs[0, 0].set_title("loss terms (unweighted; L_PDE per lambda variant)", fontsize=8); axs[0, 1].set_title("gradient L2 norms per term", fontsize=8)
        fig.suptitle(f"F7. E3 ({tag}, seed {seed}): loss terms and gradient norms against step", y=1.0)
        fig.tight_layout()
        save(fig, out, f"F7_loss_and_gradnorms_{tag}")


def fig_f11(out, seed=42, tk=(0.25, 0.75, 1.0)):
    """E5: profiles u(x, t_k) of the exact solution, MLP (R1) and PINN (R2 full, R3 early colloc) for t_k early and late."""
    for suite in ("E5_V1", "E5_V2"):
        try:
            r = find_run(suite)
        except SystemExit:
            continue
        cs = [c for c in load_cases(paths.run_dir(RESULTS, r)) if c["seed"] == seed]
        if not cs:
            continue
        fig, axs = plt.subplots(1, len(tk), figsize=(4.4 * len(tk), 3.8), sharey=True)
        for ax, t0 in zip(axs, tk):
            x = np.linspace(0, 1, 201)
            s = exact.get_series(cs[0]["cfg"]["problem"])
            ax.plot(x, exact.u_exact_np(x, np.full_like(x, t0), s), "k", lw=2, label="exact")
            for c in cs:
                m, _ = experiments.load_case_model(c["dir"])
                reg = c["block"].split("_")[0]
                col = STYLE["MLP"] if reg == "R1" else STYLE["PINN"]
                ls = "-" if reg != "R3" else "--"
                ax.plot(x, metrics.predict(m, x, np.full_like(x, t0)), ls, color=col["color"], lw=1.3,
                        label={"R1": "MLP (R1)", "R2": "PINN, colloc [0,1] (R2)", "R3": "PINN, colloc [0,0.5] (R3)"}[reg])
            ax.set_title(f"t = {t0:g} " + ("(observed region t<=0.5)" if t0 <= 0.5 else "(unobserved region t>0.5)"), fontsize=8); ax.set_xlabel("x")
        axs[0].set_ylabel("u(x, t_k)"); axs[0].legend(fontsize=7)
        fig.suptitle(f"F11. E5 {suite[-2:]}, seed {seed}: profiles in the early and late region")
        save(fig, out, f"F11_profiles_{suite}")


def fig_f12(out, seed=42):
    r = find_run("E4")
    run_dir = paths.run_dir(RESULTS, r)
    tr = np.load(run_dir / "e4_modes.npz")
    import pandas as pd
    df = pd.read_csv(run_dir / "e4_modes.csv")
    for n in (1, 3):
        fig, axs = plt.subplots(2, 2, figsize=(10, 6.5), squeeze=False)
        for j, N in enumerate(sorted(df.n_obs.unique())):
            sub = df[(df.n_obs == N) & (df.seed == seed)]
            ex = False
            for _, rw in sub.iterrows():
                t = tr[f"{rw.id}|t"]
                if not ex:
                    axs[0, j].plot(t, tr[f"{rw.id}|a{n}_exact"], "k", lw=2, label="exact"); ex = True
                kd = "MLP" if rw.variant == "mlp" else "PINN"
                axs[0, j].plot(t, tr[f"{rw.id}|a{n}_pred"], color=STYLE[kd]["color"], lw=1.3, label=kd)
                axs[1, j].plot(t, tr[f"{rw.id}|a{n}_pred"] - tr[f"{rw.id}|a{n}_exact"], color=STYLE[kd]["color"], lw=1.3, label=kd)
            axs[0, j].set_title(f"N = {N}, seed {seed}"); axs[0, j].set_ylabel(f"a_{n}(t)"); axs[0, j].legend(fontsize=7)
            axs[1, j].set_ylabel(f"a_{n}(t) error"); axs[1, j].set_xlabel("t"); axs[1, j].axhline(0, color="k", lw=0.6)
        fig.suptitle(f"F12. E4 (profile B, sigma=0): mode amplitude a_{n}(t) = 2 int u sin({n} pi x) dx, exact vs MLP and PINN")
        save(fig, out, f"F12_mode_a{n}")


def series_main(which):
    out = RESULTS / "summary"
    out.mkdir(exist_ok=True)
    D = load_series_metrics()
    D.to_csv(out / "all_series_metrics.csv", index=False)
    steps = {"F2": lambda: fig_f2(load_cases(paths.run_dir(RESULTS, find_run("E2")))[0]["cfg"], out),
             "F13": lambda: (fig_f13(D, out, "rmse"), fig_f13(D, out, "rel_l2")), "F14": lambda: (fig_f14(D, out, "rmse"), fig_f14(D, out, "rel_l2")),
             "F15": lambda: fig_f15(D, out), "F16": lambda: fig_f16(D, out), "F17": lambda: fig_f17(D, out), "F19": lambda: fig_f19(D, out), "F20": lambda: fig_f20(D, out),
             "F11": lambda: fig_f11(out), "F7": lambda: fig_f7(out), "F8": lambda: fig_f8(D, out), "F12": lambda: fig_f12(out)}
    for k in (which or list(steps)):
        steps[k]()
        print("done", k)
    print("series figures in", out)


def main(argv=None):
    pointstore.restore()
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=int, default=None)
    ap.add_argument("--results-dir", default=str(paths.BASELINE))
    ap.add_argument("--series", default=None, help="cross-run figures: all, or a list like F13,F14")
    ap.add_argument("--figs", default="F1,F2,F3,F4,F5,F6,F9,F10,table")
    ap.add_argument("--f18", default=None, help="ES_RUN,E2_RUN,E3_RUN: F18 into results/run_ES/figures")
    ap.add_argument("--f1-both", action="store_true", help="also F1 for both layouts (random and sensors)")
    a = ap.parse_args(argv)
    global RESULTS
    RESULTS = Path(a.results_dir).resolve()
    if a.series:
        return series_main(None if a.series == "all" else a.series.split(","))
    if a.run is None:
        raise SystemExit("--run N or --series is required")
    if a.f18:
        es, e2, e3 = (int(v) for v in a.f18.split(","))
        print(fig_f18(es, e2, e3, paths.run_dir(RESULTS, es) / "figures").round(5).to_string())
        return
    run_dir = paths.run_dir(RESULTS, a.run)
    figdir = run_dir / "figures"
    figdir.mkdir(exist_ok=True)                            # git keeps no empty folders
    cases = load_cases(run_dir)
    if not cases:
        raise SystemExit(f"no finished cases in {run_dir}")
    want = set(a.figs.split(","))
    cfg = cases[0]["cfg"]
    if "F1" in want:
        f1_all(cases, figdir)
    if a.f1_both:
        f1_both(run_dir, cases, figdir)
    if "F2" in want:
        fig_f2(cfg, figdir)
    if "F3" in want:
        fig_f3(cfg, figdir)
    if "F4" in want or "F5" in want:
        fig_f4_f5(cases, figdir)
    if "F6" in want:
        fig_f6(cases, figdir)
    if ("F9" in want or "F10" in want) and (run_dir / "e6").exists():
        fig_f9_f10(run_dir, figdir)
    print(f"figures written to {figdir}")


if __name__ == "__main__":
    main()
