"""Compare runs: summary table and comparison figures in outputs/compare_NNN/.

Usage:  python compare.py --runs 4 12 [--metric rmse]
Groups rows by (variant, w_pde, nu_pde (E7), n_obs, sigma, grid, regime), shows mean +- std over seeds per run, and the difference between runs.
Same style as visualization.py (MLP orange squares, PINN blue circles).
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from heatpinn import paths

RESULTS = paths.BASELINE                                   # changed by --results-dir
OUT = paths.OUTPUTS
STYLE = {"mlp": ("#d95f02", "s"), "pinn": ("#1f4e9c", "o")}      # same colours/markers as visualization.py
KEYS = ["variant", "w_pde", "nu_pde", "n_obs", "sigma", "grid", "regime"]   # nu_pde: nu_m of E7 (empty if not swept)


def load(run):
    d = pd.read_csv(paths.run_dir(RESULTS, run) / "metrics.csv")
    if "axis:train.nu_pde" in d:
        d["nu_pde"] = d["axis:train.nu_pde"]
    for k in KEYS:
        if k not in d:
            d[k] = ""
    for k in ("grid", "regime"):
        d[k] = d[k].astype(object).where(d[k].notna(), "").astype(str)
    desc = json.loads((paths.run_dir(RESULTS, run) / "meta.json").read_text()).get("description", "")
    return d.assign(run=run, desc=desc)


def next_dir():
    n = max([int(p.name.split("_")[1]) for p in OUT.glob("compare_*")] + [0]) + 1
    out = OUT / f"compare_{n:03d}"
    out.mkdir(parents=True)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, nargs="+", required=True)
    ap.add_argument("--metric", default="rmse")
    ap.add_argument("--results-dir", default=str(paths.BASELINE))
    a = ap.parse_args(argv)
    global RESULTS
    RESULTS = Path(a.results_dir)
    D = pd.concat([load(r) for r in a.runs], ignore_index=True)
    m = a.metric
    g = D.groupby(KEYS + ["run"], dropna=False)[m].agg(["mean", "std", "count"]).reset_index()
    wide = g.pivot_table(index=KEYS, columns="run", values="mean").reset_index()
    wide.columns = [f"{c}" if isinstance(c, str) else f"{m}_mean_run{c}" for c in wide.columns]
    out = next_dir()
    g.to_csv(out / "summary_long.csv", index=False)
    wide.to_csv(out / "summary_wide.csv", index=False)
    (out / "runs.json").write_text(json.dumps({int(r): D[D.run == r].desc.iloc[0] for r in a.runs}, indent=1))
    # figure: one x position per group, one marker per run (shape by model kind, shade by run)
    groups = list(dict.fromkeys(map(tuple, g[KEYS].astype(str).values)))
    fig, ax = plt.subplots(figsize=(max(7, 0.6 * len(groups)), 4.8))
    shades = np.linspace(1.0, 0.45, len(a.runs))
    for j, r in enumerate(a.runs):
        gr = g[g.run == r]
        for i, k in enumerate(groups):
            row = gr[(gr[KEYS].astype(str).values == np.array(k)).all(axis=1)]
            if row.empty:
                continue
            col, mk = STYLE["mlp" if k[0] == "mlp" or k[1] in ("0", "0.0") else "pinn"]
            ax.errorbar(i + 0.18 * (j - (len(a.runs) - 1) / 2), row["mean"].iloc[0], row["std"].fillna(0).iloc[0], color=col, marker=mk,
                        alpha=shades[j], capsize=2, ls="none", label=f"run {r}" if i == 0 else None)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([f"{k[0]} lam={k[1]}" + (f" nu_m={k[2]}" if k[2] not in ("", "nan") else "") + f" N={k[3]} s={k[4]}" + (f" {k[5]}" if k[5] not in ("", "nan") else "") + (f" {k[6]}" if k[6] not in ("", "nan") else "") for k in groups],
                       rotation=75, fontsize=6, ha="right")
    ax.set_yscale("log"); ax.set_ylabel(m)
    ax.set_title(f"Compare runs {a.runs}: {m}, mean +- std over seeds (lighter = earlier run in the list)", fontsize=9)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / f"compare_{m}.png", dpi=200); fig.savefig(out / f"compare_{m}.pdf")
    print(f"compare written to {out}")


if __name__ == "__main__":
    main()
