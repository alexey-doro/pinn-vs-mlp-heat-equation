"""Signed sine coefficient of the rapidly decaying mode 24, network against exact solution (run_016).

a(t) = (2/L) int_0^L u(x,t) sin(n pi x / L) dx, trapezoidal rule. Writes results/controls/tables/{mode24.csv,
mode24_summary.csv}.
"""
import numpy as np
import pandas as pd

import controls_common as C
from heatpinn import exact
from heatpinn import metrics


def projection(u, x, n, L):
    return float(2.0 / L * np.trapezoid(u * np.sin(n * np.pi * x / L), x))


def main():
    opt = C.OPT["mode24"]
    n, rows = opt["mode"], []
    folder = C.run_dir("harmonic")
    for cdir in sorted((folder / "cases").iterdir()):
        model, case = C.load(cdir)
        model.double()                                     # projection of the stored weights in float64
        pr = case["cfg"]["problem"]
        s = exact.get_series(pr)
        c_n = float(s.c_all[s.n_all == n][0])
        x = np.linspace(0, pr["L"], opt["nx"])
        for t in opt["times"]:
            u = metrics.predict(model, x, np.full_like(x, t))
            rows.append(dict(seed=case["seed"], variant=case["variant"], t=t,
                             exact=c_n * np.exp(-pr["nu"] * (n * np.pi / pr["L"]) ** 2 * t),
                             predicted=projection(u, x, n, pr["L"])))
    df = pd.DataFrame(rows)
    C.save_table(df, "mode24.csv")

    cfg = C.config(sorted((folder / "cases").iterdir())[0])
    pr, nt = cfg["problem"], cfg["data"]["test_grid"][1]
    rmse = C.metrics_table(folder).groupby("variant").rmse.mean()
    summ = df[df.t == 0].groupby("variant", as_index=False).agg(
        seeds=("seed", "size"), exact=("exact", "first"), mean_predicted=("predicted", "mean"),
        min_predicted=("predicted", "min"), max_predicted=("predicted", "max"))
    summ["max_abs_over_exact"] = df[df.t == 0].assign(q=lambda d: d.predicted.abs() / d.exact).groupby("variant").q.max().values
    summ["rmse_mean"] = summ.variant.map(rmse)
    summ["decay_time"] = 1.0 / (pr["nu"] * (n * np.pi / pr["L"]) ** 2)
    summ["test_time_step"] = pr["T"] / (nt - 1)
    C.save_table(summ, "mode24_summary.csv")
    print(summ.to_string(index=False))


if __name__ == "__main__":
    main()
