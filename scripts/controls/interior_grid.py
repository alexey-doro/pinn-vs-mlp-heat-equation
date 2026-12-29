"""Restricted-grid RMSE: the test grid P5 without t = 0, t = T, both boundaries and the training points P1, P4.

Writes results/controls/tables/{interior.csv, interior_pairs.csv, exact_reference_check.csv}. metrics.evaluate
is not changed.
"""
import numpy as np
import pandas as pd

import controls_common as C
from heatpinn import metrics


def interior_mask(P, L, T):
    """Boolean mask over the flattened test grid."""
    X, Tt = P["P5_x"].ravel(), P["P5_t"].ravel()
    known = set(zip(P["P1_x"], P["P1_t"])) | set(zip(P["P4_x"], P["P4_t"]))
    keep = (X > 0) & (X < L) & (Tt > 0) & (Tt < T)
    return keep & np.array([(x, t) not in known for x, t in zip(X, Tt)])


def main():
    rows = []
    for series in ("E2", "harmonic"):
        for cdir in sorted((C.run_dir(series) / "cases").iterdir()):
            model, case = C.load(cdir)
            P, pr = C.points(cdir), case["cfg"]["problem"]
            err = metrics.predict(model, P["P5_x"].ravel(), P["P5_t"].ravel()) - P["P5_u"].ravel()
            keep = interior_mask(P, pr["L"], pr["T"])
            rows.append(dict(series=series, id=case["id"], seed=case["seed"], variant=case["variant"], n=case["n_obs"],
                             sigma=case["sigma"], n_interior=int(keep.sum()), rmse=float(np.sqrt(np.mean(err ** 2))),
                             interior=float(np.sqrt(np.mean(err[keep] ** 2)))))
    df = pd.DataFrame(rows)
    pairs = df.pivot(index=["series", "n", "sigma", "seed"], columns="variant", values="interior").reset_index()
    pairs["pinn_wins"] = (pairs.pinn < pairs.mlp).astype(int)
    C.save_table(df, "interior.csv")
    C.save_table(pairs, "interior_pairs.csv")

    # the reference field of figure F2: profile A on the test grid against its closed form
    cdir = sorted((C.run_dir("E2") / "cases").iterdir())[0]
    P, pr = C.points(cdir), C.config(cdir)["problem"]
    closed = np.exp(-pr["nu"] * np.pi ** 2 * P["P5_t"]) * np.sin(np.pi * P["P5_x"])
    C.save_table(pd.DataFrame([dict(profile=pr["ic"], nu=pr["nu"], n_points=closed.size,
                                    max_abs_difference=float(np.abs(P["P5_u"] - closed).max()))]),
                 "exact_reference_check.csv")
    print(pairs.groupby("series").pinn_wins.agg(["sum", "size"]).to_string())


if __name__ == "__main__":
    main()
