"""I22: which sine modes can be told apart from the measured points. Linear algebra only.

A_{i,n} = exp(-nu (n pi / L)^2 t_i) sin(n pi x_i / L). Numerical rank: singular values above
max(rows, cols) * eps * s_max. "Above noise": singular values above the noise level (unit coefficient scale).
"""
import json

import numpy as np
import pandas as pd

import common as C


def design(x, t, modes, nu, L):
    k = np.asarray(modes) * np.pi / L
    return np.exp(-nu * np.outer(t, k ** 2)) * np.sin(np.outer(x, k))


def analyse(A, modes, sigma):
    s = np.linalg.svd(A, compute_uv=False)
    thr = max(A.shape) * np.finfo(float).eps * s[0]
    rank = int((s > thr).sum())
    full = rank == A.shape[1]
    std = np.full(A.shape[1], np.nan)
    if full:
        _, sv, vt = np.linalg.svd(A, full_matrices=False)
        std = sigma * np.sqrt((vt.T ** 2 / sv ** 2).sum(1))          # sigma sqrt(diag (A^T A)^-1)
    return s, {"rank": rank, "rank_threshold": thr, "null_space_dim": A.shape[1] - rank, "full_column_rank": full,
               "s_max": s[0], "s_min": s[-1] if len(s) == A.shape[1] else 0.0,
               "condition_number": s[0] / s[-1] if full else np.nan,
               "n_singular_above_noise": int((s > sigma).sum()),
               "max_coeff_std_at_noise": np.nanmax(std) if full else np.nan,
               "worst_mode": int(np.asarray(modes)[np.nanargmax(std)]) if full else np.nan}


def layouts():
    """One entry per distinct set of measurement points: sensor grids of run_012, random N = 20, 50 of run_004."""
    out, seen = [], set()
    for r in C.registry():
        if not (r["run"] == "run_012" or (r["run"] == "run_004" and r["n_obs"] in (20, 50))):
            continue
        P = C.points(r)
        key = (P["P1_x"].tobytes(), P["P1_t"].tobytes())
        if key in seen:
            continue
        seen.add(key)
        kind = f"sensors {r['grid']}" if r["grid"] else f"random N={r['n_obs']}"
        out.append({"layout": kind, "seed": r["seed"] if not r["grid"] else "", "x": P["P1_x"], "t": P["P1_t"]})
    return out


def main():
    o = C.OPT["sensors"]
    cfg = json.loads((C.case_path(C.registry()[0]) / "config.json").read_text())["cfg"]
    nu, L = cfg["problem"]["nu"], cfg["problem"]["L"]
    sets = {f"1..{K}": list(range(1, K + 1)) for K in o["harmonics"]}
    sets.update({f"profile {k}": v for k, v in o["profile_modes"].items()})
    obs, sing = [], []
    for lay in layouts():
        x, t = lay["x"], lay["t"]
        head = {"layout": lay["layout"], "seed": lay["seed"], "n_points": x.size,
                "n_distinct_x": np.unique(x).size, "n_distinct_t": np.unique(t).size}
        for part, m in (("all", np.ones(t.size, bool)), ("early t<split", t < o["split_time"]),
                        ("late t>=split", t >= o["split_time"])):
            for name, modes in sets.items():
                A = design(x[m], t[m], modes, nu, L)
                s, res = analyse(A, modes, o["noise_sigma"])
                norms = np.linalg.norm(A, axis=0)
                obs.append({**head, "times": part, "n_used": int(m.sum()), "mode_set": name, "n_modes": len(modes), **res,
                            "min_column_norm": norms.min(), "column_norm_highest_mode": norms[-1]})
                if part == "all":
                    sing += [{**head, "mode_set": name, "index": i + 1, "singular_value": v} for i, v in enumerate(s)]
    obs, sing = pd.DataFrame(obs), pd.DataFrame(sing)
    C.save_table(obs, "sensor_observability.csv")
    C.save_table(sing, "sensor_singular_values.csv")

    plt = C.pyplot()
    fig, axs = plt.subplots(1, 4, figsize=(14, 3.3), sharey=True)
    for ax, name in zip(axs, [f"1..{K}" for K in o["harmonics"]]):
        d = sing[(sing.mode_set == name) & ((sing.seed == "") | (sing.seed == 42))]
        for lay, g in d.groupby("layout"):
            ax.semilogy(g["index"], np.maximum(g.singular_value, 1e-18), marker="o", ms=3, lw=1, label=lay)
        ax.axhline(o["noise_sigma"], color="gray", ls=":", lw=1)
        ax.set_title(f"modes {name}"); ax.set_xlabel("index")
    axs[0].set_ylabel("singular value (floor 1e-18)"); axs[0].legend(fontsize=7)
    C.save_fig(fig, "G22_sensor_singular_values")

    cols = ["layout", "seed", "mode_set", "rank", "null_space_dim", "condition_number", "n_singular_above_noise",
            "max_coeff_std_at_noise"]
    print(obs[(obs.times == "all") & (obs.seed.astype(str).isin(["", "42"]))][cols].to_string(index=False))


if __name__ == "__main__":
    main()
