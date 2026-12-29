"""I23: sine-mode analysis of the E4 models (profile B: modes 1 and 3). No training.

a_n(t) = 2/L int u sin(n pi x / L) dx. Parseval: ||e(t)||^2 = L/2 sum_{n<=K} e_n^2 + remainder beyond K.
"""
import numpy as np
import pandas as pd

import common as C
from heatpinn import metrics


def modes(model, L, T, K, nx, nt):
    x, t = np.linspace(0, L, nx), np.linspace(0, T, nt)
    X, Tt = np.meshgrid(x, t, indexing="ij")
    u = metrics.predict(model, X, Tt)
    n = np.arange(1, K + 1)
    S = np.sin(np.outer(x, n) * np.pi / L)
    wx = C.weights(nx, x[1] - x[0])
    return t, x, wx, u, 2.0 / L * (S * wx[:, None]).T @ u                # (K, nt)


def one_model(row):
    model, case = C.load(row)
    s, pr = C.series_of(case), case["cfg"]["problem"]
    L, T, o = s.L, pr["T"], C.OPT["spectral"]
    rows, curves = [], None
    for nx in o["nx"]:
        for K in o["harmonics"]:
            t, x, wx, u, a = modes(model, L, T, K, nx, o["nt"])
            ue, _, _ = C.exact_fields(s, x, t)
            ex = np.zeros_like(a)
            for n, c in zip(s.n, s.c):
                ex[n - 1] = c * np.exp(-s.nu * (n * np.pi / L) ** 2 * t)
            e_n, err2 = a - ex, wx @ (u - ue) ** 2
            integ = lambda f: float(np.trapezoid(f, t))
            mode = lambda n: L / 2 * e_n[n - 1] ** 2
            spur = [n for n in range(1, K + 1) if n not in (1, 3)]
            total = integ(err2)
            beyond = integ(err2 - L / 2 * (e_n ** 2).sum(0))
            row_ = {**C.keys(row), "nx": nx, "K": K, "err_l2_xt": np.sqrt(total)}
            for n in (1, 3):
                rel = np.abs(e_n[n - 1]) / np.abs(ex[n - 1])
                row_.update({f"a{n}_err_max": np.abs(e_n[n - 1]).max(), f"a{n}_err_T": e_n[n - 1, -1],
                             f"a{n}_err_l2t": np.sqrt(integ(e_n[n - 1] ** 2)), f"a{n}_rel_err_max": rel.max()})
            row_.update(spurious_energy=integ(L / 2 * (a[[n - 1 for n in spur]] ** 2).sum(0)),
                        frac_mode1=integ(mode(1)) / total, frac_mode3=integ(mode(3)) / total,
                        frac_other_to_K=integ(sum(mode(n) for n in spur)) / total, frac_beyond_K=beyond / total,
                        parseval_remainder_min=float((err2 - L / 2 * (e_n ** 2).sum(0)).min()))
            rows.append(row_)
            if nx == o["nx"][-1] and K == o["harmonics"][-1]:
                curves = {**C.keys(row), "t": t, "e1": e_n[0], "e3": e_n[2]}
    return rows, curves


def main():
    res = C.pmap(one_model, [r for r in C.registry() if r["run"] == "run_011"])
    df = pd.DataFrame([r for o in res for r in o[0]])
    C.save_table(df, "spectral_analysis.csv")

    plt = C.pyplot()
    fig, axs = plt.subplots(2, 2, figsize=(9, 5.5), sharex=True)
    for _, c in res:
        row = 0 if c["n_obs"] == 20 else 1
        color = C.STYLE["PINN" if c["w_pde"] > 0 else "MLP"]
        label = ("PINN" if c["w_pde"] > 0 else "MLP") if c["seed"] == 42 else None
        for ax, key in zip(axs[row], ("e1", "e3")):
            ax.semilogy(c["t"], np.maximum(np.abs(c[key]), 1e-8), lw=1, color=color, label=label)
            ax.set_title(f"N={c['n_obs']}: |error of mode {key[1]}|, every seed")
    for ax in axs[1]:
        ax.set_xlabel("t")
    axs[0, 0].legend(); fig.tight_layout()
    C.save_fig(fig, "G23_fourier_mode_errors")

    d = df[(df.nx == df.nx.max()) & (df.K == df.K.max())]
    cols = ["a1_err_max", "a3_err_max", "frac_mode1", "frac_mode3", "frac_other_to_K", "frac_beyond_K", "err_l2_xt"]
    print(d.groupby(["n_obs", "variant"])[cols].mean().to_string(float_format=lambda v: f"{v:.4g}"))
    conv = df.groupby(["run", "id", "nx"]).frac_beyond_K.first()
    print(df.pivot_table(index="K", columns="nx", values="frac_beyond_K").to_string())


if __name__ == "__main__":
    main()
