"""Checks of the post-processing. Tolerances are test constants."""
import numpy as np
import pandas as pd
import pytest
import torch

import common as C
import e6  # noqa: E402
from heatpinn import exact
from heatpinn import metrics
import amplitude as post_amplitude
import bounds as post_bounds
import wrong_physics as post_e7
import energy as post_energy
import gradients as post_gradients

PROBLEM = {"nu": 0.05, "L": 1.0, "T": 1.0, "ic": "A", "ic_expr": "", "series_tol": 1e-10}
RUNS = ("run_004", "run_008", "run_009", "run_010")


def sample():
    """A few saved models, among them two with a violated original bound."""
    rows = [r for r in C.registry() if r["run"] in RUNS and r["seed"] == 42]
    return [next(r for r in rows if r["run"] == run and r["w_pde"] > 0) for run in RUNS]


def series():
    return exact.get_series(PROBLEM)


def u_star(x, t):
    return exact.u_exact_torch(x, t, series())


def u_with_traces(x, t):
    """Exact solution plus a perturbation with non-zero boundary errors."""
    return u_star(x, t) + 0.02 * (1 + t) + 0.01 * x * t + 0.01 * torch.sin(2 * np.pi * x) * t


def test_output_is_restricted_to_stage2():
    with pytest.raises(PermissionError):
        C.safe_out(C.ROOT / "results" / "x.csv")


@pytest.mark.parametrize("row", sample(), ids=lambda r: r["run"])
def test_float32_rmse_and_series1_bound_are_reproduced(row):
    model, case = C.load(row, torch.float32)
    P = C.points(row)
    err = metrics.predict(model, P["P5_x"].ravel(), P["P5_t"].ravel()) - P["P5_u"].ravel()
    old = pd.read_csv(C.paths.run_dir(C.paths.BASELINE, row["run"]) / "metrics.csv").set_index("id").loc[row["id"]]
    assert np.isclose(np.sqrt(np.mean(err ** 2)), old.rmse, rtol=1e-6)
    saved = pd.read_csv(C.paths.run_dir(C.paths.BASELINE, row["run"]) / "e6" / "e6_summary.csv").set_index("id").loc[row["id"]]
    a = e6.analyse(model, case["cfg"]["problem"], 200, 201, C.series_of(case))
    assert np.isclose(a["B"][-1], saved.B_T, rtol=1e-4)
    own = post_bounds.bounds(C.grid_fields(C.load(row)[0], 1.0, 1.0, 201), C.series_of(case))
    assert np.isclose(own["B"]["original"][-1], saved.B_T, rtol=1e-2)


def test_exact_solution_has_zero_error_and_balanced_energy():
    g = C.grid_fields(u_star, 1.0, 1.0, 201)
    res = post_bounds.bounds(g, series())
    assert res["e"].max() < 1e-14 and max(res["B"][b].max() for b in post_bounds.BOUNDS) < 1e-12
    bal = post_energy.balance(g, series())
    assert np.abs(bal["defect"]).max() < 1e-4 and np.abs(bal["R"]).max() < 1e-12 and bal["dE"].max() < 0
    X, T = np.meshgrid(np.linspace(0, 1, 101), np.linspace(0, 1, 101), indexing="ij")
    u = exact.u_exact_np(X, T, series())
    assert np.isclose(np.mean(u * u) / np.mean(u ** 2), 1.0)


def test_lifted_bounds_hold_when_the_boundary_error_is_not_zero():
    res = post_bounds.bounds(C.grid_fields(u_with_traces, 1.0, 1.0, 401), series())
    for name in ("simple", "lift", "lift_exp"):
        assert (res["e"] - res["B"][name]).max() < 1e-8, name
    g0 = res["g"][0]
    assert np.allclose(g0, 0.02 * (1 + res["t"]), atol=1e-12)


def test_original_bound_fails_only_because_of_the_boundary():
    """e = 0.02 (x^2 + 2 nu t) solves the heat equation (r = 0) but is not zero on the boundary."""
    g = C.grid_fields(lambda x, t: u_star(x, t) + 0.02 * (x ** 2 + 0.1 * t), 1.0, 1.0, 401)
    res = post_bounds.bounds(g, series())
    assert (res["e"] - res["B"]["original"]).max() > 1e-3
    for name in ("simple", "lift", "lift_exp"):
        assert (res["e"] - res["B"][name]).max() < 1e-8, name


def test_exponential_convolution():
    t = np.linspace(0, 2, 2001)
    assert np.allclose(post_bounds.exp_convolution(np.ones_like(t), t, 0.5), 2 * (1 - np.exp(-0.5 * t)), atol=1e-6)


def test_energy_identity_with_boundary_terms():
    bal = post_energy.balance(C.grid_fields(u_with_traces, 1.0, 1.0, 801), series())
    assert np.abs(bal["defect"]).max() < 1e-5 and np.abs(bal["B"]).max() > 1e-4


def test_e7_closed_formula_and_residual_identity():
    x = np.linspace(0, 1, 2001)
    X, T = np.meshgrid(x, x, indexing="ij")
    for nu_m in (0.03, 0.049, 0.1):
        sq = (post_e7.u_wrong(X, T, nu_m) - post_e7.u_wrong(X, T, 0.05)) ** 2
        numeric = np.sqrt(np.trapezoid(np.trapezoid(sq, x, axis=0), x))
        assert np.isclose(post_e7.rmse_closed(nu_m, 0.05), numeric, rtol=1e-5)
    assert post_e7.rmse_closed(0.05, 0.05) == 0.0
    _, u_t, _, u_xx = C.fields(u_with_traces, np.linspace(0, 1, 50), np.linspace(0, 1, 50))
    r_m, r_s = u_t - 0.07 * u_xx, u_t - 0.05 * u_xx
    assert np.abs(r_s - r_m - (0.07 - 0.05) * u_xx).max() < 1e-12


def noisy_points(sigma):
    g = np.random.default_rng(0)
    x, t = g.random(30), g.random(30)
    u = exact.u_exact_np(x, t, series())
    xb, tb = np.r_[np.zeros(5), np.ones(5)], np.r_[np.linspace(0, 1, 5), np.linspace(0, 1, 5)]
    return {"P1_x": x, "P1_t": t, "P1_u_true": u, "P1_y": u + sigma * g.standard_normal(30),
            "P2_x": np.linspace(0, 1, 20), "P2_u": np.sin(np.pi * np.linspace(0, 1, 20)), "P3_x": xb, "P3_t": tb,
            "P4_x": g.random(100), "P4_t": g.random(100)}


def test_two_parameter_fit():
    tr = {"w_data": 1.0, "w_ic": 1.0, "w_bc": 1.0, "w_pde": 10.0}
    a, b, loss, grad = post_amplitude.two_param_fit(noisy_points(0.0), tr, 0.05, 0.05, 500)
    assert np.isclose(a, 1, atol=1e-7) and np.isclose(b, 0.05 * np.pi ** 2, atol=1e-7) and loss < 1e-12
    P = noisy_points(0.05)                              # for fixed b the loss is quadratic in a: closed-form check
    a, b, loss, grad = post_amplitude.two_param_fit(P, tr, 0.05, 0.05, 500)
    shape = lambda x, t: np.exp(-b * t) * np.sin(np.pi * x)
    d, ic, col = shape(P["P1_x"], P["P1_t"]), np.sin(np.pi * P["P2_x"]), shape(P["P4_x"], P["P4_t"])
    num = np.mean(P["P1_y"] * d) + np.mean(ic * ic)
    den = np.mean(d * d) + np.mean(ic * ic) + np.mean(shape(P["P3_x"], P["P3_t"]) ** 2) \
        + 10.0 * (0.05 * np.pi ** 2 - b) ** 2 * np.mean(col ** 2)
    assert np.isclose(a, num / den, rtol=1e-7) and grad < 1e-7
    # with the exact decay rate the minimiser is the analytical one-parameter amplitude
    an = post_amplitude.analytical_a(P, 1.0, 1.0, 0.05)
    big = dict(tr, w_pde=1e8)
    assert np.isclose(post_amplitude.two_param_fit(P, big, 0.05, 0.05, 500)[0], an["a_analytical"], rtol=1e-5)


def test_cosine_with_zero_gradient_is_undefined():
    assert np.isnan(post_gradients.cosine(torch.zeros(3), torch.ones(3)))
    assert np.isclose(post_gradients.cosine(torch.ones(3), -torch.ones(3)), -1)


def test_simpson_weights_integrate_cubics_exactly():
    x = np.linspace(0, 1, 11)
    assert np.isclose(C.weights(11, 0.1, "simpson") @ x ** 3, 0.25)
    assert np.isclose(C.weights(11, 0.1) @ x, 0.5)
