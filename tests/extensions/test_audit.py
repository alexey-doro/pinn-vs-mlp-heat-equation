"""Checks that the baseline tests (tests/baseline) do not cover. float64; tolerances are test constants."""
import numpy as np
import torch

from heatpinn import config
from heatpinn import data
from heatpinn import exact
from heatpinn import metrics
from heatpinn import models
from heatpinn import train


def setup(*sets, n_obs=20, sigma=0.05):
    cfg = config.load_config(None, ['train.dtype="float64"', *sets])
    s = exact.get_series(cfg["problem"])
    return cfg, s, data.build_points(cfg, 42, n_obs, sigma, None, s)


def test_train_residual_of_polynomial():
    """train.residual (the function used in training) on v = t + x^2 with nu = 0.05 gives 0.9."""
    g = np.random.default_rng(0)
    x, t = torch.tensor(g.random(100)), torch.tensor(g.random(100))
    r = train.residual(lambda a, b: b + a ** 2, x, t, 0.05)
    assert (r - 0.9).abs().max() < 1e-12


def test_first_and_second_derivatives_of_exact_A():
    """autograd u_t, u_x, u_xx of the series solution agree with the closed form for profile A."""
    cfg, s, _ = setup()
    g = np.random.default_rng(1)
    x = torch.tensor(g.random(100), requires_grad=True)
    t = torch.tensor(g.random(100), requires_grad=True)
    u = exact.u_exact_torch(x, t, s)
    u_t, u_x = torch.autograd.grad(u, (t, x), torch.ones_like(u), create_graph=True)
    u_xx, = torch.autograd.grad(u_x, x, torch.ones_like(u_x))
    decay = torch.exp(-s.nu * np.pi ** 2 * t)
    assert (u_t + s.nu * np.pi ** 2 * u).abs().max() < 1e-12
    assert (u_x - np.pi * decay * torch.cos(np.pi * x)).abs().max() < 1e-12
    assert (u_xx + np.pi ** 2 * u).abs().max() < 1e-12


def test_time_derivative_of_network_vs_finite_differences():
    cfg, _, _ = setup()
    model = models.make_model(cfg, 7)
    g = np.random.default_rng(2)
    x, t = torch.tensor(g.random(50)), torch.tensor(g.random(50), requires_grad=True)
    u = model(x, t)
    u_t, = torch.autograd.grad(u, t, torch.ones_like(u))
    h = 1e-5
    fd = ((model(x, t + h) - model(x, t - h)) / (2 * h)).detach()
    assert (u_t - fd).abs().max() / fd.abs().max() < 1e-6


def test_each_loss_term_is_the_mean_over_its_own_points():
    cfg, _, P = setup()
    model = models.make_model(cfg, 42)
    D = train._tensors(P, torch.float64)
    T = train.loss_terms(model, D, cfg["train"], 0.05, True)
    for key, (x, t, y) in (("data", D["data"]), ("ic", D["ic"]), ("bc", D["bc"])):
        with torch.no_grad():
            assert abs(float(T[key]) - float(((model(x, t) - y) ** 2).sum()) / x.numel()) < 1e-14
    r = train.residual(model, *D["pde"], 0.05, create_graph=False)
    assert abs(float(T["pde"].detach()) - float((r.detach() ** 2).sum()) / r.numel()) < 1e-14
    w = dict(cfg["train"], w_data=2.0, w_ic=3.0, w_bc=5.0, w_pde=7.0)
    want = 2 * T["data"] + 3 * T["ic"] + 5 * T["bc"] + 7 * T["pde"]
    assert abs(float(train.total_loss(T, w).detach()) - float(want.detach())) < 1e-12


def test_rmse_and_relative_l2():
    e = metrics._errs(np.array([3.0, -4.0]), np.array([6.0, 8.0]))
    assert np.isclose(e["rmse"], np.sqrt(12.5)) and e["max_err"] == 4.0 and np.isclose(e["rel_l2"], 0.5)


def test_e5_windows_partition_the_time_axis():
    t = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    a, b = metrics.window_mask(t, 0.0, 0.5, 1.0), metrics.window_mask(t, 0.5, 1.0, 1.0)
    assert np.array_equal(a, [True, True, False, False, False]) and np.array_equal(b, ~a)


def test_interior_test_and_validation_points_are_not_training_points():
    """P5 is a closed grid, so only its interior is compared; its edges share corner points with P2/P3."""
    _, _, P = setup(n_obs=200, sigma=0.0)
    pts = lambda x, t: set(zip(np.ravel(x).tolist(), np.ravel(t).tolist()))
    fit = pts(P["P1_x"], P["P1_t"]) | pts(P["P4_x"], P["P4_t"])
    assert not fit & pts(P["P5_x"][1:-1, 1:-1], P["P5_t"][1:-1, 1:-1])
    assert not fit & pts(P["P7_x"], P["P7_t"])
    assert not pts(P["P6_x"], P["P6_t"]) & pts(P["P7_x"], P["P7_t"])


def test_noise_is_standard_normal_scaled_by_sigma():
    _, _, P = setup(n_obs=200, sigma=0.05)
    assert np.allclose(P["P1_y"] - P["P1_u_true"], 0.05 * P["P1_eps"])
    assert abs(P["P1_eps"].mean()) < 0.25 and abs(P["P1_eps"].std() - 1) < 0.25


def test_assumptions_behind_series2_data_generation():
    """Collocation sets of different size are NOT nested; observation sets are, for any N."""
    _, _, a = setup("data.n_colloc=500")
    _, _, b = setup("data.n_colloc=1000")
    assert np.array_equal(a["P4_x"], b["P4_x"][:500]) and not np.array_equal(a["P4_t"], b["P4_t"][:500])
    sets = {n: setup(n_obs=n)[2] for n in (5, 20, 500)}
    for k in ("P1_x", "P1_t", "P1_eps"):
        assert np.array_equal(sets[5][k], sets[500][k][:5]) and np.array_equal(sets[20][k], sets[500][k][:20])
