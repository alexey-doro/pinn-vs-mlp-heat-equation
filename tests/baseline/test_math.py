"""T1-T4, T7, T8, float64."""
import numpy as np
import pytest
import torch

from heatpinn import exact
from heatpinn import models
from heatpinn import profiles
from helpers import cfg_for, pde_residual_of, rand_xt, series_for

PROFILES = ["A", "B", "high_harmonic", "parabola"]


@pytest.mark.parametrize("ic", ["A", "B"])
def test_T1_exact_solution_residual(ic):
    cfg, s = series_for(ic)
    x, t = rand_xt(500)
    r = pde_residual_of(lambda a, b: exact.u_exact_torch(a, b, s), x, t, s.nu)
    assert r.abs().max() < 1e-10


def test_T2_polynomial_residual():
    nu = 0.05
    x, t = rand_xt(200, 1)
    r = pde_residual_of(lambda a, b: b + a ** 2, x, t, nu)
    assert (r - (1 - 2 * nu)).abs().max() < 1e-10            # = 0.9


@pytest.mark.parametrize("ic", PROFILES)
def test_T3_and_T7_initial_and_boundary_conditions(ic):
    """IC to 1e-12 for profiles with explicit coefficients; parabola only to ~series_tol pointwise (1e-8)."""
    cfg, s = series_for(ic)
    x = np.linspace(0, s.L, 201)
    ref = profiles.get_profile(ic).u0(x, s.L)
    ic_err = np.abs(exact.u_exact_np(x, np.zeros_like(x), s) - ref).max()
    assert ic_err < (1e-8 if ic == "parabola" else 1e-12)
    t = np.linspace(0, cfg["problem"]["T"], 101)
    assert np.abs(exact.u_exact_np(np.zeros_like(t), t, s)).max() < 1e-12
    assert np.abs(exact.u_exact_np(np.full_like(t, s.L), t, s)).max() < 1e-12


@pytest.mark.parametrize("ic", ["high_harmonic", "parabola"])
def test_T7_residual_of_every_profile(ic):
    cfg, s = series_for(ic)
    x, t = rand_xt(300, 3, T=1.0)
    t = t + 0.02                                  # keep away from t = 0 where parabola's tail has the largest modes
    r = pde_residual_of(lambda a, b: exact.u_exact_torch(a, b, s), x, t, s.nu)
    assert r.abs().max() < 1e-10


def test_T4_autograd_vs_finite_differences():
    cfg = cfg_for('train.dtype="float64"')
    model = models.make_model(cfg, 7)
    x, t = rand_xt(50, 5)
    xr = x.clone().requires_grad_(True)
    u = model(xr, t)
    u_x, = torch.autograd.grad(u, xr, torch.ones_like(u), create_graph=True)
    u_xx, = torch.autograd.grad(u_x, xr, torch.ones_like(u_x))
    h = 1e-4
    f = lambda xx: model(xx, t).detach()
    fd_x = (f(x + h) - f(x - h)) / (2 * h)
    fd_xx = (f(x + h) - 2 * f(x) + f(x - h)) / h ** 2
    rel = lambda a, b: (a - b).abs().max() / b.abs().max()
    assert rel(u_x.detach(), fd_x) < 1e-5
    assert rel(u_xx.detach(), fd_xx) < 1e-5


def test_T8_parabola_coefficients():
    """Numerical coefficients = 8 L^2/(n pi)^3 for odd n and 0 for even n (series_tol = 1e-9)."""
    cfg, s = series_for("parabola")
    n = s.n_all.astype(float)
    odd = s.n_all % 2 == 1
    ref = 8 * s.L ** 2 / (n * np.pi) ** 3
    assert np.abs((s.c_all[odd] - ref[odd]) / ref[odd]).max() < 1e-3        # relative; the last modes are ~1e-11 in size
    assert np.abs(s.c_all[:200][odd[:200]] / ref[:200][odd[:200]] - 1).max() < 1e-8
    assert np.abs(s.c_all[~odd]).max() < 1e-12
    assert s.u0_err < 1e-9 and s.K > 1000


def test_series_other_L():
    cfg, s = series_for("A", "problem.L=2.0")
    x = np.linspace(0, 2, 11)
    assert np.abs(exact.u_exact_np(x, 0 * x, s) - np.sin(np.pi * x / 2)).max() < 1e-14
