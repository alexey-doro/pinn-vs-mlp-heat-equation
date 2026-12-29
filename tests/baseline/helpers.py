"""Shared helpers for the E0 tests. Tolerances below are test constants."""
import numpy as np
import torch

from heatpinn import config
from heatpinn import exact


def cfg_for(*sets):
    return config.load_config(None, list(sets))


def series_for(ic, *sets):
    """Series for a profile; parabola always uses series_tol = 1e-9."""
    extra = ['problem.series_tol=1e-9'] if ic == "parabola" else []
    cfg = cfg_for(f'problem.ic="{ic}"', *extra, *sets)
    return cfg, exact.get_series(cfg["problem"])


def pde_residual_of(fun, x, t, nu):
    """r = u_t - nu u_xx for a torch function fun(x, t) via autograd (float64)."""
    x = x.clone().requires_grad_(True)
    t = t.clone().requires_grad_(True)
    u = fun(x, t)
    u_t, u_x = torch.autograd.grad(u, (t, x), torch.ones_like(u), create_graph=True)
    u_xx, = torch.autograd.grad(u_x, x, torch.ones_like(u_x), create_graph=True)
    return u_t - nu * u_xx


def rand_xt(n, seed=0, T=1.0, L=1.0):
    g = np.random.default_rng(seed)
    return (torch.tensor(L * g.random(n), dtype=torch.float64), torch.tensor(T * g.random(n), dtype=torch.float64))
