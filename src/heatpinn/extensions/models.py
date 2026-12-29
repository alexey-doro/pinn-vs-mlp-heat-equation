"""Hard-constraint wrappers and a trainable diffusion coefficient."""
import math

import torch
from torch import nn

from heatpinn.extensions import config as config2  # noqa: F401
from heatpinn import exact
from heatpinn import models


class Ansatz(nn.Module):
    """u = lift(x) + factor(x, t) * N(x, t), with N the series-1 MLP (same initial weights).

    u0 is the sine series of the profile at t = 0 (exact for A, B, high_harmonic).
    """

    def __init__(self, net, kind, series, L, T):
        super().__init__()
        self.net_u, self.kind, self.series, self.L, self.T = net, kind, series, float(L), float(T)

    def u0(self, x):
        return exact.u_exact_torch(x, torch.zeros_like(x), self.series)

    def forward(self, x, t):
        n = self.net_u(x, t)
        bubble = (x / self.L) * (1.0 - x / self.L)
        if self.kind == "hard_ic_bc":
            return self.u0(x) + (t / self.T) * bubble * n
        if self.kind == "hard_ic":
            return self.u0(x) + (t / self.T) * n
        return bubble * n                                                  # hard_bc


def base_net(model):
    """The MLP inside a model; only its state_dict is saved, in the series-1 format."""
    return model.net_u if isinstance(model, Ansatz) else model


def wrap(net, cfg):
    kind = cfg["suite"]["s2"]["ansatz"]
    if kind == "none":
        return net
    pr = cfg["problem"]
    return Ansatz(net, kind, exact.get_series(pr), pr["L"], pr["T"])


def make_model(cfg, seed):
    return wrap(models.make_model(cfg, seed), cfg)


class Nu(nn.Module):
    """nu = softplus(eta) + eps."""

    def __init__(self, nu_init, eps, dtype):
        super().__init__()
        self.eps = float(eps)
        self.eta = nn.Parameter(torch.tensor(math.log(math.expm1(nu_init - eps)), dtype=dtype))

    def forward(self):
        return nn.functional.softplus(self.eta) + self.eps
