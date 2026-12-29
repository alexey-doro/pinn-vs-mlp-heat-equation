"""Point sets of series 2: series-1 sets P1-P8 plus nested / refreshed collocation, noisy validation PV
and the independent test set PT. New generators are default_rng([seed, set_id]) with set_id >= 101.
"""
import copy

import numpy as np

from heatpinn.extensions import config as config2  # noqa: F401
from heatpinn import data
from heatpinn import exact

ID = {"colloc_extra": 101, "resample": 102, "val_xt": 103, "val_noise": 104, "test_new": 105}


def _rng(seed, name):
    return np.random.default_rng([int(seed), ID[name]])


def _xt(rng, n, L, t_range, power=1.0):
    """n points, drawn pair by pair so that a longer draw starts with the shorter one."""
    u = data._open_unit(rng, 2 * n).reshape(n, 2)
    return L * u[:, 0], data._warp(u[:, 1], *t_range, power)


def build_points(cfg, seed, n_obs, sigma, grid, s):
    s2, d, L, T = cfg["suite"]["s2"], cfg["data"], cfg["problem"]["L"], cfg["problem"]["T"]
    n_r, base = d["n_colloc"], s2["colloc_base"]
    if s2["colloc_nested"]:
        cfg_base = copy.deepcopy(cfg)
        cfg_base["data"]["n_colloc"] = base
        P = data.build_points(cfg_base, seed, n_obs, sigma, grid, s)
        if n_r <= base:
            P["P4_x"], P["P4_t"] = P["P4_x"][:n_r], P["P4_t"][:n_r]
        else:
            x, t = _xt(_rng(seed, "colloc_extra"), n_r - base, L, d["colloc_t_range"], d["time_warp_power_colloc"])
            P["P4_x"], P["P4_t"] = np.r_[P["P4_x"], x], np.r_[P["P4_t"], t]
    else:
        P = data.build_points(cfg, seed, n_obs, sigma, grid, s)
    if s2["n_val"] > 0:                     # noisy observations from the same time window as the training data
        x, t = _xt(_rng(seed, "val_xt"), s2["n_val"], L, d["obs_t_range"])
        eps = _rng(seed, "val_noise").standard_normal(x.size)
        u = exact.u_exact_np(x, t, s)
        P.update(PV_x=x, PV_t=t, PV_u_true=u, PV_y=u + sigma * eps)
    x, t = _xt(_rng(seed, "test_new"), s2["n_test_new"], L, (0.0, T))
    P.update(PT_x=x, PT_t=t, PT_u=exact.u_exact_np(x, t, s))
    return P


class Resampler:
    """Fresh uniform collocation points for colloc_strategy = 'every_k'."""

    def __init__(self, cfg, seed):
        self.cfg, self.rng, self.draws = cfg, _rng(seed, "resample"), 0

    def draw(self):
        d = self.cfg["data"]
        self.draws += 1
        return _xt(self.rng, d["n_colloc"], self.cfg["problem"]["L"], d["colloc_t_range"], d["time_warp_power_colloc"])
