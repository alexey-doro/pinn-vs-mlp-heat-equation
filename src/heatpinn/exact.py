"""Exact solution of u_t = nu u_xx, u(0,t) = u(L,t) = 0, numpy and torch versions.

u(x,t) = sum_n c_n exp(-nu (n pi/L)^2 t) sin(n pi x / L)
"""
from dataclasses import dataclass

import functools
import json

import numpy as np
import torch

from heatpinn import profiles

K_MAX_DEFAULT = 2000
_PRUNE = 1e-14          # coefficients below _PRUNE * max|c| are numerical zeros (e.g. even n of parabola)
_CHUNK = 2_000_000      # max (points x terms) per block when evaluating


class PreflightError(RuntimeError):
    pass


@dataclass
class Series:
    nu: float
    L: float
    n: np.ndarray            # retained mode numbers
    c: np.ndarray            # their coefficients (float64)
    K: int                   # highest mode used
    n_all: np.ndarray        # all computed modes 1..K (before pruning), for tests
    c_all: np.ndarray
    u0_err: float            # L2 error ||S_K(.,0) - u0||_{L2(0,L)}
    profile: profiles.Profile


def build_series(problem, K_max=K_MAX_DEFAULT):
    """Build the series for the [problem] section; all in float64."""
    nu, L, tol = float(problem["nu"]), float(problem["L"]), float(problem["series_tol"])
    try:
        prof = profiles.get_profile(problem["ic"], problem.get("ic_expr", ""))
    except profiles.UnsafeExpressionError as e:
        raise PreflightError(f"problem.ic_expr rejected by the safe parser: {e}") from e
    # boundary compatibility u0(0) = u0(L) = 0
    ends = prof.u0(np.array([0.0, L]), L)
    if np.max(np.abs(ends)) > 1e-12:
        raise PreflightError(f"u0(0) = {ends[0]:.3e}, u0(L) = {ends[1]:.3e}; both must be 0 (homogeneous BC)")
    if prof.explicit is not None:
        d = prof.explicit(L)
        K = max(d)
        n_all = np.arange(1, K + 1)
        c_all = np.array([d.get(int(k), 0.0) for k in n_all])
    else:
        c_full = profiles.numeric_coefficients(prof.u0, L, K_max)
        # smallest K whose computed tail (L/2 * sum c_n^2, Parseval) is below tol/2; else K_max
        tail = np.sqrt(L / 2 * np.cumsum((c_full ** 2)[::-1])[::-1])   # tail[k] = sum over n >= k+1
        ok = np.where(tail < 0.5 * tol)[0]   # factor 0.5: margin for the part beyond K_max
        K = int(ok[0]) if len(ok) else K_max
        K = max(K, 1)
        n_all, c_all = np.arange(1, K + 1), c_full[:K]
    keep = np.abs(c_all) > _PRUNE * np.max(np.abs(c_all))
    s = Series(nu, L, n_all[keep], c_all[keep], int(n_all[-1]), n_all, c_all, np.nan, prof)
    # direct check of the series against u0 on a fine grid
    xg = np.linspace(0.0, L, 20001)
    err = np.sqrt(np.trapezoid((u_exact_np(xg, np.zeros_like(xg), s) - prof.u0(xg, L)) ** 2, xg))
    s.u0_err = float(err)
    if err >= tol:
        raise PreflightError(f"series with K = {s.K} terms reproduces u0 with L2 error {err:.3e} >= series_tol = {tol:.1e} "
                             f"(K_max = {K_max}); relax problem.series_tol or choose a smoother profile")
    return s


def u_exact_np(x, t, s):
    """Vectorised exact solution (numpy, float64); x, t broadcast against each other."""
    x, t = np.broadcast_arrays(np.asarray(x, np.float64), np.asarray(t, np.float64))
    shape = x.shape
    xf, tf = x.ravel(), t.ravel()
    out = np.empty(xf.size)
    step = max(1, _CHUNK // len(s.n))
    k = s.n * np.pi / s.L                                           # wave numbers n pi / L
    for i in range(0, xf.size, step):
        xs, ts = xf[i:i + step, None], tf[i:i + step, None]
        out[i:i + step] = (s.c * np.exp(-s.nu * k ** 2 * ts) * np.sin(k * xs)).sum(axis=1)
    return out.reshape(shape)


def u_exact_torch(x, t, s):
    """Same as u_exact_np but as a differentiable torch expression (dtype/device of x)."""
    x, t = torch.broadcast_tensors(x, t)
    k = torch.as_tensor(s.n * np.pi / s.L, dtype=x.dtype, device=x.device)
    c = torch.as_tensor(s.c, dtype=x.dtype, device=x.device)
    return (c * torch.exp(-s.nu * k ** 2 * t[..., None]) * torch.sin(k * x[..., None])).sum(dim=-1)


def u0_exact_np(x, s):
    """Initial condition u0 (the profile itself, not the truncated series)."""
    return s.profile.u0(np.asarray(x, np.float64), s.L)


@functools.lru_cache(maxsize=16)
def _series_cached(problem_json):
    return build_series(json.loads(problem_json))


def get_series(problem):
    """build_series with a per-process cache keyed by the [problem] section (parabola takes ~1 s to build)."""
    return _series_cached(json.dumps(problem, sort_keys=True))
