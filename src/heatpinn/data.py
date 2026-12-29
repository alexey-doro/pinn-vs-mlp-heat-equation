"""Point sets P1-P8, preflight and a small CLI to print them.

All randomness comes from independent numpy Generators derived from (seed, set id),
so changing one set (e.g. obs_layout) never changes another, and parallel workers share no RNG state.
"""
import argparse
import sys

import numpy as np

from heatpinn import config as cfgmod
from heatpinn import exact

# set ids for the per-set generators
_ID = {"obs_x": 1, "obs_t": 2, "obs_noise": 3, "colloc": 4, "resid": 6, "valid": 7}
N_POOL_MIN = 200       # size of the nested random observation pool


def _rng(seed, set_id, *extra):
    return np.random.default_rng([int(seed), int(set_id), *map(int, extra)])


def _open_unit(rng, n):
    """Uniform on the open interval (0,1): redraw exact zeros."""
    u = rng.random(n)
    while np.any(u == 0.0):
        bad = u == 0.0
        u[bad] = rng.random(int(bad.sum()))
    return u


def _warp(s, lo, hi, p):
    """Time map t = t_lo + (t_hi - t_lo) s^p, s in [0,1]; stays inside [lo, hi]."""
    return lo + (hi - lo) * np.asarray(s) ** p


# ---------------------------------------------------------------- P1: observations
def sensor_positions(d, S):
    """x_k = k L/(S+1), k = 1..S, or the explicit list `sensor_x`."""
    if d["sensor_x"]:
        if len(d["sensor_x"]) != S:
            raise ValueError(f"sensor_x has {len(d['sensor_x'])} entries but sensor grid requires S = {S}")
        return np.asarray(d["sensor_x"], float)
    return np.arange(1, S + 1) * L_of(d) / (S + 1)


def L_of(d):
    return d["_L"]          # injected by build_points


def observations(cfg, seed, n_obs, sigma, grid, s):
    """Return x, t, u_true, eps, y for layout 'random' (first n_obs of the pool) or 'sensors' (S x M grid)."""
    d, L = cfg["data"], cfg["problem"]["L"]
    lo, hi = d["obs_t_range"]
    if d["obs_layout"] == "random":
        pool = max(N_POOL_MIN, max(d["n_obs_list"]), n_obs)
        x = L * _open_unit(_rng(seed, _ID["obs_x"]), pool)
        t = lo + (hi - lo) * _open_unit(_rng(seed, _ID["obs_t"]), pool)      # generated inside the window
        eps = _rng(seed, _ID["obs_noise"]).standard_normal(pool)               # one noise value per point
        x, t, eps = x[:n_obs], t[:n_obs], eps[:n_obs]                          # nested subsamples
    elif d["obs_layout"] == "sensors":
        S, M = grid
        xk = sensor_positions({**d, "_L": L}, S)
        tj = lo + np.arange(1, M + 1) * (hi - lo) / M                         # t_lo excluded, t_hi included
        xx, tt = np.meshgrid(xk, tj, indexing="ij")
        x, t = xx.ravel(), tt.ravel()
        eps = _rng(seed, _ID["obs_noise"], S, M).standard_normal(x.size)       # one noise value per measurement
    else:
        raise ValueError(f"data.obs_layout must be 'random' or 'sensors', got '{d['obs_layout']}'")
    u = exact.u_exact_np(x, t, s)
    return x, t, u, eps, u + sigma * eps                                       # y = u* + eps*sigma (spec P1)


# ---------------------------------------------------------------- all sets
def build_points(cfg, seed, n_obs, sigma, grid, s):
    """All point sets P1-P8 for one (seed, case) as a dict of float64 arrays."""
    d, L, T = cfg["data"], cfg["problem"]["L"], cfg["problem"]["T"]
    P = {}
    # P1 observations
    x, t, u, eps, y = observations(cfg, seed, n_obs, sigma, grid, s)
    P.update(P1_x=x, P1_t=t, P1_u_true=u, P1_eps=eps, P1_y=y)
    # P2 initial condition: x = linspace(0, L, n_ic), t = 0, exact u0, no noise
    x = np.linspace(0.0, L, d["n_ic"])
    P.update(P2_x=x, P2_t=np.zeros_like(x), P2_u=exact.u0_exact_np(x, s))
    # P3 boundary: n_bc points on each of x = 0 and x = L, t in bc_t_range, label 0
    tb = np.linspace(*d["bc_t_range"], d["n_bc"])
    P.update(P3_x=np.r_[np.zeros_like(tb), np.full_like(tb, L)], P3_t=np.r_[tb, tb], P3_u=np.zeros(2 * d["n_bc"]))
    # P4 collocation: uniform random in (0,L) x colloc_t_range, fixed per seed (no resampling)
    r = _rng(seed, _ID["colloc"])
    xc = L * _open_unit(r, d["n_colloc"])
    sc = _open_unit(r, d["n_colloc"])
    P.update(P4_x=xc, P4_t=_warp(sc, *d["colloc_t_range"], d["time_warp_power_colloc"]))
    # P5 test grid: nx x nt, x and t linear from 0 to L / T inclusive (t optionally warped)
    nx, nt = d["test_grid"]
    xg = np.linspace(0.0, L, nx)
    tg = _warp(np.linspace(0.0, 1.0, nt), 0.0, T, d["time_warp_power_test"])
    X, Tt = np.meshgrid(xg, tg, indexing="ij")
    P.update(P5_x=X, P5_t=Tt, P5_u=exact.u_exact_np(X, Tt, s))
    # P6 residual points: random in (0,L)x(0,T), independent generator, must not coincide with P1/P4
    r = _rng(seed, _ID["resid"])
    xr, tr = L * _open_unit(r, d["n_resid_points"]), T * _open_unit(r, d["n_resid_points"])
    train = set(zip(P["P1_x"].tolist(), P["P1_t"].tolist())) | set(zip(P["P4_x"].tolist(), P["P4_t"].tolist()))
    dup = [i for i, p in enumerate(zip(xr.tolist(), tr.tolist())) if p in train]
    if dup:                                       # practically never; redraw the offending points
        xr[dup], tr[dup] = L * _open_unit(r, len(dup)), T * _open_unit(r, len(dup))
    P.update(P6_x=xr, P6_t=tr)
    # P7 validation (exact labels)
    r = _rng(seed, _ID["valid"])
    xv, tv = L * _open_unit(r, d["n_valid"]), T * _open_unit(r, d["n_valid"])
    P.update(P7_x=xv, P7_t=tv, P7_u=exact.u_exact_np(xv, tv, s))
    # P8 dense IC/BC points for metrics
    n8 = d["n_dense_ic_bc"]
    x8, t8 = np.linspace(0.0, L, n8), np.linspace(0.0, T, n8)
    P.update(P8_ic_x=x8, P8_ic_t=np.zeros(n8), P8_ic_u=exact.u0_exact_np(x8, s),
             P8_bc_x=np.r_[np.zeros(n8), np.full(n8, L)], P8_bc_t=np.r_[t8, t8], P8_bc_u=np.zeros(2 * n8))
    return P


# ---------------------------------------------------------------- preflight
def _check_range(name, r, T):
    lo, hi = r
    if not (0.0 <= lo < hi <= T):
        raise exact.PreflightError(f"{name} = [{lo}, {hi}] must satisfy 0 <= lo < hi <= T = {T}")


def preflight(cfg, seed, n_obs=None, sigma=0.0, grid=None):
    """Preflight checks, builds all point sets; returns (report_text, series, points)."""
    pr, d = cfg["problem"], cfg["data"]
    s = exact.get_series(pr)                                     # u0 BC check + series accuracy
    T, L = pr["T"], pr["L"]
    for name in ("obs_t_range", "colloc_t_range", "bc_t_range"):
        _check_range(f"data.{name}", d[name], T)
    for i, w in enumerate(d["eval_windows"]):
        _check_range(f"data.eval_windows[{i}]", w, T)
    layout = d["obs_layout"]
    if layout == "random":
        n_obs = 20 if n_obs is None else n_obs
    else:
        grid = tuple(grid or d["sensor_grid_list"][0])
        n_obs = grid[0] * grid[1]
    P = build_points(cfg, seed, n_obs, sigma, grid, s)

    def rng_(a):
        return f"[{a.min():.4g}, {a.max():.4g}]"

    rows = [("P1", "observations (train)", P["P1_x"], P["P1_t"], f"y = u* + noise, sigma = {sigma}"),
            ("P2", "initial condition (train)", P["P2_x"], P["P2_t"], "exact u0"),
            ("P3", "boundary (train)", P["P3_x"], P["P3_t"], "0"),
            ("P4", "collocation (train, PINN)", P["P4_x"], P["P4_t"], "none"),
            ("P5", "test grid", P["P5_x"], P["P5_t"], "exact u*"),
            ("P6", "residual points (metric)", P["P6_x"], P["P6_t"], "none"),
            ("P7", "validation", P["P7_x"], P["P7_t"], "exact u* (logging only)"),
            ("P8a", "dense IC (metric)", P["P8_ic_x"], P["P8_ic_t"], "exact u0"),
            ("P8b", "dense BC (metric)", P["P8_bc_x"], P["P8_bc_t"], "0")]
    L_ = ["PREFLIGHT", f"seed = {seed}",
          f"profile = {pr['ic']}  (K = {s.K} modes, {len(s.n)} nonzero, ||S_K(.,0) - u0||_L2 = {s.u0_err:.2e}, tol {pr['series_tol']:.0e})",
          f"u0(0) = u0(L) = 0: OK;  time windows inside [0, T = {T}]: OK",
          f"tau_max = nu T / L^2 = {pr['nu'] * T / L ** 2:.4g}",
          f"obs_layout = '{layout}'" + (f" (sensor grid S x M = {grid[0]} x {grid[1]}, n_obs_list unused)" if layout == "sensors"
                                         else f" (n_obs = {n_obs}, nested subsample of a pool of {max(N_POOL_MIN, max(d['n_obs_list']), n_obs)}; sensor_grid_list unused)"),
          f"obs_t_range = {d['obs_t_range']}, colloc_t_range = {d['colloc_t_range']}, bc_t_range = {d['bc_t_range']}",
          "densities: observations {:.1f}, collocation {:.1f} points per unit area; IC {:.1f} per unit length".format(
              n_obs / (L * (d['obs_t_range'][1] - d['obs_t_range'][0])),
              d['n_colloc'] / (L * (d['colloc_t_range'][1] - d['colloc_t_range'][0])), d['n_ic'] / L),
          "", f"{'set':<4} {'name':<27} {'size':>6}  {'x range':<18} {'t range':<18} labels"]
    for k, nm, x, t, lab in rows:
        L_.append(f"{k:<4} {nm:<27} {x.size:>6}  {rng_(x):<18} {rng_(t):<18} {lab}")
    return "\n".join(L_), s, P


def save_points(path, P):
    np.savez_compressed(path, **P)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Print preflight and point-set table")
    ap.add_argument("--config"); ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--seed", type=int, default=42); ap.add_argument("--n-obs", type=int)
    ap.add_argument("--sigma", type=float, default=0.0); ap.add_argument("--grid", help="S,M for sensors")
    a = ap.parse_args(argv)
    cfg = cfgmod.load_config(a.config, a.set)
    grid = tuple(int(v) for v in a.grid.split(",")) if a.grid else None
    try:
        text, _, _ = preflight(cfg, a.seed, a.n_obs, a.sigma, grid)
    except exact.PreflightError as e:
        print(f"PREFLIGHT FAILED: {e}"); sys.exit(2)
    print(text)


if __name__ == "__main__":
    main()
