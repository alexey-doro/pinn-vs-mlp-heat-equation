"""T6, T10 and the safe parser, plus RNG isolation."""
import numpy as np
import pytest

from heatpinn import data
from heatpinn import exact
from heatpinn import models
from heatpinn import profiles
from helpers import cfg_for, series_for


def points(cfg, seed=42, n=20, sigma=0.05, grid=None):
    s = exact.get_series(cfg["problem"])
    return data.build_points(cfg, seed, n, sigma, grid, s)


def test_T6_random_nested_same_noise_and_params():
    cfg = cfg_for()
    P = {n: points(cfg, n=n) for n in (10, 20, 50, 200)}
    for a, b in ((10, 20), (20, 50), (50, 200)):
        for k in ("P1_x", "P1_t", "P1_eps", "P1_u_true"):
            assert np.array_equal(P[a][k], P[b][k][:a])
    assert models.count_params(models.make_model(cfg, 42)) == 2241
    again = points(cfg, n=50)
    assert all(np.array_equal(again[k], P[50][k]) for k in again)


def test_T6_sensors():
    for S, M in [(2, 5), (4, 5), (5, 10), (10, 20)]:
        cfg = cfg_for('data.obs_layout="sensors"')
        P = points(cfg, grid=(S, M), n=S * M)
        assert P["P1_x"].size == S * M
        assert len(np.unique(P["P1_x"])) == S and len(np.unique(P["P1_t"])) == M
        assert np.allclose(np.unique(P["P1_x"]), np.arange(1, S + 1) / (S + 1))
        assert np.isclose(P["P1_t"].max(), 1.0) and P["P1_t"].min() > 0   # t_lo excluded


def test_T10_set_sizes_and_ranges():
    cfg = cfg_for('data.obs_t_range=[0,0.5]', 'data.colloc_t_range=[0.1,0.6]', 'data.bc_t_range=[0.2,0.9]')
    d = cfg["data"]
    P = points(cfg, n=50)
    assert P["P1_x"].shape == (50,) and P["P2_x"].shape == (d["n_ic"],)
    assert P["P3_x"].shape == (2 * d["n_bc"],) and P["P4_x"].shape == (d["n_colloc"],)
    assert P["P5_x"].shape == tuple(d["test_grid"]) and P["P6_x"].shape == (d["n_resid_points"],)
    assert P["P7_x"].shape == (d["n_valid"],) and P["P8_ic_x"].shape == (d["n_dense_ic_bc"],)
    assert P["P8_bc_x"].shape == (2 * d["n_dense_ic_bc"],)
    # observations are GENERATED inside obs_t_range: exactly N points, all in (0, 0.5)
    assert P["P1_t"].min() > 0 and P["P1_t"].max() < 0.5 and P["P1_x"].min() > 0 and P["P1_x"].max() < 1
    assert P["P4_t"].min() >= 0.1 and P["P4_t"].max() <= 0.6
    assert np.isclose(P["P3_t"].min(), 0.2) and np.isclose(P["P3_t"].max(), 0.9)
    assert np.array_equal(P["P5_x"][:, 0], np.linspace(0, 1, 100)) and np.isclose(P["P5_t"][0, -1], 1.0)
    assert np.all(P["P2_t"] == 0) and np.allclose(P["P2_u"], np.sin(np.pi * P["P2_x"]))
    # P6 vs training points: no duplicates
    tr = set(zip(P["P1_x"], P["P1_t"])) | set(zip(P["P4_x"], P["P4_t"]))
    assert not tr & set(zip(P["P6_x"], P["P6_t"]))


def test_T10_time_warp_stays_inside_range():
    cfg = cfg_for('data.colloc_t_range=[0.0,0.5]', 'data.time_warp_power_colloc=3.0', 'data.time_warp_power_test=2.0')
    P = points(cfg)
    assert P["P4_t"].min() >= 0 and P["P4_t"].max() <= 0.5
    assert np.isclose(P["P5_t"].max(), 1.0) and P["P5_t"].min() == 0


def test_T10_determinism_and_noise_shared():
    cfg = cfg_for()
    a, b = points(cfg, seed=43), points(cfg, seed=43)
    assert all(np.array_equal(a[k], b[k]) for k in a)
    c = points(cfg, seed=44)
    assert not np.array_equal(a["P1_x"], c["P1_x"]) and not np.array_equal(a["P4_x"], c["P4_x"])
    # the noise sample is stored once per point; sigma only scales it, so both models see identical y
    s0, s1 = points(cfg, sigma=0.0), points(cfg, sigma=0.05)
    assert np.array_equal(s0["P1_eps"], s1["P1_eps"])
    assert np.allclose(s1["P1_y"] - s1["P1_u_true"], 0.05 * s1["P1_eps"])


def test_T10_safe_parser_rejects_bad_expressions():
    for bad in ["__import__('os')", "x.real", "[1,2]", "lambda: 1", "foo(x)", "sin(x, 2)", "x if x else 1", "open('f')",
                "sin(x)(1)", "x**y", "(1).__class__", ""]:
        with pytest.raises(profiles.UnsafeExpressionError):
            profiles.parse_expression(bad)
    cfg = cfg_for('problem.ic="custom"', 'problem.ic_expr="__import__(1)"')
    with pytest.raises(exact.PreflightError):
        data.preflight(cfg, 42)
    f = profiles.parse_expression("4*x*(L-x)/L**2 + 0*sin(pi*x)")
    assert np.allclose(f(np.array([0.0, 0.5, 1.0]), 1.0), [0, 1, 0])
    cfg = cfg_for('problem.ic="custom"', 'problem.ic_expr="4*x*(L-x)/L**2"', 'problem.series_tol=1e-8')
    assert exact.get_series(cfg["problem"]).u0_err < 1e-8


def test_preflight_rejects_nonzero_boundary_and_bad_windows():
    with pytest.raises(exact.PreflightError, match="homogeneous BC"):
        data.preflight(cfg_for('problem.ic="custom"', 'problem.ic_expr="1+x"'), 42)
    with pytest.raises(exact.PreflightError, match="obs_t_range"):
        data.preflight(cfg_for('data.obs_t_range=[0,1.5]'), 42)
    with pytest.raises(exact.PreflightError, match="eval_windows"):
        data.preflight(cfg_for('data.eval_windows=[[0,0.5],[0.5,3]]'), 42)


def test_layout_change_touches_only_P1():
    s = exact.get_series(cfg_for()["problem"])
    a = data.build_points(cfg_for(), 42, 20, 0.05, None, s)
    b = data.build_points(cfg_for('data.obs_layout="sensors"'), 42, 20, 0.05, (4, 5), s)
    changed = {k for k in a if not np.array_equal(a[k], b[k])}
    assert changed == {"P1_x", "P1_t", "P1_u_true", "P1_eps", "P1_y"}


def test_preflight_report_contents():
    text, _, _ = data.preflight(cfg_for(), 42, 20, 0.05)
    for s in ("tau_max", "obs_layout = 'random'", "P1 ", "P8b", "K = 1"):
        assert s in text
    text, _, _ = data.preflight(cfg_for('data.obs_layout="sensors"'), 42, grid=(4, 5))
    assert "obs_layout = 'sensors'" in text and "n_obs_list unused" in text
