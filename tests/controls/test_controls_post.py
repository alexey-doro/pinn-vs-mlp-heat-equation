"""Post-processing of the control experiments on functions with known answers."""
import sys

import numpy as np
import pytest
import torch

from heatpinn import config
from heatpinn import data
from heatpinn import exact
from heatpinn import paths

sys.path.insert(0, str(paths.ROOT / "scripts" / "controls"))
import controls_common as C                       # noqa: E402
import historical_audit                           # noqa: E402
import interior_grid                              # noqa: E402
import mode24                                     # noqa: E402
import reduced_models                             # noqa: E402

EPS = 0.01


def profile_a(*sets):
    cfg = config.load_config(None, list(sets))
    s = exact.get_series(cfg["problem"])
    return cfg, s, data.build_points(cfg, 42, 20, 0.0, None, s)


@pytest.mark.parametrize("lam", [0.0, 1.0, 100.0])
def test_reduced_model_recovers_noise_free_data(lam):
    cfg, _, P = profile_a()
    fit = reduced_models.reduced(P, lam, 0.0, cfg["problem"]["nu"], C.OPT["reduced"])
    assert abs(fit["a"] - 1) < 1e-6 and abs(fit["b"] - cfg["problem"]["nu"] * np.pi ** 2) < 1e-5
    assert abs(fit["a_fixed"] - 1) < 1e-12 and fit["fixed_rmse"] < 1e-10 and fit["free_rmse"] < 1e-6


def test_interior_mask_drops_boundaries_end_times_and_training_points():
    cfg, _, P = profile_a()
    keep = interior_grid.interior_mask(P, 1.0, 1.0)
    X, T = P["P5_x"].ravel(), P["P5_t"].ravel()
    assert keep.sum() == 98 * 98 and X[keep].min() > 0 and X[keep].max() < 1 and T[keep].min() > 0 and T[keep].max() < 1


def test_projection_of_a_pure_mode():
    x = np.linspace(0, 1, C.OPT["mode24"]["nx"])
    assert abs(mode24.projection(np.sin(np.pi * x) + 0.1 * np.sin(24 * np.pi * x), x, 24, 1.0) - 0.1) < 1e-12


class Field(torch.nn.Module):
    """exact profile A plus eps * extra(x, t)."""

    def __init__(self, nu, extra):
        super().__init__()
        self.nu, self.extra = nu, extra

    def forward(self, x, t):
        return torch.exp(-self.nu * np.pi ** 2 * t) * torch.sin(np.pi * x) + self.extra(x, t)


def audit(extra):
    cfg, s, _ = profile_a()
    pr = cfg["problem"]
    a = historical_audit.analyse(Field(pr["nu"], extra), pr, 200, 201, lambda x, t: exact.u_exact_np(x, t, s))
    return a, historical_audit.summarize(a, cfg["e6"]["bound_rel_tol"])


def test_exact_solution_has_no_error_and_closed_balance():
    a, _ = audit(lambda x, t: 0.0 * x * t)
    assert a["e_norm"].max() < 1e-12 and np.abs(a["boundary"]).max() < 1e-12
    assert np.abs(a["balance_error"]).max() < 1e-4                      # quadrature error of the trapezoidal rule


def test_boundary_correction_covers_an_error_with_zero_residual():
    nu = config.load_config()["problem"]["nu"]
    # eps (x^2 + 2 nu t) solves the heat equation, so the residual stays zero while the boundary values grow
    a, s = audit(lambda x, t: EPS * (x ** 2 + 2 * nu * t))
    assert a["e_norm"][-1] > a["e_norm"][0] and s["violated"] == 1 and s["corrected_fail"] == 0
    assert s["corrected_max_ratio"] <= 1 and s["balance_max_abs"] < 1e-4
