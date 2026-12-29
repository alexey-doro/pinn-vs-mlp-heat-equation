"""Metrics of a trained model. Test data are used only here, never for any selection."""
import numpy as np
import torch

from heatpinn import train


def predict(model, x, t):
    """u_theta on numpy arrays (any shape) -> float64 numpy array."""
    dt = next(model.parameters()).dtype
    with torch.no_grad():
        u = model(torch.as_tensor(x, dtype=dt), torch.as_tensor(t, dtype=dt))
    return u.double().numpy()


def residual_np(model, x, t, nu):
    """PDE residual r = u_t - nu u_xx at numpy points (autograd), float64 numpy."""
    dt = next(model.parameters()).dtype
    r = train.residual(model, torch.as_tensor(x, dtype=dt), torch.as_tensor(t, dtype=dt), nu, create_graph=False)
    return r.detach().double().numpy()


def window_mask(t, lo, hi, T):
    """lo <= t < hi; the last window (hi = T) also contains t = T."""
    return (t >= lo) & ((t <= hi) if hi >= T - 1e-12 else (t < hi))


def _errs(err, ref):
    return {"rmse": float(np.sqrt(np.mean(err ** 2))), "max_err": float(np.max(np.abs(err))),
            "rel_l2": float(np.linalg.norm(err) / np.linalg.norm(ref))}


def evaluate(model, cfg, P):
    """RMSE, max error and relative L2 on the test grid P5; RMS residual on P6; IC/BC RMSE on P8;
    the same by time window (`eval_windows`)."""
    nu, T = train.nu_model(cfg), cfg["problem"]["T"]               # nu_m: the value used in training (= problem.nu unless E7)
    X, Tt, U = P["P5_x"].ravel(), P["P5_t"].ravel(), P["P5_u"].ravel()
    err = predict(model, X, Tt) - U
    out = _errs(err, U)
    r = residual_np(model, P["P6_x"], P["P6_t"], nu)
    out["res_rms"] = float(np.sqrt(np.mean(r ** 2)))
    nu_true = cfg["problem"]["nu"]
    rs = r if nu == nu_true else residual_np(model, P["P6_x"], P["P6_t"], nu_true)
    out["res_rms_nustar"] = float(np.sqrt(np.mean(rs ** 2)))     # residual w.r.t. the true nu* (equals res_rms unless E7)
    out["ic_rmse"] = float(np.sqrt(np.mean((predict(model, P["P8_ic_x"], P["P8_ic_t"]) - P["P8_ic_u"]) ** 2)))
    out["bc_rmse"] = float(np.sqrt(np.mean((predict(model, P["P8_bc_x"], P["P8_bc_t"]) - P["P8_bc_u"]) ** 2)))
    for i, (lo, hi) in enumerate(cfg["data"]["eval_windows"]):
        m = window_mask(Tt, lo, hi, T)
        e = _errs(err[m], U[m]) if m.any() else {"rmse": np.nan, "max_err": np.nan, "rel_l2": np.nan}
        for k, v in e.items():
            out[f"{k}_w{i}"] = v
        mr = window_mask(P["P6_t"], lo, hi, T)
        out[f"res_rms_w{i}"] = float(np.sqrt(np.mean(r[mr] ** 2))) if mr.any() else float("nan")
    return out
