"""Training of MLP / PINN with one function.

L = w_data L_data + w_ic L_IC + w_bc L_BC + w_pde L_PDE.   MLP: w_pde = 0 and the PDE graph is not built.
PINN: w_pde = lambda; L_PDE = mean(r^2) on collocation points, r = u_t - nu u_xx.

Two options of the control experiments, both off by default (0):
  train.weight_decay   coupled weight decay of torch.optim.Adam (adds weight_decay * theta to the gradient);
  train.time_budget_s  wall-clock training budget in seconds; needs lr_schedule = "const" and lbfgs_steps = 0.
                       train.steps is then only an upper limit and the returned "steps" is the number performed.
"""
import math
import time

import numpy as np
import torch

from heatpinn import models

LOG_COLUMNS = ["step", "L_data", "L_IC", "L_BC", "L_PDE", "lamL_PDE", "loss", "val_mse",
               "gn_data", "gn_ic", "gn_bc", "gn_pde", "gn_ratio"]


def nu_model(cfg):
    """nu used in the physics term: train.nu_pde, or problem.nu when nu_pde = 0 / absent (older configs)."""
    v = cfg["train"].get("nu_pde", 0.0)
    return cfg["problem"]["nu"] if v == 0 else v


def residual(model, x, t, nu, create_graph=True):
    """r = u_t - nu u_xx via torch.autograd.grad. x, t need no requires_grad on entry."""
    x = x.detach().clone().requires_grad_(True)
    t = t.detach().clone().requires_grad_(True)
    u = model(x, t)
    ones = torch.ones_like(u)
    u_t, u_x = torch.autograd.grad(u, (t, x), ones, create_graph=True)
    u_xx, = torch.autograd.grad(u_x, x, torch.ones_like(u_x), create_graph=create_graph)
    return u_t - nu * u_xx


def _tensors(P, dtype):
    f = lambda k: torch.as_tensor(P[k], dtype=dtype)
    return {
        "data": (f("P1_x"), f("P1_t"), f("P1_y")),
        "ic": (f("P2_x"), f("P2_t"), f("P2_u")),
        "bc": (f("P3_x"), f("P3_t"), f("P3_u")),
        "pde": (f("P4_x"), f("P4_t")),
        "val": (f("P7_x"), f("P7_t"), f("P7_u")),
    }


def _mse(model, x, t, y):
    return torch.mean((model(x, t) - y) ** 2)


def loss_terms(model, D, tr, nu, need_pde):
    """Each term is a mean squared error on its own point set. Missing terms are None."""
    T = {"data": None, "ic": _mse(model, *D["ic"]), "bc": _mse(model, *D["bc"]), "pde": None}
    if tr["w_data"] != 0 and D["data"][0].numel() > 0:           # w_data = 0 or n_obs = 0: L_data not computed
        T["data"] = _mse(model, *D["data"])
    if need_pde:
        T["pde"] = torch.mean(residual(model, *D["pde"], nu) ** 2)
    return T


def total_loss(T, tr):
    loss = 0.0
    for key, w in (("data", "w_data"), ("ic", "w_ic"), ("bc", "w_bc"), ("pde", "w_pde")):
        if T[key] is not None:
            loss = loss + tr[w] * T[key]
    return loss


def _grad_vec(term, params):
    g = torch.autograd.grad(term, params, retain_graph=True, allow_unused=True)
    return torch.cat([(gi if gi is not None else torch.zeros_like(p)).reshape(-1) for gi, p in zip(g, params)])


def _row(step, T, loss, model, D, tr, grad_norms):
    nan = float("nan")
    val = lambda z: float(z.detach()) if z is not None else nan
    row = {"step": step, "L_data": val(T["data"]), "L_IC": val(T["ic"]), "L_BC": val(T["bc"]), "L_PDE": val(T["pde"]),
           "lamL_PDE": tr["w_pde"] * val(T["pde"]), "loss": val(loss)}
    with torch.no_grad():
        row["val_mse"] = float(_mse(model, *D["val"]))              # logging only, never used for selection
    for k in ("gn_data", "gn_ic", "gn_bc", "gn_pde", "gn_ratio"):
        row[k] = nan
    if grad_norms:
        params = [p for p in model.parameters()]
        g = {k: _grad_vec(T[k], params) for k in ("data", "ic", "bc", "pde") if T[k] is not None}
        n = lambda v: float(v.norm())
        row["gn_data"] = n(g["data"]) if "data" in g else nan       # ||grad L_data||, unweighted
        row["gn_ic"], row["gn_bc"] = n(g["ic"]), n(g["bc"])
        if "pde" in g:
            row["gn_pde"] = tr["w_pde"] * n(g["pde"])               # ||grad (lambda L_PDE)||
            rest = tr["w_ic"] * g["ic"] + tr["w_bc"] * g["bc"] + (tr["w_data"] * g["data"] if "data" in g else 0.0)
            den = n(rest) if torch.is_tensor(rest) else 0.0         # weighted non-PDE terms
            row["gn_ratio"] = row["gn_pde"] / den if den > 0 else nan
    return row


def train(cfg, model0, P):
    """Train a deep copy of model0 on point sets P; returns dict(model, log, train_time_s, ...).

    train_time_s is measured with perf_counter around the loop and excludes logging extras
    (validation forward, gradient norms).
    """
    tr, nu = cfg["train"], nu_model(cfg)
    dtype = next(model0.parameters()).dtype
    D = _tensors(P, dtype)
    model = models.clone_model(model0)
    params = list(model.parameters())
    need_pde = tr["w_pde"] > 0 if tr["compute_pde"] == "auto" else bool(tr["compute_pde"])
    if tr["optimizer"] != "adam":
        raise ValueError("only optimizer = 'adam' is supported")
    opt = torch.optim.Adam(params, lr=tr["lr"], weight_decay=tr.get("weight_decay", 0.0))
    # lr schedule: "const", or cosine decay lr -> lr_final over S steps, one scheduler step per update
    if tr["lr_schedule"] == "cosine":
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=int(tr["steps"]), eta_min=tr["lr_final"])
    elif tr["lr_schedule"] == "const":
        sched = None
    else:
        raise ValueError("train.lr_schedule must be 'const' or 'cosine'")
    S, every, log, extra = int(tr["steps"]), int(tr["log_every"]), [], 0.0
    budget = tr.get("time_budget_s", 0.0)
    if budget and (budget < 0 or tr["lbfgs_steps"] or sched is not None):
        raise ValueError("train.time_budget_s must be positive and needs lr_schedule = 'const' and lbfgs_steps = 0")
    t_start = time.perf_counter()
    for k in range(S):
        if k and budget and time.perf_counter() - t_start - extra >= budget:     # at least one step is performed
            S = k
            break
        opt.zero_grad(set_to_none=True)
        T = loss_terms(model, D, tr, nu, need_pde)
        loss = total_loss(T, tr)
        if k % every == 0:
            t0 = time.perf_counter()
            log.append(_row(k, T, loss, model, D, tr, tr["log_grad_norms"]))
            extra += time.perf_counter() - t0
        if not math.isfinite(float(loss.detach())):
            raise FloatingPointError(f"non-finite loss at step {k}")
        loss.backward()
        opt.step()
        if sched is not None:
            sched.step()
    # optional L-BFGS polish (lbfgs_steps = 0 by default)
    if tr["lbfgs_steps"] > 0:
        lb = torch.optim.LBFGS(params, lr=1.0, max_iter=1, history_size=50, line_search_fn="strong_wolfe")

        def closure():
            lb.zero_grad()
            l = total_loss(loss_terms(model, D, tr, nu, need_pde), tr)
            l.backward()
            return l
        for j in range(int(tr["lbfgs_steps"])):
            lb.step(closure)
    train_time = time.perf_counter() - t_start - extra
    # final record, after the last update
    T = loss_terms(model, D, tr, nu, need_pde)
    log.append(_row(S + int(tr["lbfgs_steps"]), T, total_loss(T, tr), model, D, tr, tr["log_grad_norms"]))
    return {"model": model, "log": log, "train_time_s": train_time, "need_pde": need_pde, "steps": S}


def write_log_csv(path, log):
    """Empty cells for terms that were not computed (NaN)."""
    with open(path, "w") as f:
        f.write(",".join(LOG_COLUMNS) + "\n")
        for r in log:
            f.write(",".join("" if (isinstance(r[c], float) and math.isnan(r[c])) else repr(r[c]) for c in LOG_COLUMNS) + "\n")


def plateau_flags(log, S):
    """Train-loss-only diagnostics; no test or validation data.

    last_on_spike: loss at the final step > 2 x median of the logged losses in the last 5% of steps.
    rel_change_last20: |loss(S) - loss(0.8 S)| / loss(0.8 S), the logged rows at step 0.8 S and at the end.
    """
    steps = np.array([r["step"] for r in log])
    loss = np.array([r["loss"] for r in log], dtype=float)
    tail = loss[(steps >= 0.95 * S) & (steps < S)]
    if not tail.size:                                  # short run: no logged row in the last 5 % of steps
        tail = loss[:-1]
    last = loss[-1]
    i80 = int(np.argmin(np.abs(steps - 0.8 * S)))
    return {"last_on_spike": bool(last > 2.0 * np.median(tail)), "last_over_tail_median": float(last / np.median(tail)),
            "rel_change_last20": float(abs(last - loss[i80]) / loss[i80])}
