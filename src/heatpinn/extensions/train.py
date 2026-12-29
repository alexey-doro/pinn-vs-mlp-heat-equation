"""Series-2 training: series-1 loop plus regularisation, early-stopping record, checkpoints, gradient
diagnostics, collocation resampling, trainable nu, and L-BFGS / Adam continuation.

With every option off the update sequence is exactly that of train.train.
Validation, diagnostics, checkpoints and logging only observe: they never change the trajectory, and their
time is excluded from train_time_s. Early stopping is selected on PV only; P7 feeds the separate oracle record.
"""
import copy
import itertools
import math
import time

import numpy as np
import torch

from heatpinn.extensions import config as config2  # noqa: F401
from heatpinn.extensions import models as models2
from heatpinn import train

COMPONENTS = ("data", "ic", "bc", "pde")
WEIGHT = {"data": "w_data", "ic": "w_ic", "bc": "w_bc", "pde": "w_pde"}
LOG_COLUMNS = train.LOG_COLUMNS + ["lr", "L_reg", "nu"]
DIAG_COLUMNS = (["step", "lr"] + [f"gn_raw_{k}" for k in COMPONENTS] + [f"gn_w_{k}" for k in COMPONENTS]
                + ["gn_reg", "gn_other", "gn_total", "ratio_pde_other", "cos_pde_other"]
                + [f"cos_{a}_{b}" for a, b in itertools.combinations(COMPONENTS, 2)] + ["update_norm"])
NAN = float("nan")


def _state(model):
    return {k: v.detach().clone() for k, v in models2.base_net(model).state_dict().items()}


def _cos(a, b):
    if a is None or b is None:
        return NAN
    na, nb = float(a.norm()), float(b.norm())
    return float(a @ b) / (na * nb) if na > 0 and nb > 0 else NAN


class _Run:
    """State shared by the scratch training and the continuation."""

    def __init__(self, cfg, model, P, dtype):
        self.cfg, self.tr, self.s2 = cfg, cfg["train"], cfg["suite"]["s2"]
        self.D = train._tensors(P, dtype)
        self.model = model
        self.params = list(model.parameters())
        self.need_pde = self.tr["w_pde"] > 0 if self.tr["compute_pde"] == "auto" else bool(self.tr["compute_pde"])
        self.diag_D = dict(self.D)                              # fixed diagnostic points (initial P4)
        self.nu_value = train.nu_model(cfg)
        self.nu_param = None
        self.log, self.diag, self.checkpoints = [], [], {}
        self.times = {"log": 0.0, "validation": 0.0, "diagnostic": 0.0, "checkpoint": 0.0}

    def nu(self):
        return self.nu_value if self.nu_param is None else self.nu_param()

    def reg_loss(self):
        if self.s2["reg_type"] != "l2":
            return None
        return self.s2["reg_weight"] * sum(p.pow(2).sum() for p in self.params)

    def objective(self):
        T = train.loss_terms(self.model, self.D, self.tr, self.nu(), self.need_pde)
        loss = train.total_loss(T, self.tr)
        reg = self.reg_loss()
        return T, loss if reg is None else loss + reg, reg

    def add_log(self, step, T, loss, reg, lr):
        t0 = time.perf_counter()
        row = train._row(step, T, loss, self.model, self.D, self.tr, self.tr["log_grad_norms"])
        row.update(lr=lr, L_reg=NAN if reg is None else float(reg.detach()),
                   nu=NAN if self.nu_param is None else float(self.nu_param().detach()))
        self.log.append(row)
        self.times["log"] += time.perf_counter() - t0

    def add_diag(self, step, lr):
        """Raw and weighted gradients of every loss component on the fixed points."""
        t0 = time.perf_counter()
        nu = self.nu() if self.nu_param is None else self.nu_param().detach()
        T = train.loss_terms(self.model, self.diag_D, self.tr, nu, self.need_pde)
        g = {k: train._grad_vec(T[k], self.params) for k in COMPONENTS if T[k] is not None}
        # components fixed by the ansatz have no meaningful gradient (round-off only)
        if self.s2["ansatz"] in ("hard_ic_bc", "hard_ic"):
            g.pop("ic", None)
        if self.s2["ansatz"] in ("hard_ic_bc", "hard_bc"):
            g.pop("bc", None)
        G = {k: self.tr[WEIGHT[k]] * v for k, v in g.items()}
        reg = self.reg_loss()
        g_reg = None if reg is None else train._grad_vec(reg, self.params)
        rest = [G[k] for k in ("data", "ic", "bc") if k in G]
        other = sum(rest) if rest else None
        total = sum(list(G.values()) + ([] if g_reg is None else [g_reg]))
        norm = lambda v: NAN if v is None else float(v.norm())
        row = {"step": step, "lr": lr, "gn_reg": norm(g_reg), "gn_other": norm(other), "gn_total": norm(total),
               "update_norm": NAN}
        for k in COMPONENTS:
            row[f"gn_raw_{k}"], row[f"gn_w_{k}"] = norm(g.get(k)), norm(G.get(k))
        num, den = row["gn_w_pde"], row["gn_other"]
        row["ratio_pde_other"] = num / den if den > 0 and not math.isnan(num) else NAN
        row["cos_pde_other"] = _cos(G.get("pde"), other)
        for a, b in itertools.combinations(COMPONENTS, 2):
            row[f"cos_{a}_{b}"] = _cos(G.get(a), G.get(b))
        self.diag.append(row)
        self.times["diagnostic"] += time.perf_counter() - t0

    def add_checkpoint(self, step):
        t0 = time.perf_counter()
        self.checkpoints[step] = _state(self.model)
        self.times["checkpoint"] += time.perf_counter() - t0

    def flat_params(self):
        return torch.cat([p.detach().reshape(-1) for p in self.params])


class _EarlyStop:
    """Best PV step before `patience` checks without improvement; best P7 step (oracle) over the whole run."""

    def __init__(self, run, P, dtype):
        f = lambda k: torch.as_tensor(P[k], dtype=dtype)
        self.run = run
        self.val = (f("PV_x"), f("PV_t"), f("PV_y"))
        self.patience, self.bad, self.stop_step = run.s2["patience"], 0, None
        self.best = self.oracle = (math.inf, None, None)
        self.history = []

    def check(self, step):
        t0 = time.perf_counter()
        with torch.no_grad():
            pv = float(train._mse(self.run.model, *self.val))
            p7 = float(train._mse(self.run.model, *self.run.D["val"]))
        self.history.append({"step": step, "pv_mse": pv, "p7_mse": p7})
        if p7 < self.oracle[0]:
            self.oracle = (p7, step, _state(self.run.model))
        if self.stop_step is None:
            if pv < self.best[0]:
                self.best, self.bad = (pv, step, _state(self.run.model)), 0
            else:
                self.bad += 1
                if self.bad >= self.patience:
                    self.stop_step = step
        self.run.times["validation"] += time.perf_counter() - t0

    def result(self, last_step):
        return {"es_state": self.best[2], "es_step": self.best[1], "es_pv_mse": self.best[0],
                "es_stop_step": last_step if self.stop_step is None else self.stop_step,
                "es_triggered": self.stop_step is not None,
                "oracle_state": self.oracle[2], "oracle_step": self.oracle[1], "oracle_p7_mse": self.oracle[0],
                "pv_mse_final": self.history[-1]["pv_mse"], "val_history": self.history}


def _finite(loss, step):
    if not math.isfinite(float(loss.detach())):
        raise FloatingPointError(f"non-finite loss at step {step}")


def _result(run, train_time, steps, extra):
    out = {"model": run.model, "log": run.log, "diag": run.diag, "checkpoints": run.checkpoints,
           "train_time_s": train_time, "need_pde": run.need_pde, "steps": steps,
           "validation_s": run.times["validation"], "diagnostic_s": run.times["diagnostic"],
           "nu_learned": NAN if run.nu_param is None else float(run.nu_param().detach())}
    out.update(extra)
    return out


def train2(cfg, model0, P, resampler=None):
    """Train a deep copy of model0 from scratch with Adam / AdamW. `resampler` is needed for 'every_k'."""
    tr, s2 = cfg["train"], cfg["suite"]["s2"]
    dtype = next(model0.parameters()).dtype
    run = _Run(cfg, copy.deepcopy(model0), P, dtype)
    groups = [{"params": run.params}]
    if s2["learn_nu"]:
        run.nu_param = models2.Nu(s2["nu_init"], s2["nu_eps"], dtype)
        groups.append({"params": [run.nu_param.eta], "weight_decay": 0.0})
    if s2["reg_type"] == "adamw":
        opt = torch.optim.AdamW(groups, lr=tr["lr"], weight_decay=s2["reg_weight"])
    else:
        opt = torch.optim.Adam(groups, lr=tr["lr"])
    if tr["lr_schedule"] == "cosine":
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=int(tr["steps"]), eta_min=tr["lr_final"])
    elif tr["lr_schedule"] == "const":
        sched = None
    else:
        raise ValueError("train.lr_schedule must be 'const' or 'cosine'")
    resample = s2["colloc_strategy"] == "every_k" and run.need_pde
    if resample and resampler is None:
        raise ValueError("colloc_strategy = 'every_k' needs a resampler")
    es = _EarlyStop(run, P, dtype) if s2["n_val"] > 0 else None
    S, every = int(tr["steps"]), int(tr["log_every"])
    ck, diag = set(s2["checkpoints"]), set(s2["diag_steps"])
    lr = lambda: float(opt.param_groups[0]["lr"])

    def observe(k):                                    # state after k updates
        if es is not None and (k % s2["val_every"] == 0 or k == S):
            es.check(k)
        if k in ck:
            run.add_checkpoint(k)
        if k in diag:
            run.add_diag(k, lr())

    t_start = time.perf_counter()
    for k in range(S):
        if resample and k > 0 and k % s2["colloc_every"] == 0:
            x, t = resampler.draw()
            run.D["pde"] = (torch.as_tensor(x, dtype=dtype), torch.as_tensor(t, dtype=dtype))
        observe(k)
        opt.zero_grad(set_to_none=True)
        T, loss, reg = run.objective()
        if k % every == 0:
            run.add_log(k, T, loss, reg, lr())
        _finite(loss, k)
        loss.backward()
        if k in diag:
            before = run.flat_params()
            opt.step()
            run.diag[-1]["update_norm"] = float((run.flat_params() - before).norm())
        else:
            opt.step()
        if sched is not None:
            sched.step()
    train_time = time.perf_counter() - t_start - sum(run.times.values())
    observe(S)
    T, loss, reg = run.objective()
    run.add_log(S, T, loss, reg, lr())
    extra = {"loss_evals": S, "grad_evals": S, "closure_calls": 0, "stop_reason": "steps",
             "resample_draws": resampler.draws if resample else 0}
    if es is not None:
        extra.update(es.result(S))
    return _result(run, train_time, S, extra)


def continue_training(cfg, model0, P):
    """Continue a trained model with L-BFGS or a fresh-state Adam control (I1). Counts are gradient evaluations."""
    s2 = cfg["suite"]["s2"]
    dtype = torch.float64 if s2["continue_dtype"] == "float64" else torch.float32
    run = _Run(cfg, copy.deepcopy(model0).to(dtype), P, dtype)
    budget, every = int(s2["closure_budget"]), int(cfg["train"]["log_every"])
    pending_ck = sorted(k for k in set(s2["checkpoints"]) if 0 < k <= budget)
    pending_diag = sorted(k for k in set(s2["diag_steps"]) if 0 < k < budget)
    calls, outer, last_outer, stop_reason = 0, 0, 0, "budget"
    lbfgs = s2["continue_opt"] == "lbfgs"
    lr = s2["lbfgs_lr"] if lbfgs else s2["continue_lr"]
    ck_steps = {}                                       # requested count -> count at which it was stored

    def observe():
        if pending_diag and calls >= pending_diag[0]:
            run.add_diag(calls, lr)
            while pending_diag and calls >= pending_diag[0]:
                pending_diag.pop(0)
        while pending_ck and calls >= pending_ck[0]:
            ck_steps[pending_ck.pop(0)] = calls
            run.add_checkpoint(calls)

    def record():
        T, loss, reg = run.objective()
        run.add_log(calls, T, loss, reg, lr)

    record()
    if s2["diag_steps"]:
        run.add_diag(0, lr)
    t_start = time.perf_counter()
    if lbfgs:
        opt = torch.optim.LBFGS(run.params, lr=lr, max_iter=int(s2["lbfgs_max_iter"]),
                                history_size=int(s2["lbfgs_history"]), line_search_fn="strong_wolfe",
                                tolerance_grad=s2["lbfgs_tolerance_grad"], tolerance_change=s2["lbfgs_tolerance_change"])

        scale = float(s2["lbfgs_loss_scale"])

        def closure():
            nonlocal calls
            calls += 1
            opt.zero_grad(set_to_none=True)
            _, loss, _ = run.objective()
            _finite(loss, calls)
            if scale != 1.0:                        # logs and diagnostics keep the unscaled loss
                loss = scale * loss
            loss.backward()
            return loss

        while calls < budget:
            before, start = run.flat_params(), calls
            opt.step(closure)
            outer, last_outer = outer + 1, calls - start
            record()
            observe()
            if torch.equal(before, run.flat_params()):   # line search found no step
                stop_reason = "stalled"
                break
    else:
        opt = torch.optim.Adam(run.params, lr=lr)
        while calls < budget:
            opt.zero_grad(set_to_none=True)
            T, loss, reg = run.objective()
            _finite(loss, calls)
            loss.backward()
            opt.step()
            calls, outer, last_outer = calls + 1, outer + 1, 1
            if calls % every == 0 or calls == budget:
                record()
            observe()
    train_time = time.perf_counter() - t_start - sum(run.times.values())
    if s2["diag_steps"]:
        run.add_diag(calls, lr)
    extra = {"loss_evals": calls, "grad_evals": calls, "closure_calls": calls if lbfgs else 0,
             "outer_calls": outer, "last_outer_calls": last_outer, "stop_reason": stop_reason,
             "lbfgs_history_len": len(next(iter(opt.state.values())).get("old_dirs", [])) if lbfgs else 0,
             "checkpoint_counts": ck_steps, "resample_draws": 0}
    return _result(run, train_time, calls, extra)


def write_csv(path, rows, columns):
    """Empty cells for values that were not computed (NaN)."""
    with open(path, "w") as f:
        f.write(",".join(columns) + "\n")
        for r in rows:
            f.write(",".join("" if (isinstance(r[c], float) and np.isnan(r[c])) else repr(r[c]) for c in columns) + "\n")
