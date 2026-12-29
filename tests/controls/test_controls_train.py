"""The two training options of the control experiments: off by default, weight decay, wall-clock budget."""
import pytest
import torch

from heatpinn import config
from heatpinn import data
from heatpinn import exact
from heatpinn import models
from heatpinn import train
from heatpinn.extensions import config as config2

STEPS = 300


def setup(*sets):
    cfg = config.load_config(None, [f"train.steps={STEPS}", *sets])
    P = data.build_points(cfg, 42, 20, 0.05, None, exact.get_series(cfg["problem"]))
    return cfg, P, models.make_model(cfg, 42)


def reference(cfg, P, model0, weight_decay=0.0):
    """The plain loop of the main protocol: full-batch Adam with the cosine schedule."""
    tr = cfg["train"]
    D = train._tensors(P, torch.float32)
    model = models.clone_model(model0)
    opt = torch.optim.Adam(model.parameters(), lr=tr["lr"], weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=tr["steps"], eta_min=tr["lr_final"])
    for _ in range(tr["steps"]):
        opt.zero_grad(set_to_none=True)
        train.total_loss(train.loss_terms(model, D, tr, train.nu_model(cfg), tr["w_pde"] > 0), tr).backward()
        opt.step()
        sched.step()
    return model


def same(a, b):
    return all(torch.equal(p, q) for p, q in zip(a.parameters(), b.parameters()))


def test_options_are_off_by_default():
    tr = config.load_config()["train"]
    assert tr["weight_decay"] == 0 and tr["time_budget_s"] == 0


@pytest.mark.parametrize("w_pde", [0.0, 1.0])
def test_switched_off_gives_the_same_weights_bit_for_bit(w_pde):
    cfg, P, m0 = setup(f"train.w_pde={w_pde}")
    saved_before = {**cfg, "train": {k: v for k, v in cfg["train"].items() if k not in ("weight_decay", "time_budget_s")}}
    want = reference(cfg, P, m0)
    for c in (cfg, saved_before):                     # configs saved before the options existed have no such keys
        got = train.train(c, m0, P)
        assert got["steps"] == STEPS and same(got["model"], want)


def test_weight_decay_is_coupled_adam_decay():
    cfg, P, m0 = setup("train.w_pde=0.0", "train.weight_decay=0.0001")
    got = train.train(cfg, m0, P)["model"]
    assert same(got, reference(cfg, P, m0, 0.0001)) and not same(got, reference(cfg, P, m0))


def test_time_budget_stops_training():
    budget = 0.5
    cfg, P, m0 = setup('train.lr_schedule="const"', f"train.time_budget_s={budget}")
    cfg["train"]["steps"] = 10 ** 7
    res = train.train(cfg, m0, P)
    assert 1 <= res["steps"] < 10 ** 7 and res["log"][-1]["step"] == res["steps"]
    assert budget <= res["train_time_s"] < 2 * budget
    assert train.plateau_flags(res["log"], res["steps"])["last_over_tail_median"] > 0


def test_plateau_flags_of_a_run_shorter_than_the_log_period():
    log = [{"step": 0, "loss": 1.0}, {"step": 40, "loss": 0.5}]
    assert train.plateau_flags(log, 40)["last_over_tail_median"] == 0.5


@pytest.mark.parametrize("sets", [[], ['train.lr_schedule="const"', "train.lbfgs_steps=5"],
                                  ['train.lr_schedule="const"', "train.time_budget_s=-1"]])
def test_time_budget_needs_constant_rate_and_no_lbfgs(sets):
    cfg, P, m0 = setup("train.time_budget_s=1.0", *sets)
    with pytest.raises(ValueError):
        train.train(cfg, m0, P)


@pytest.mark.parametrize("key", ["train.weight_decay=0.0001", "train.time_budget_s=1.0"])
def test_extension_stage_rejects_the_options(key):
    with pytest.raises(ValueError):
        config2.validate(config2.load_config(None, [key]))
