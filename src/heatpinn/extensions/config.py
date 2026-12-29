"""Series-2 config: default.toml -> stage2_default.toml -> suite file -> --set overrides."""
from heatpinn import config as cfgmod
from heatpinn.paths import ROOT

S2_DEFAULTS_PATH = ROOT / "configs" / "extensions" / "defaults.toml"
S2_KEYS = tuple(cfgmod._read(S2_DEFAULTS_PATH)["suite"]["s2"])
ANSATZ = ("none", "hard_ic_bc", "hard_ic", "hard_bc")


def check_keys(cfg):
    """`suite` is a free section for the series-1 loader, so typos in suite.s2 are caught here."""
    unknown = sorted(set(cfg["suite"]["s2"]) - set(S2_KEYS))
    if unknown:
        raise KeyError(f"unknown suite.s2 keys: {unknown}")


def load_config(path=None, overrides=()):
    cfg = cfgmod.load_config(S2_DEFAULTS_PATH)
    if path is not None:
        cfgmod._merge(cfg, cfgmod._read(path))
    cfgmod.apply_overrides(cfg, overrides)
    check_keys(cfg)
    return cfg


def validate(cfg):
    """Consistency of one resolved case; raises ValueError before anything is trained."""
    check_keys(cfg)
    s2, tr, d = cfg["suite"]["s2"], cfg["train"], cfg["data"]
    T = cfg["problem"]["T"]

    def need(ok, msg):
        if not ok:
            raise ValueError(msg)

    need(s2["ansatz"] in ANSATZ, f"suite.s2.ansatz must be one of {ANSATZ}")
    hard_ic = s2["ansatz"] in ("hard_ic_bc", "hard_ic")
    hard_bc = s2["ansatz"] in ("hard_ic_bc", "hard_bc")
    need(not hard_ic or tr["w_ic"] == 0, "hard IC needs train.w_ic = 0")
    need(not hard_bc or tr["w_bc"] == 0, "hard BC needs train.w_bc = 0")
    full = all(list(d[k]) == [0.0, T] for k in ("obs_t_range", "colloc_t_range", "bc_t_range"))
    need(not hard_bc or full, "hard BC is not allowed in the restricted time windows of E5")
    need(s2["reg_type"] in ("none", "l2", "adamw"), "suite.s2.reg_type must be none, l2 or adamw")
    need(s2["reg_weight"] >= 0, "suite.s2.reg_weight must be >= 0")
    need(s2["reg_type"] != "none" or s2["reg_weight"] == 0, "suite.s2.reg_weight without reg_type has no effect")
    need(s2["n_val"] >= 0 and s2["val_every"] >= 1 and s2["patience"] >= 1, "bad validation settings")
    need(s2["colloc_strategy"] in ("fixed", "every_k"), "suite.s2.colloc_strategy must be fixed or every_k")
    need(s2["colloc_every"] >= 1, "suite.s2.colloc_every must be >= 1")
    need(tr["lbfgs_steps"] == 0, "train.lbfgs_steps is not used in series 2; use suite.s2.continue_opt")
    need(tr["optimizer"] == "adam", "train.optimizer must be adam")
    need(not tr.get("weight_decay") and not tr.get("time_budget_s"),
         "train.weight_decay and train.time_budget_s are not used in series 2; use suite.s2.reg_type / reg_weight")
    need(s2["continue_opt"] in ("", "lbfgs", "adam"), "suite.s2.continue_opt must be '', lbfgs or adam")
    if s2["continue_opt"]:
        need(bool(s2["parent_run"]), "continuation needs suite.s2.parent_run")
        need(s2["ansatz"] == "none" and s2["reg_type"] == "none" and not s2["learn_nu"]
             and s2["colloc_strategy"] == "fixed" and not s2["colloc_nested"] and s2["n_val"] == 0,
             "continuation supports only the plain series-1 objective")
        need(s2["closure_budget"] >= 1, "suite.s2.closure_budget must be >= 1")
        need(s2["lbfgs_loss_scale"] > 0, "suite.s2.lbfgs_loss_scale must be > 0")
    else:
        need(not s2["parent_run"], "suite.s2.parent_run without continue_opt has no effect")
    if s2["learn_nu"]:
        need(tr["w_pde"] > 0, "learn_nu needs the PDE term")
        need(s2["nu_init"] > s2["nu_eps"] > 0, "need nu_init > nu_eps > 0")
