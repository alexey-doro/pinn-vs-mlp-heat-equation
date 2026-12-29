"""Config loading: configs/default.toml + optional suite file + --set overrides."""
import copy
import tomllib
from pathlib import Path

from heatpinn.paths import ROOT
DEFAULT_PATH = ROOT / "configs" / "default.toml"
STRICT_SECTIONS = ("problem", "data", "model", "train", "e6")   # keys must already exist in default.toml
FREE_SECTIONS = ("suite", "sweep")                        # may contain new keys
TOP_LEVEL_KEYS = ("description",)


def _read(path):
    with open(path, "rb") as f:
        return tomllib.load(f)


def _merge(base, other, path=""):
    """Recursive merge; strict sections reject unknown keys (typo protection)."""
    for k, v in other.items():
        sec = path.split(".")[0] if path else k
        full = f"{path}.{k}" if path else k
        if not path and k not in STRICT_SECTIONS + FREE_SECTIONS + TOP_LEVEL_KEYS:
            raise KeyError(f"unknown config section/key '{full}'")
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _merge(base[k], v, full)
        else:
            if sec in STRICT_SECTIONS and path and k not in base:
                raise KeyError(f"unknown config key '{full}'")
            if isinstance(base.get(k), float) and isinstance(v, int) and not isinstance(v, bool):
                v = float(v)                      # 1 -> 1.0 for float parameters
            base[k] = v
    return base


def parse_value(text):
    """Parse a --set value as a TOML value; fall back to a plain string."""
    try:
        return tomllib.loads(f"v = {text}")["v"]
    except tomllib.TOMLDecodeError:
        return text


def load_config(path=None, overrides=()):
    """default.toml, then `path` (if given), then 'section.key=value' overrides."""
    cfg = _read(DEFAULT_PATH)
    if path is not None and Path(path).resolve() != DEFAULT_PATH.resolve():
        _merge(cfg, _read(path))
    for item in overrides:
        key, sep, val = item.partition("=")
        if not sep:
            raise ValueError(f"--set expects section.key=value, got '{item}'")
        keys = key.strip().split(".")
        d = {}
        cur = d
        for k in keys[:-1]:
            cur[k] = {}
            cur = cur[k]
        cur[keys[-1]] = parse_value(val.strip())
        if len(keys) == 1 and keys[0] not in TOP_LEVEL_KEYS:
            raise KeyError(f"--set key must be section.key, got '{key}'")
        _merge(cfg, d)
    return cfg


def flatten(cfg, prefix=""):
    out = {}
    for k, v in cfg.items():
        name = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, name + "."))
        else:
            out[name] = v
    return out


def diff_from_default(cfg):
    """Parameters that differ from default.toml (for meta.json / INDEX.csv)."""
    a, b = flatten(_read(DEFAULT_PATH)), flatten(cfg)
    return {k: v for k, v in b.items() if a.get(k, "<absent>") != v}


def set_path(cfg, dotted, value):
    """Set cfg['a']['b'] = value for 'a.b' (python value, strict key check as for --set)."""
    keys = dotted.split(".")
    d = {}
    cur = d
    for k in keys[:-1]:
        cur[k] = {}
        cur = cur[k]
    cur[keys[-1]] = value
    _merge(cfg, d)
    return cfg


def apply_overrides(cfg, items):
    """Apply a list of 'section.key=value' strings (CLI --set syntax) to cfg in place."""
    for item in items:
        key, sep, val = item.partition("=")
        if not sep:
            raise ValueError(f"--set expects section.key=value, got '{item}'")
        if "." not in key.strip():
            raise KeyError(f"--set key must be section.key, got '{key}'")
        set_path(cfg, key.strip(), parse_value(val.strip()))
    return cfg


def _fmt(v):
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, str):
        return '"' + v.replace("\\", "\\\\").replace('"', '\\"') + '"'
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_fmt(x) for x in v) + "]"
    return repr(v)


def _key(k):
    return k if k and all(c.isalnum() or c in "_-" for c in k) else '"' + k + '"'


def _is_aot(v):
    return isinstance(v, list) and len(v) > 0 and all(isinstance(i, dict) for i in v)


def dump_toml(cfg):
    """Minimal TOML writer: scalars, lists, nested tables and arrays of tables."""
    lines = []

    def emit(d, path, aot=False):
        if path:
            lines.append(f"[[{path}]]" if aot else f"[{path}]")
        for k, v in d.items():
            if not isinstance(v, dict) and not _is_aot(v):
                lines.append(f"{_key(k)} = {_fmt(v)}")
        lines.append("")
        for k, v in d.items():
            sub = f"{path}.{_key(k)}" if path else _key(k)
            if isinstance(v, dict):
                emit(v, sub)
            elif _is_aot(v):
                for item in v:
                    emit(item, sub, aot=True)

    emit(cfg, "")
    return "\n".join(lines)
