"""Repository layout and lookup of saved runs by identifier. Saved results are grouped by research task:
results/<stage>/<task>/run_NNN; new runs go to outputs/<stage>/run_NNN."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "configs"
RESULTS = ROOT / "results"
BASELINE = RESULTS / "baseline"
EXTENSIONS = RESULTS / "extensions"
CONTROLS = RESULTS / "controls"
TABLES = EXTENSIONS / "tables"
REGISTRY = RESULTS / "registry"
FIGURES = ROOT / "figures"
DOCS = ROOT / "docs"
OUTPUTS = ROOT / "outputs"


def run_dirs(base):
    """Run folders below `base` (flat or one task level deep), ordered by run identifier."""
    base = Path(base)
    return sorted((p for p in [*base.glob("run_*"), *base.glob("*/run_*")] if p.is_dir()), key=lambda p: p.name)


def run_dir(base, run):
    """The folder of one run; `run` is a number or a name such as 'run_004'."""
    name = f"run_{run:03d}" if isinstance(run, int) else str(run)
    found = [p for p in run_dirs(base) if p.name == name]
    if len(found) != 1:
        raise FileNotFoundError(f"{len(found)} folders named {name} below {base}")
    return found[0]


def resolve_run(text):
    """A run reference as stored in configs and results: an identifier, a path, or the form used before the
    reorganization ('results/run_NNN', 'stage2/results/run_NNN')."""
    text = str(text)
    if re.fullmatch(r"(results/)?run_\d+", text):
        return run_dir(BASELINE, text.split("/")[-1])
    if re.fullmatch(r"stage2/results/run_\d+", text):
        return run_dir(EXTENSIONS, text.split("/")[-1])
    p = Path(text)
    return p if p.is_absolute() else ROOT / p
