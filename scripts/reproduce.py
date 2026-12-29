"""Re-run all post-processing from the saved results in an isolated copy and compare with the published files.
No network is trained and nothing in results/, figures/ or docs/ is written.

  .venv/bin/python scripts/reproduce.py              # tables and reports of all three parts, then the comparison
  .venv/bin/python scripts/reproduce.py --figures    # also rebuild the figures of every baseline run

The copy is outputs/reproduction/; it is deleted and rebuilt on every call.
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
COPY = ROOT / "outputs" / "reproduction"
MARKER = ".reproduction-copy"
PARTS = ("src", "scripts", "configs", "results", "figures", "docs")
PUBLISHED = ("results", "figures", "docs")
E6_RUNS = (4, 5, 6, 8, 9, 10)          # baseline runs with the residual-bound post-processing
MODES_RUN = 11                          # E4: mode amplitudes
CONTROLS = ("interior_grid", "mode24", "reduced_models", "paired_controls", "historical_audit")   # scripts/controls/


def snapshot():
    """Checksum of every published file (rebuilt points.npz files are not published)."""
    return {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for d in PUBLISHED for p in sorted((ROOT / d).rglob("*")) if p.is_file() and p.name not in ("points.npz", ".DS_Store")}


def make_copy():
    if COPY.exists():
        if not (COPY / MARKER).exists():
            sys.exit(f"{COPY} exists and was not made by this script; remove it first")
        shutil.rmtree(COPY)
    COPY.mkdir(parents=True)
    (COPY / MARKER).touch()
    skip = shutil.ignore_patterns("__pycache__", "*.egg-info", "points.npz", ".DS_Store")
    for part in PARTS:
        shutil.copytree(ROOT / part, COPY / part, ignore=skip)


def environment():
    """The copy's package must be imported instead of the installed (editable) one, also by worker processes."""
    env = dict(os.environ, PYTHONPATH=str(COPY / "src"), PYTHONDONTWRITEBYTECODE="1", MPLBACKEND="Agg")
    found = subprocess.run([sys.executable, "-c", "import heatpinn.paths as p; print(p.__file__); print(p.ROOT)"],
                           cwd=COPY, env=env, capture_output=True, text=True, check=True).stdout.split("\n")
    if not Path(found[0]).resolve().is_relative_to(COPY.resolve()) or Path(found[1]).resolve() != COPY.resolve():
        sys.exit(f"heatpinn is imported from {found[0]}, not from the copy; aborting")
    print(f"isolated: heatpinn from {Path(found[0]).relative_to(ROOT)}")
    return env


def steps(figures):
    out = [["-m", "heatpinn.pointstore", "--check"]]
    out += [["scripts/baseline/e6.py", "--run", str(n)] for n in E6_RUNS]
    out += [["scripts/baseline/e6.py", "--run", str(MODES_RUN), "--modes"]]
    if figures:
        runs = sorted(int(p.name[4:]) for p in (ROOT / "results" / "baseline").glob("*/run_*"))
        out += [["scripts/baseline/visualization.py", "--run", str(n)] for n in runs]
        out += [["scripts/baseline/visualization.py", "--run", "7", "--f18", "7,4,5"]]
    out += [["scripts/baseline/visualization.py", "--series", "all"],
            ["scripts/baseline/summarize.py"],
            ["scripts/analysis/run_all.py"]]
    out += [[f"scripts/controls/{name}.py"] for name in (*CONTROLS, "evidence_ledger", "export_report_figures")]
    return out


def same_csv(a, b):
    x, y = pd.read_csv(a, low_memory=False), pd.read_csv(b, low_memory=False)
    if list(x.columns) != list(y.columns) or len(x) != len(y):
        return False
    for c in x.columns:
        if pd.api.types.is_numeric_dtype(x[c]) and pd.api.types.is_numeric_dtype(y[c]):
            if not np.allclose(x[c].astype(float), y[c].astype(float), rtol=1e-9, atol=1e-12, equal_nan=True):
                return False
        elif not x[c].fillna("").astype(str).equals(y[c].fillna("").astype(str)):
            return False
    return True


def same_npz(a, b):
    with np.load(a) as x, np.load(b) as y:
        return sorted(x.files) == sorted(y.files) and all(np.array_equal(x[k], y[k]) for k in x.files)


def compare():
    """Numerical files of the copy against the published ones. Figures are not compared (they carry dates)."""
    checks = {".csv": same_csv, ".npz": same_npz,
              ".json": lambda a, b: json.loads(a.read_text()) == json.loads(b.read_text()),
              ".md": lambda a, b: a.read_text() == b.read_text()}
    checked, different = 0, []
    for d in PUBLISHED:
        for p in sorted((ROOT / d).rglob("*")):
            if p.suffix in checks and p.name != "points.npz" and "points_store" not in p.parts:
                q = COPY / p.relative_to(ROOT)
                checked += 1
                if not q.exists() or (p.read_bytes() != q.read_bytes() and not checks[p.suffix](p, q)):
                    different.append(p.relative_to(ROOT).as_posix())
    return checked, different


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--figures", action="store_true", help="also rebuild the figures of every baseline run")
    a = ap.parse_args()
    before = snapshot()
    make_copy()
    env = environment()
    log = COPY / "reproduce.log"
    with open(log, "w") as f:
        for args in steps(a.figures):
            print("run", " ".join(args), flush=True)
            if subprocess.run([sys.executable, "-B", *args], cwd=COPY, env=env, stdout=f, stderr=f).returncode:
                sys.exit(f"step failed, see {log}")
    after = snapshot()
    if after != before:
        changed = sorted(k for k in before.keys() | after.keys() if before.get(k) != after.get(k))
        sys.exit("published files changed during the run: " + ", ".join(changed[:20]))
    checked, different = compare()
    print(f"published files unchanged: {len(before)}; numerical files compared: {checked}; different: {len(different)}")
    print("\n".join(different[:40]))
    sys.exit(1 if different else 0)


if __name__ == "__main__":
    main()
