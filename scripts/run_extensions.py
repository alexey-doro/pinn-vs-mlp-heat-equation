"""Run a series-2 suite:
  python -B scripts/run_extensions.py --config configs/extensions/I25.toml [--set a.b=v ...] [--list] [--resume N]
Every call creates a NEW outputs/extensions/run_NNN folder; --resume continues one and skips finished cases.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import argparse
import datetime
import json
import multiprocessing as mp
import platform
import sys
import time
from pathlib import Path

from heatpinn.extensions import config as config2
from heatpinn import config as cfgmod
from heatpinn import exact
from heatpinn import experiments
from heatpinn.extensions import experiments as experiments2
import run_baseline as run
from heatpinn import paths
from heatpinn import pointstore


def check_results_dir(results):
    """Inside the project only outputs/ may be written: published results are never touched."""
    r = Path(results).resolve()
    out = paths.OUTPUTS.resolve()
    if paths.ROOT in (r, *r.parents) and out not in (r, *r.parents):
        raise PermissionError(f"refusing to write series-2 results to {r}")
    return r


def main(argv=None):
    pointstore.restore()
    ap = argparse.ArgumentParser()
    ap.add_argument("--config"); ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--desc", default=""); ap.add_argument("--resume", type=int)
    ap.add_argument("--workers", type=int); ap.add_argument("--results-dir", default=str(paths.OUTPUTS / "extensions"))
    ap.add_argument("--list", action="store_true", help="print the cases and exit")
    a = ap.parse_args(argv)
    results = check_results_dir(a.results_dir)

    if a.resume is not None:
        run_dir = results / f"run_{a.resume:03d}"
        meta = json.loads((run_dir / "meta.json").read_text())
        cfg = config2.load_config(run_dir / "config_resolved.toml")
        overrides = meta["set_overrides"]
    else:
        cfg = config2.load_config(a.config, a.set)
        if a.desc:
            cfg["description"] = a.desc
        overrides = a.set
    cases = experiments2.expand(cfg, overrides)
    if a.list:
        for c in cases:
            print(c["id"])
        n_pde = sum(1 for c in cases if c["cfg"]["train"]["w_pde"] > 0)
        print(f"{len(cases)} cases ({n_pde} with w_pde > 0), steps = {sorted({c['cfg']['train']['steps'] for c in cases})}")
        return 0
    if a.resume is None:
        try:
            pre = run.preflight_all(cases)
        except exact.PreflightError as e:
            print(f"PREFLIGHT FAILED: {e}"); return 2
        for c in cases:
            if c["cfg"]["suite"]["s2"]["continue_opt"]:
                experiments2.find_parent(c)                      # fail before anything is created
        run_dir = run.next_run_dir(results)
        for sub in ("cases", "figures", "logs"):
            (run_dir / sub).mkdir()
        (run_dir / "config_resolved.toml").write_text(cfgmod.dump_toml(cfg))
        (run_dir / "preflight.txt").write_text(pre)
        import numpy, pandas, torch
        meta = {"date": datetime.datetime.now().isoformat(timespec="seconds"), "command": " ".join(sys.argv),
                "description": cfg.get("description", ""), "config_file": a.config, "set_overrides": list(overrides),
                "diff_from_default": cfgmod.diff_from_default(cfg), "n_cases": len(cases),
                "versions": {"python": platform.python_version(), "torch": torch.__version__, "numpy": numpy.__version__,
                             "pandas": pandas.__version__, "platform": platform.platform()}}
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    run.update_index(results)
    workers = a.workers or run.default_workers()
    todo = [(str(run_dir), c) for c in cases]
    print(f"{run_dir.name}: {len(cases)} cases, {workers} workers", flush=True)
    log = open(run_dir / "logs" / "run.log", "a")
    n_err, t0 = 0, time.perf_counter()
    ctx = mp.get_context("spawn")
    try:
        with ctx.Pool(workers, initializer=run._init) as pool:
            for i, r in enumerate(pool.imap_unordered(experiments2.run_case, todo, chunksize=1), 1):
                line = f"[{i}/{len(todo)}] {r['id']}: {r['status']}" + (
                    f" wall={r['wall_s']:.1f}s rmse={r['rmse']:.3e}" if r["status"] == "done" else f" {r.get('error', '')}")
                n_err += r["status"] == "error"
                print(line, flush=True); log.write(f"{datetime.datetime.now().isoformat(timespec='seconds')} {line}\n"); log.flush()
    except KeyboardInterrupt:
        print("interrupted; continue with --resume", int(run_dir.name[4:])); return 130
    df = experiments.collect_metrics(run_dir)
    meta["n_done"] = 0 if df is None else len(df)
    meta["finished"] = datetime.datetime.now().isoformat(timespec="seconds")
    meta["elapsed_s"] = time.perf_counter() - t0
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    run.update_index(results)
    print(f"done: {meta['n_done']}/{len(cases)} cases, {n_err} errors, {meta['elapsed_s']:.1f}s")
    return 1 if n_err else 0


if __name__ == "__main__":
    sys.exit(main())
