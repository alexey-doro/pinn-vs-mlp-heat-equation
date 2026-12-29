"""Run a suite: python scripts/run_baseline.py --config configs/baseline/E2.toml [--set a.b=v ...] [--desc "text"] [--resume 3]

Every call creates a NEW outputs/baseline/run_NNN folder (never overwrites). --list prints the cases without running.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")          # one thread per process
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import csv
import datetime
import json
import multiprocessing as mp
import platform
import re
import subprocess
import sys
import time
from pathlib import Path

from heatpinn import config as cfgmod
from heatpinn import data
from heatpinn import exact
from heatpinn import experiments
from heatpinn import paths


def default_workers():
    """P = number of performance cores - 1, at least 1."""
    try:
        p = int(subprocess.check_output(["sysctl", "-n", "hw.perflevel0.physicalcpu"], text=True).strip())
    except Exception:
        p = (os.cpu_count() or 2)
    return max(1, p - 1)


def next_run_dir(results):
    """<results>/run_NNN with NNN = max existing + 1 (atomic mkdir, retries on a race)."""
    results.mkdir(parents=True, exist_ok=True)
    while True:
        nums = [int(m.group(1)) for p in results.iterdir() if (m := re.fullmatch(r"run_(\d+)", p.name))]
        d = results / f"run_{max(nums, default=0) + 1:03d}"
        try:
            d.mkdir()
            return d
        except FileExistsError:
            continue


def update_index(results):
    """<results>/INDEX.csv rebuilt from all meta.json files."""
    rows = []
    for p in sorted(results.glob("run_*/meta.json")):
        m = json.loads(p.read_text())
        rows.append([p.parent.name, m.get("date"), m.get("description"), json.dumps(m.get("diff_from_default"), ensure_ascii=False),
                     m.get("n_cases"), m.get("n_done")])
    tmp = results / "INDEX.csv.tmp"
    with open(tmp, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run_id", "date", "description", "diff_from_default", "n_cases", "n_done"])
        w.writerows(rows)
    tmp.replace(results / "INDEX.csv")


def preflight_all(cases):
    """Preflight for every distinct data configuration; raises PreflightError before anything is trained."""
    blocks, seen = [], set()
    for c in cases:
        key = json.dumps([c["cfg"]["problem"], c["cfg"]["data"], c["seed"], c["n_obs"], c["grid"], c["sigma"]], sort_keys=True)
        if key in seen:
            continue
        seen.add(key)
        text, _, _ = data.preflight(c["cfg"], c["seed"], c["n_obs"], c["sigma"], c["grid"])
        blocks.append(f"### case {c['id']}\n{text}\n")
    return "\n".join(blocks)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config"); ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--desc", default=""); ap.add_argument("--resume", type=int)
    ap.add_argument("--workers", type=int); ap.add_argument("--results-dir", default=str(paths.OUTPUTS / "baseline"))
    ap.add_argument("--list", action="store_true", help="print the cases and exit")
    a = ap.parse_args(argv)
    results = Path(a.results_dir)

    if a.resume is not None:                                   # same folder, frozen config and overrides
        run_dir = results / f"run_{a.resume:03d}"
        meta = json.loads((run_dir / "meta.json").read_text())
        cfg = cfgmod.load_config(run_dir / "config_resolved.toml")
        overrides = meta["set_overrides"]
    else:
        cfg = cfgmod.load_config(a.config, a.set)
        if a.desc:
            cfg["description"] = a.desc
        overrides = a.set
    cases = experiments.expand(cfg, overrides)
    if a.list:
        for c in cases:
            print(c["id"])
        n_pde = sum(1 for c in cases if c["cfg"]["train"]["w_pde"] > 0)
        print(f"{len(cases)} cases ({n_pde} with w_pde > 0), steps = {sorted({c['cfg']['train']['steps'] for c in cases})}")
        return 0
    if a.resume is None:
        try:
            pre = preflight_all(cases)
        except exact.PreflightError as e:
            print(f"PREFLIGHT FAILED: {e}"); return 2
        run_dir = next_run_dir(results)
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
        # points.npz of the run: the first case (all cases save their own points.npz in cases/<id>/)
        s0 = exact.get_series(cases[0]["cfg"]["problem"])
        c0 = cases[0]
        data.save_points(run_dir / "points.npz", data.build_points(c0["cfg"], c0["seed"], c0["n_obs"], c0["sigma"], c0["grid"], s0))
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    update_index(results)
    workers = a.workers or default_workers()
    todo = [(str(run_dir), c) for c in cases]
    print(f"{run_dir.name}: {len(cases)} cases, {workers} workers", flush=True)
    log = open(run_dir / "logs" / "run.log", "a")
    n_err, t0 = 0, time.perf_counter()
    ctx = mp.get_context("spawn")
    try:
        with ctx.Pool(workers, initializer=_init) as pool:
            for i, r in enumerate(pool.imap_unordered(experiments.run_case, todo, chunksize=1), 1):
                line = f"[{i}/{len(todo)}] {r['id']}: {r['status']}" + (f" wall={r['wall_s']:.1f}s rmse={r['rmse']:.3e}" if r["status"] == "done"
                                                                         else f" {r.get('error', '')}")
                n_err += r["status"] == "error"
                print(line, flush=True); log.write(f"{datetime.datetime.now().isoformat(timespec='seconds')} {line}\n"); log.flush()
    except KeyboardInterrupt:
        print("interrupted; continue with --resume", int(run_dir.name[4:])); return 130
    df = experiments.collect_metrics(run_dir)
    meta["n_done"] = 0 if df is None else len(df)
    meta["finished"] = datetime.datetime.now().isoformat(timespec="seconds")
    meta["elapsed_s"] = time.perf_counter() - t0
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    update_index(results)
    print(f"done: {meta['n_done']}/{len(cases)} cases, {n_err} errors, {meta['elapsed_s']:.1f}s")
    return 1 if n_err else 0


def _init():
    import torch
    torch.set_num_threads(1)


if __name__ == "__main__":
    sys.exit(main())
