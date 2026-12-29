"""Point sets of the saved runs. Many cases share identical arrays, so each distinct array is stored once in
results/points_store/ and the per-case points.npz files are rebuilt on demand, with checksum verification.

  .venv/bin/python -m heatpinn.pointstore           # rebuild missing points.npz files
  .venv/bin/python -m heatpinn.pointstore --check   # also verify every existing points.npz
"""
import argparse
import csv
import hashlib
import os
from pathlib import Path

import numpy as np

from heatpinn import paths

STORE = paths.RESULTS / "points_store"
ARRAYS, INDEX, SUMS = "points_arrays.npz", "points_index.csv", "SHA256SUMS"


def array_key(a):
    """Checksum of one array: dtype, shape and data."""
    return hashlib.sha256(f"{a.dtype.str}{a.shape}".encode() + np.ascontiguousarray(a).tobytes()).hexdigest()


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_index():
    files = {}
    with open(STORE / INDEX, newline="") as f:
        for row in csv.DictReader(f):
            files.setdefault(row["file"], []).append((row["array"], row["key"]))
    return files


def build(sources):
    """Write the store from existing points.npz files (paths below the project root)."""
    arrays, rows = {}, []
    for path in sorted(sources):
        with np.load(path) as z:
            for name in z.files:
                key = array_key(z[name])
                arrays.setdefault(key, z[name])
                rows.append((Path(path).resolve().relative_to(paths.ROOT).as_posix(), name, key))
    STORE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(STORE / ARRAYS, **arrays)
    with open(STORE / INDEX, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(("file", "array", "key"))
        w.writerows(rows)
    (STORE / SUMS).write_text("".join(f"{file_sha256(STORE / n)}  {n}\n" for n in (ARRAYS, INDEX)))
    return len({r[0] for r in rows}), len(arrays)


def check_store():
    for line in (STORE / SUMS).read_text().splitlines():
        digest, name = line.split()
        if file_sha256(STORE / name) != digest:
            raise ValueError(f"checksum mismatch: {STORE / name}")


def restore(check_existing=False):
    """Rebuild missing files; existing files are never overwritten. Returns (restored, verified) counts."""
    if not (STORE / INDEX).exists():
        return 0, 0
    files = read_index()
    todo = {f: v for f, v in files.items() if check_existing or not (paths.ROOT / f).exists()}
    if not todo:
        return 0, 0
    check_store()
    restored = verified = 0
    with np.load(STORE / ARRAYS) as z:
        cache = {}
        for name, entries in todo.items():
            out = paths.ROOT / name
            if not out.exists():
                for _, key in entries:
                    if key not in cache:
                        cache[key] = z[key]
                        if array_key(cache[key]) != key:
                            raise ValueError(f"corrupt array {key} in {STORE / ARRAYS}")
                out.parent.mkdir(parents=True, exist_ok=True)
                tmp = out.with_name(f"points.{os.getpid()}.tmp.npz")
                np.savez_compressed(tmp, **{a: cache[k] for a, k in entries})
                os.replace(tmp, out)
                restored += 1
            with np.load(out) as got:
                if sorted(got.files) != sorted(a for a, _ in entries) or any(array_key(got[a]) != k for a, k in entries):
                    raise ValueError(f"checksum mismatch: {out}")
            verified += 1
    return restored, verified


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true", help="verify every file, not only the restored ones")
    restored, verified = restore(check_existing=ap.parse_args().check)
    print(f"restored {restored}, verified {verified} points.npz files")
