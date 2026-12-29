"""Fill `observed` and `status` of docs/evidence_ledger.csv from saved and derived files.

Each row names a CSV file, a pandas query (`filter`) and an `aggregation` "function:column" with function
mean, sum, min, max, value (exactly one row), count or nunique. "a / b" with two filters "f1 || f2" is a ratio.
`expected` is the number as written in the documents; it is met within half a unit of its last digit, or, with a
leading "<=" or "<", as an upper bound. A MISMATCH is never removed by editing `expected`; it needs a `note`. Column names with ":" or "." are referred to with "_" instead.
"""
import sys
from decimal import Decimal

import pandas as pd

from heatpinn import paths

LEDGER = paths.DOCS / "evidence_ledger.csv"
FUNCTIONS = ("mean", "sum", "min", "max", "value", "count", "nunique")


def aggregate(table, query, what):
    rows = table.query(query) if query else table
    name, _, column = what.partition(":")
    if name not in FUNCTIONS or rows.empty and name != "count":
        raise ValueError(f"cannot evaluate {what!r} on {len(rows)} rows of filter {query!r}")
    if name == "count":
        return float(len(rows))
    if name == "value":
        if len(rows) != 1:
            raise ValueError(f"filter {query!r} gives {len(rows)} rows, expected one")
        return float(rows[column].iloc[0])
    return float(getattr(rows[column], name)())


def evaluate(row, cache):
    if row["files"] not in cache:
        t = pd.read_csv(paths.ROOT / row["files"], low_memory=False)
        cache[row["files"]] = t.rename(columns=lambda c: c.replace(":", "_").replace(".", "_"))
    table = cache[row["files"]]
    parts = row["aggregation"].split(" / ")
    queries = row["filter"].split(" || ")
    if len(parts) == 1:
        return aggregate(table, queries[0], parts[0])
    num, den = (aggregate(table, q, p) for q, p in zip(queries, parts, strict=True))
    return num / den


def check(expected, observed):
    """(tolerance text, met)."""
    for op in ("<=", "<"):
        if expected.startswith(op):
            bound = float(expected[len(op):])
            return "upper bound", observed <= bound if op == "<=" else observed < bound
    value = Decimal(expected)
    exponent = value.as_tuple().exponent
    half = float(Decimal(5).scaleb(exponent - 1)) if exponent < 0 else 0.5
    return f"{half:g}", abs(observed - float(value)) <= half * (1 + 1e-9)


def main():
    df = pd.read_csv(LEDGER, dtype=str, keep_default_na=False)
    cache = {}
    for i, row in df.iterrows():
        observed = evaluate(row, cache)
        tolerance, met = check(row["expected"], observed)
        df.loc[i, ["observed", "tolerance", "status"]] = f"{observed:.8g}", tolerance, "ok" if met else "MISMATCH"
    df.to_csv(LEDGER, index=False, lineterminator="\n")
    bad = df[df.status != "ok"]
    print(f"evidence ledger: {len(df)} claims, {len(bad)} mismatches")
    if len(bad):
        print(bad[["claim_id", "expected", "observed"]].to_string(index=False))
    return 1 if (bad.note == "").any() else 0               # an unexplained mismatch is an error


if __name__ == "__main__":
    sys.exit(main())
