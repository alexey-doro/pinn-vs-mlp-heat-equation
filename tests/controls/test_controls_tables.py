"""The saved tables of the control experiments and the evidence ledger."""
import sys

import numpy as np
import pandas as pd

from heatpinn import paths

sys.path.insert(0, str(paths.ROOT / "scripts" / "controls"))
import evidence_ledger                            # noqa: E402

TABLES = paths.CONTROLS / "tables"


def table(name, base=TABLES):
    return pd.read_csv(base / name, low_memory=False)


def test_ledger_values_follow_from_the_files():
    df = pd.read_csv(evidence_ledger.LEDGER, dtype=str, keep_default_na=False)
    cache = {}
    for row in df.to_dict("records"):
        observed = evidence_ledger.evaluate(row, cache)
        met = evidence_ledger.check(row["expected"], observed)[1]
        assert np.isclose(observed, float(row["observed"]), rtol=1e-6, atol=1e-12), row["claim_id"]
        assert row["status"] == ("ok" if met else "MISMATCH") and (met or row["note"]), row["claim_id"]
    assert df.claim_id.is_unique and set(df.card) == {f"4.{i}" for i in range(1, 12)}


def test_interior_rmse_uses_the_saved_models():
    interior = table("interior.csv")
    run = paths.run_dir(paths.BASELINE, 4)
    m = interior[interior.series == "E2"].merge(table("metrics.csv", run)[["id", "rmse"]], on="id", suffixes=("", "_saved"))
    assert len(m) == 48 and np.allclose(m.rmse, m.rmse_saved, rtol=1e-5)
    assert table("interior_pairs.csv").query("series == 'E2'").pinn_wins.sum() == 24


def test_two_independent_reduced_fits_agree():
    ours = table("plateau.csv")
    other = table("two_parameter_model_results.csv", paths.TABLES)
    m = ours.merge(other[other.main_series & (other.regime == "R1")], on=["run", "id"], suffixes=("", "_ext"))
    assert len(m) == len(ours) == 24
    assert np.allclose(m.free_rmse, m.rmse_two_param, rtol=1e-3) and np.allclose(m.b, m.b_ext, atol=1e-3)


def test_e7_pairs_and_historical_audit_sizes():
    pairs = table("E7_paired.csv")
    assert len(pairs) == 270 and pairs.groupby("steps").size().tolist() == [135, 135]
    audit = table("historical_audit.csv")
    assert len(audit) == 126 and audit.weights_sha.nunique() == 114
