"""Step-1 analyses (energy, E6 bounds, amplitude) on the series-2 models. No training.

The per-model functions of post_bounds / post_energy / post_amplitude are reused unchanged; the Gate-1 tables and
figures are not touched: every output here has the prefix new_.
"""
import numpy as np
import pandas as pd

import common as C
import amplitude as PA
import bounds as PB
import energy as PE


def one_model(row):
    b, (e_sum, e_conv, e_ts) = PB.one_model(row), PE.one_model(row)
    amp = PA.one_model(row) if row["ic"] == "A" else None
    if amp is not None:                        # the reduced models assume a soft IC and no parameter penalty
        _, case = C.load(row)
        s2 = case["cfg"]["suite"]["s2"]
        if s2["ansatz"] in ("hard_ic", "hard_ic_bc") or s2["reg_type"] != "none":
            amp = (amp[0], None, None)
        elif row["id"].endswith(C.ES):         # the loss of the two-parameter fit is compared with final weights only
            amp = (amp[0], amp[1], None)
    return b, e_sum, e_conv, e_ts, amp


def main():
    rows = C.registry_s2()
    res = C.pmap(one_model, rows)
    frame = lambda items: pd.DataFrame(items).drop(columns="in_e6", errors="ignore")
    stack = lambda items: pd.concat([i for i in items if i is not None], ignore_index=True).drop(columns="in_e6")

    C.save_table(frame([r for o in res for r in o[0]["summary"]]), "new_e6_summary.csv")
    C.save_table(frame([r for o in res for r in o[0]["convergence"]]), "new_e6_quadrature_convergence.csv")
    C.save_table(frame([o[0]["trace_check"] for o in res]), "new_e6_boundary_traces.csv")
    C.save_table(stack([o[0]["series"] for o in res]), "new_e6_timeseries_I2.csv")
    C.save_table(frame([o[1] for o in res]), "new_energy_summary.csv")
    C.save_table(frame([r for o in res for r in o[2]]), "new_energy_balance_convergence.csv")
    C.save_table(stack([o[3] for o in res]), "new_energy_timeseries_I2.csv")
    for i, name in enumerate(("projection", "analytical_prediction", "two_parameter")):
        C.save_table(frame([o[4][i] for o in res if o[4] is not None and o[4][i] is not None]),
                     f"new_amplitude_{name}.csv")

    s = pd.DataFrame([r for o in res for r in o[0]["summary"]])
    print(f"{len(rows)} models; violated by bound:", s.groupby("bound").violated.sum().to_dict())
    conv = pd.DataFrame([r for o in res for r in o[2]])
    print("max balance defect by grid:", conv.groupby("grid").max_abs_defect.max().to_dict())
    print("resolved energy growth:", int((~pd.DataFrame([o[1] for o in res]).monotone).sum()))


if __name__ == "__main__":
    main()
