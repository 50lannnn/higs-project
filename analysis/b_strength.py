"""Part B: HPS gain vs. total applied guidance strength (strength-matched comparison).

    python analysis/b_strength.py results/b_dev100.csv outputs/dev100 [--base higs]

For every run with a trace: strength = mean over images of sum_k scale_k * ||filtered dD_k||
(the total magnitude HiGS actually added), relative to the paper baseline. Fits the
"w-only" curve through the baseline-w runs (w*, higs) and reports each method's
residual above that curve = gain NOT explained by simply pushing harder.
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("compare_csv")
    ap.add_argument("outputs")
    ap.add_argument("--base", default="higs")
    a = ap.parse_args()
    cmp_ = pd.read_csv(a.compare_csv)
    out = Path(a.outputs)
    rows = []
    for name in [a.base] + [r.split("/")[-1] for r in cmp_.run_b if not r.endswith("/" + a.base)]:
        tr_p = out / name / "trace.csv"
        if not tr_p.exists():
            continue
        tr = pd.read_csv(tr_p)
        strength = (tr.scale * tr.filt_norm).fillna(0).groupby(tr.gen).sum().mean()
        r = cmp_[cmp_.run_b.str.endswith("/" + name) & cmp_.run_a.str.endswith("/" + a.base)]
        diff = 0.0 if name == a.base else float(r["diff"].iloc[-1])
        ci = "" if name == a.base else r["diff_ci95"].iloc[-1]
        rows.append({"run": name, "strength": strength, "diff": diff, "ci": ci})
    df = pd.DataFrame(rows).drop_duplicates("run", keep="last")
    df["rel_strength"] = df.strength / df.loc[df.run == a.base, "strength"].iloc[0]
    wruns = df[df.run.str.fullmatch(r"w[\d.]+") | (df.run == a.base)]
    deg = 2 if len(wruns) >= 4 else 1
    coef = np.polyfit(wruns.rel_strength, wruns["diff"], deg)
    df["w_curve"] = np.polyval(coef, df.rel_strength)
    df["residual"] = df["diff"] - df.w_curve
    print(f"w-only curve (deg {deg}) through {list(wruns.run)}")
    print(df.sort_values("rel_strength").round(4).to_string(index=False))
    df.to_csv(Path(a.compare_csv).with_name(Path(a.compare_csv).stem + "_strength.csv"), index=False)


if __name__ == "__main__":
    main()
