"""Part B: analyse per-image, per-step HiGS traces (``higs.trace``).

    python analysis/b_trace.py outputs/dev100/higs [--cfg outputs/dev100/cfg] [--scores scores_hpsv2.1.csv]

Prints
  * per-step medians / spread of ||dD||, ||D||, step change, cos(dD_k, dD_{k-1})
    -> ``norm_ref`` / ``change_ref`` lists for the temporal variant (JSON, from a dev set)
  * with --cfg: Spearman correlation between per-image trace features and the
    HiGS-vs-CFG score gain (does the hypothesis behind M1 / M2 hold at all?)
Writes <run>/trace_summary.csv and <run>/trace_refs.json.
Assumes a fresh run (generation g == image idx), batch_size 1.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--cfg", help="CFG run dir for the gain correlation")
    ap.add_argument("--scores", default="scores_hpsv2.1.csv")
    a = ap.parse_args()
    run = Path(a.run)
    tr = pd.read_csv(run / "trace.csv")
    tr["idx"] = tr["gen"]  # batch_size 1, fresh run
    tr["rel"] = tr["diff_norm"] / tr["pred_norm"]

    g = tr.groupby("k")
    summ = pd.DataFrame({
        "t": g.t.first(),
        "scale": g.scale.median(),
        "diff_med": g.diff_norm.median(),
        "diff_cv": g.diff_norm.std() / g.diff_norm.mean(),
        "rel_med": g.rel.median(),
        "change_med": g.change.median(),
        "change_cv": g.change.std() / g.change.mean(),
        "cos_prev_med": g.cos_prev.median(),
        "cos_prev_q10": g.cos_prev.quantile(0.1),
        "cos_prev_q90": g.cos_prev.quantile(0.9),
        "cos_pred_med": g.cos_pred.median(),
    })
    pd.set_option("display.width", 200)
    print(summ.round(4).to_string())
    summ.to_csv(run / "trace_summary.csv")

    refs = {
        "norm_ref": [None if np.isnan(v) else round(float(v), 4) for v in summ.diff_med],
        "change_ref": [None if np.isnan(v) else round(float(v), 5) for v in summ.change_med],
        "cos_ref": [None if np.isnan(v) else round(float(v), 4) for v in summ.cos_prev_med],
    }
    # first step has no dD / change: fill with the next defined value
    for key in refs:
        vals = refs[key]
        first = next(v for v in vals if v is not None)
        refs[key] = [first if v is None else v for v in vals]
    (run / "trace_refs.json").write_text(json.dumps(refs))
    print("refs ->", run / "trace_refs.json")
    print(json.dumps(refs))

    if not a.cfg:
        return
    s_h = pd.read_csv(run / a.scores)
    s_c = pd.read_csv(Path(a.cfg) / a.scores)
    col = [c for c in s_h.columns if c.startswith("hps")][0]
    gain = s_h.set_index("idx")[col] - s_c.set_index("idx")[col]

    active = tr[tr.scale > 0]
    feats = pd.DataFrame({
        "mean_rel": active.groupby("idx").rel.mean(),
        "mean_diff": active.groupby("idx").diff_norm.mean(),
        "max_diff": active.groupby("idx").diff_norm.max(),
        "mean_change": active.groupby("idx").change.mean(),
        "mean_cos_prev": active.groupby("idx").cos_prev.mean(),
        "min_cos_prev": active.groupby("idx").cos_prev.min(),
        "late_diff": active[active.t < 0.6].groupby("idx").diff_norm.mean(),
    })
    feats["gain"] = gain
    feats = feats.dropna()
    print(f"\nHiGS - CFG gain ({col}): mean {feats.gain.mean():+.4f}, win {np.mean(feats.gain > 0):.2f}, n={len(feats)}")
    print("Spearman corr(feature, gain):")
    print(feats.corr(method="spearman")["gain"].drop("gain").round(3).to_string())
    # tercile view of the M1 hypothesis
    feats["diff_tercile"] = pd.qcut(feats.mean_diff, 3, labels=["low", "mid", "high"])
    print("\ngain by ||dD|| tercile:")
    print(feats.groupby("diff_tercile", observed=True).gain.agg(["mean", "count"]).round(4).to_string())
    feats.to_csv(run / "trace_features.csv")


if __name__ == "__main__":
    main()
