"""Paired comparison of two scored runs on every metric (same prompts and seeds).

    python -m eval.compare_all outputs/grid/s20_cfg2.5/cfg outputs/grid/s20_cfg2.5/higs \
        --tag s20_cfg2.5 --out results/d_grid_compare.csv

Reads ``scores_all.csv`` (eval/score_all.py) in both folders and pairs images by ``idx``.
For each metric: mean of A and B, mean difference B - A and win rate of B (ties count 1/2),
both with paired-bootstrap 95% CIs (A's ``scripts/compare.paired_stats``).
A difference whose CI contains 0 is not a result.

``--out`` keeps one row per (tag, run_a, run_b, metric): re-running replaces the old row.
For ``clipped`` lower is better, so its win rate counts B having FEWER clipped pixels.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from compare import paired_stats  # noqa: E402  (A's bootstrap)

METRICS = ["hpsv21", "imagereward", "clip_cos", "clipped", "edge_f1"]  # edge_f1: ControlNet runs only
LOWER_IS_BETTER = {"clipped"}
KEY = ["tag", "run_a", "run_b", "metric"]


def run_name(d: str | Path) -> str:
    return Path(d).name


def compare(a_dir, b_dir, tag: str = "", metrics=METRICS, n_boot: int = 2000) -> pd.DataFrame:
    A = pd.read_csv(Path(a_dir) / "scores_all.csv")
    B = pd.read_csv(Path(b_dir) / "scores_all.csv")
    rows = []
    for k in metrics:
        if k not in A or k not in B:
            continue
        m = A[["idx", k]].merge(B[["idx", k]], on="idx", suffixes=("_a", "_b")).dropna()
        if len(m) < len(A) or len(m) < len(B):
            print(f"WARNING {tag} {k}: only {len(m)} paired images (A={len(A)}, B={len(B)})")
        a, b = m[f"{k}_a"].to_numpy(float), m[f"{k}_b"].to_numpy(float)
        sign = -1.0 if k in LOWER_IS_BETTER else 1.0
        st = paired_stats(a, b, n_boot)
        win = paired_stats(sign * a, sign * b, n_boot)
        rows.append({
            "tag": tag, "run_a": run_name(a_dir), "run_b": run_name(b_dir), "metric": k, "n": len(m),
            "mean_a": round(float(a.mean()), 4), "mean_b": round(float(b.mean()), 4),
            "diff": round(float(st["diff"]), 4),
            "diff_lo": round(float(st["diff_lo"]), 4), "diff_hi": round(float(st["diff_hi"]), 4),
            "win_b": round(float(win["win"]), 3),
            "win_lo": round(float(win["win_lo"]), 3), "win_hi": round(float(win["win_hi"]), 3),
            "significant": bool(st["diff_lo"] > 0 or st["diff_hi"] < 0),
        })
    return pd.DataFrame(rows)


def upsert(new: pd.DataFrame, out: str | Path) -> pd.DataFrame:
    out = Path(out)
    if out.exists():
        old = pd.read_csv(out)
        old = old[~old.set_index(KEY).index.isin(new.set_index(KEY).index)]
        new = pd.concat([old, new], ignore_index=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    new.to_csv(out, index=False)
    return new


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a", help="baseline run dir")
    ap.add_argument("b", help="method run dir")
    ap.add_argument("--tag", default="", help="e.g. the grid cell, s20_cfg2.5")
    ap.add_argument("--metrics", nargs="*", default=METRICS)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    r = compare(a.a, a.b, a.tag, a.metrics, a.n_boot)
    with pd.option_context("display.width", 200):
        print(r.drop(columns=["tag"]).to_string(index=False))
    if a.out:
        upsert(r, a.out)


if __name__ == "__main__":
    main()
