"""Compare two scored runs (same prompts & seeds).

    python scripts/compare.py outputs/sdxl_cfg_s20_cfg2.5 outputs/sdxl_higs_s20_cfg2.5_w1.75 \
        --out results/repro_sdxl_hps500.csv

Prints mean HPSv2 of each run and the win rate of B over A (per-image, paired by idx),
and appends a summary row to ``--out``.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def load(d):
    return pd.read_csv(Path(d) / "scores_hpsv2.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a", help="baseline run dir")
    ap.add_argument("b", help="method run dir")
    ap.add_argument("--metric", default="hpsv2")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    A, B = load(args.a), load(args.b)
    m = A[["idx", "style", args.metric]].merge(B[["idx", args.metric]], on="idx", suffixes=("_a", "_b"))
    ma, mb = m[f"{args.metric}_a"], m[f"{args.metric}_b"]
    win = float((mb > ma).mean() + 0.5 * (mb == ma).mean())
    summary = {
        "run_a": Path(args.a).name, "run_b": Path(args.b).name, "n": len(m),
        f"{args.metric}_a": round(ma.mean(), 4), f"{args.metric}_b": round(mb.mean(), 4),
        "win_rate_b": round(win, 3),
    }
    for s, g in m.groupby("style"):
        summary[f"{s}_a"] = round(g[f"{args.metric}_a"].mean(), 4)
        summary[f"{s}_b"] = round(g[f"{args.metric}_b"].mean(), 4)
    print(pd.Series(summary).to_string())
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        df = pd.DataFrame([summary])
        df.to_csv(out, mode="a", header=not out.exists(), index=False)


if __name__ == "__main__":
    main()
