"""Compare two scored runs (same prompts & seeds, paired by idx).

    python scripts/compare.py outputs/repro_hps500/cfg outputs/repro_hps500/higs \
        --out results/repro_sdxl_hps500.csv

Prints the mean score of each run, the mean paired difference (B - A) and the
win rate of B over A, each with a paired-bootstrap 95% CI, plus per-style means.
Appends one summary row to ``--out``.

Rule of thumb for B/C: an improvement whose CI of ``diff`` includes 0 is not a result.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def run_name(d: str) -> str:
    p = Path(d)
    return f"{p.parent.name}/{p.name}" if p.parent.name not in ("", "outputs", ".") else p.name


def paired_stats(a: np.ndarray, b: np.ndarray, n_boot: int = 2000, seed: int = 0) -> dict:
    """Mean diff and win rate (ties count 1/2) with percentile bootstrap 95% CIs."""
    d = b - a
    w = (d > 0) + 0.5 * (d == 0)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    bd, bw = d[idx].mean(1), w[idx].mean(1)
    return {
        "diff": d.mean(), "diff_lo": np.percentile(bd, 2.5), "diff_hi": np.percentile(bd, 97.5),
        "win": w.mean(), "win_lo": np.percentile(bw, 2.5), "win_hi": np.percentile(bw, 97.5),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a", help="baseline run dir")
    ap.add_argument("b", help="method run dir")
    ap.add_argument("--scores", default="scores_hpsv2.csv", help="score file inside each run dir")
    ap.add_argument("--metric", default="hpsv2", help="column to compare")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    A = pd.read_csv(Path(args.a) / args.scores)
    B = pd.read_csv(Path(args.b) / args.scores)
    k = args.metric
    cols = ["idx", k] + (["style"] if "style" in A else [])
    m = A[cols].merge(B[["idx", k]], on="idx", suffixes=("_a", "_b"))
    if len(m) != len(A) or len(m) != len(B):
        print(f"WARNING: only {len(m)} paired images (A={len(A)}, B={len(B)})")
    a, b = m[f"{k}_a"].to_numpy(), m[f"{k}_b"].to_numpy()
    st = paired_stats(a, b, args.n_boot)

    r4 = lambda x: round(float(x), 4)  # noqa: E731
    summary = {
        "run_a": run_name(args.a), "run_b": run_name(args.b), "scores": args.scores, "n": len(m),
        f"{k}_a": r4(a.mean()), f"{k}_b": r4(b.mean()),
        "diff": r4(st["diff"]), "diff_ci95": f"[{st['diff_lo']:.4f}, {st['diff_hi']:.4f}]",
        "win_rate_b": round(float(st["win"]), 3), "win_ci95": f"[{st['win_lo']:.3f}, {st['win_hi']:.3f}]",
    }
    if "style" in m:
        for s, g in m.groupby("style"):
            summary[f"{s}_a"] = r4(g[f"{k}_a"].mean())
            summary[f"{s}_b"] = r4(g[f"{k}_b"].mean())
    print(pd.Series(summary).to_string())
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([summary]).to_csv(out, mode="a", header=not out.exists(), index=False)


if __name__ == "__main__":
    main()
