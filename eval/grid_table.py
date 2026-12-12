"""Turn results/d_grid_compare.csv into the tables for the report.

    python -m eval.grid_table                       # default paths
    python -m eval.grid_table --compare results/d_grid_compare.csv --out results/d_grid_table

Writes
    <out>_means.csv   mean of every metric for every (cell, method)
    <out>.csv / .md   one row per grid cell (s<steps>_cfg<g>), one column per comparison,
                      "diff [lo, hi]" with * when the 95% CI excludes 0
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

# (run_a, run_b, metric, column title)
COLUMNS = [
    ("cfg", "higs", "hpsv21", "HPS: HiGS-CFG"),
    ("cfg", "higs", "imagereward", "IR: HiGS-CFG"),
    ("cfg", "higs", "clip_cos", "CLIP: HiGS-CFG"),
    ("higs", "m1", "hpsv21", "HPS: M1-HiGS"),
    ("w2.75", "m1", "hpsv21", "HPS: M1-w2.75"),
    ("w2.75", "m1", "imagereward", "IR: M1-w2.75"),
]


def cell_key(tag: str):
    m = re.fullmatch(r"s(\d+)_cfg([\d.]+)", str(tag))
    return (int(m[1]), float(m[2])) if m else (10**9, 0.0)


def fmt(r) -> str:
    star = "*" if r["significant"] else ""
    return f"{r['diff']:+.4f} [{r['diff_lo']:+.4f}, {r['diff_hi']:+.4f}]{star}"


def means_table(df: pd.DataFrame) -> pd.DataFrame:
    a = df[["tag", "run_a", "metric", "mean_a"]].rename(columns={"run_a": "method", "mean_a": "mean"})
    b = df[["tag", "run_b", "metric", "mean_b"]].rename(columns={"run_b": "method", "mean_b": "mean"})
    m = pd.concat([a, b]).drop_duplicates(["tag", "method", "metric"])
    t = m.pivot_table(index=["tag", "method"], columns="metric", values="mean").reset_index()
    t["_k"] = t["tag"].map(cell_key)
    return t.sort_values(["_k", "method"]).drop(columns="_k")


def grid_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for tag in sorted(df["tag"].unique(), key=cell_key):
        g = df[df["tag"] == tag]
        row = {"cell": tag}
        for a, b, metric, title in COLUMNS:
            hit = g[(g.run_a == a) & (g.run_b == b) & (g.metric == metric)]
            row[title] = fmt(hit.iloc[0]) if len(hit) else ""
            if a == "cfg" and b == "higs" and metric == "hpsv21" and len(hit):
                row["HPS win (HiGS)"] = f"{hit.iloc[0]['win_b']:.2f}"
        rows.append(row)
    return pd.DataFrame(rows)


def to_markdown(t: pd.DataFrame) -> str:
    cols = list(t.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in r) + " |" for r in t.itertuples(index=False)]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--compare", default="results/d_grid_compare.csv")
    ap.add_argument("--out", default="results/d_grid_table")
    a = ap.parse_args()
    df = pd.read_csv(a.compare)
    means_table(df).round(4).to_csv(f"{a.out}_means.csv", index=False)
    t = grid_table(df)
    t.to_csv(f"{a.out}.csv", index=False)
    md = to_markdown(t)
    Path(f"{a.out}.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
