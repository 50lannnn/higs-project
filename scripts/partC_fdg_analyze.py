"""Summarise FDG + HiGS runs: paired differences vs the paper's HiGS, and vs plain HiGS + CFG at
the same measured push (w_eff, see higs/fdg.py).

    python scripts/partC_fdg_analyze.py SCORES/dev results/partC_fdg/dev_summary.csv [--base higs]

Columns: d_<metric> = method - base (paired bootstrap 95% CI); vs_push_hps = method minus the HPS that
plain HiGS + CFG (interpolated over the cfg*+higs runs, per image) gets at the method's mean w_eff.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

METRICS = {"hps": ("scores_hpsv2.1.csv", "hpsv2"), "ir": ("scores_imagereward.csv", "imagereward"),
           "sat": ("saturation.csv", "saturation"), "w_eff": ("w_eff.csv", "w_eff")}


def load(root: Path) -> dict[str, pd.DataFrame]:
    runs = {}
    for d in sorted(p for p in root.iterdir() if (p / "scores_hpsv2.1.csv").exists()):
        cols = {}
        for k, (f, c) in METRICS.items():
            if (d / f).exists():
                cols[k] = pd.read_csv(d / f).drop_duplicates("idx", keep="last").set_index("idx")[c]
        runs[d.name] = pd.DataFrame(cols).sort_index()
    return runs


def ci(x: np.ndarray, n_boot: int = 5000) -> str:
    rng = np.random.default_rng(0)
    m = x[rng.integers(0, len(x), size=(n_boot, len(x)))].mean(1)
    return f"[{np.percentile(m, 2.5):+.4f}, {np.percentile(m, 97.5):+.4f}]"


def is_plain(name: str) -> bool:  # cfg<g>+higs, or higs (= cfg2.5+higs)
    return name == "higs" or (name.startswith("cfg") and name.endswith("+higs"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("out")
    ap.add_argument("--base", default="higs")
    a = ap.parse_args()
    runs = load(Path(a.root))
    base = runs[a.base]
    plain = sorted((n for n in runs if is_plain(n)), key=lambda n: runs[n]["w_eff"].mean())
    pw = np.array([runs[n]["w_eff"].mean() for n in plain])

    rows = []
    for name, r in runs.items():
        row = {"method": name, "n": len(r), "w_eff": round(r["w_eff"].mean(), 2)}
        for k in ("hps", "ir", "sat"):
            if k not in r or k not in base:
                continue
            row[k] = round(r[k].mean(), 4)
            if name != a.base:
                d = (r[k] - base[k]).to_numpy()
                row[f"d_{k}"], row[f"d_{k}_ci"] = round(d.mean(), 4), ci(d)
                if k == "hps":
                    row["win"] = round(((d > 0) + 0.5 * (d == 0)).mean(), 3)
        w = r["w_eff"].mean()
        if not is_plain(name) and len(plain) > 1 and pw[0] <= w <= pw[-1]:
            j = min(int(np.searchsorted(pw, w, side="right")), len(pw) - 1)
            f = (w - pw[j - 1]) / (pw[j] - pw[j - 1])
            for k in ("hps", "ir"):
                if k in r and k in base:
                    ref = (1 - f) * runs[plain[j - 1]][k] + f * runs[plain[j]][k]
                    d = (r[k] - ref).to_numpy()
                    row[f"vs_push_{k}"], row[f"vs_push_{k}_ci"] = round(d.mean(), 4), ci(d)
        rows.append(row)
    t = pd.DataFrame(rows).sort_values("hps", ascending=False)
    t.to_csv(a.out, index=False)
    with pd.option_context("display.width", 300, "display.max_columns", 30):
        print(t.to_string(index=False))


if __name__ == "__main__":
    main()
