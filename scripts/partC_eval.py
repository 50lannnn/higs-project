"""Part C evaluation: HPSv2.1, ImageReward, OCR (text set) + paired bootstrap vs uniform.

    python scripts/partC_eval.py                 # score everything under outputs/partC/<set>/<method>
    python scripts/partC_eval.py --summary-only  # just recompute the tables from existing scores

Per run dir writes ``scores_partC.csv`` (idx, prompt, hpsv21, imagereward[, ocr_exact, ocr_sim]).
Commits-friendly outputs:
    results/partC/per_image_scores.csv   every image, every metric
    results/partC/summary.csv            mean per (set, method, metric) + diff vs uniform with
                                         paired-bootstrap 95% CI and win rate (A's compare.paired_stats)
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from compare import paired_stats  # noqa: E402  (A's bootstrap)

REF = "uniform"
METHOD_ORDER = ["cfg", "uniform", "delta_boost", "delta_suppress", "consistency", "xattn",
                "delta_boost@energy", "delta_suppress@energy"]


def _norm(s: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", str(s).upper())


def _sim(a: str, b: str) -> float:
    """1 - normalised Levenshtein distance."""
    if not a and not b:
        return 1.0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return 1 - prev[-1] / max(len(a), len(b))


def ocr_scores(reader, path: str, target: str):
    """exact: normalised target appears in the normalised OCR text.
    sim: best char-similarity between the target and any window of the OCR text of the same length."""
    res = reader.readtext(path, detail=0)
    full = _norm("".join(res))
    t = _norm(target)
    exact = float(t in full)
    if not full:
        return exact, 0.0, " | ".join(res)
    L = len(t)
    wins = [full[i:i + L] for i in range(max(1, len(full) - L + 1))] + [_norm(r) for r in res]
    return exact, max(_sim(t, w) for w in wins), " | ".join(res)


def merge_ir(meta: pd.DataFrame, d: Path) -> pd.DataFrame:
    """ImageReward comes from scripts/partC_imagereward.py (separate env)."""
    f = d / "scores_imagereward.csv"
    meta = meta.drop(columns=["imagereward"], errors="ignore")
    if f.exists():
        meta = meta.merge(pd.read_csv(f), on="idx", how="left")
    else:
        print(f"WARNING: {f} missing -> no ImageReward for this run")
        meta["imagereward"] = np.nan
    return meta


def score_run(d: Path, models: dict, force=False):
    out = d / "scores_partC.csv"
    if out.exists() and not force:
        return merge_ir(pd.read_csv(out), d)
    meta = pd.read_csv(d / "metadata.csv")
    meta = meta[[(d / f).exists() for f in meta["file"]]].reset_index(drop=True)
    paths = [str(d / f) for f in meta["file"]]
    from eval.hpsv2_score import score_pairs

    meta["hpsv21"] = score_pairs(paths, meta["prompt"].tolist(), version="v2.1")
    if "target" in meta:
        r = [ocr_scores(models["ocr"], f, t) for f, t in zip(paths, meta["target"])]
        meta["ocr_exact"] = [x[0] for x in r]
        meta["ocr_sim"] = [x[1] for x in r]
        meta["ocr_text"] = [x[2] for x in r]
    meta.to_csv(out, index=False)
    return merge_ir(meta, d)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    metrics = [m for m in ["hpsv21", "imagereward", "ocr_exact", "ocr_sim"] if m in df]
    groups = [(s, g) for s, g in df.groupby("set")] + [("all", df)]
    for s, g in groups:
        for metric in metrics:
            gm = g.dropna(subset=[metric])
            if gm.empty or REF not in set(gm["method"]):
                continue
            ref = gm[gm.method == REF].set_index("key")[metric]
            for m in [x for x in METHOD_ORDER if x in set(gm["method"])] + sorted(set(gm["method"]) - set(METHOD_ORDER)):
                cur = gm[gm.method == m].set_index("key")[metric]
                k = ref.index.intersection(cur.index)
                row = {"set": s, "metric": metric, "method": m, "n": len(k), "mean": round(float(cur.loc[k].mean()), 4)}
                if m != REF and len(k):
                    st = paired_stats(ref.loc[k].to_numpy(), cur.loc[k].to_numpy())
                    row.update(diff_vs_uniform=round(float(st["diff"]), 4),
                               diff_ci95=f"[{st['diff_lo']:.4f}, {st['diff_hi']:.4f}]",
                               win_vs_uniform=round(float(st["win"]), 3),
                               win_ci95=f"[{st['win_lo']:.3f}, {st['win_hi']:.3f}]",
                               significant=bool(st["diff_lo"] > 0 or st["diff_hi"] < 0))
                rows.append(row)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="outputs/partC")
    ap.add_argument("--sets", nargs="+", default=["general", "hands", "text"])
    ap.add_argument("--summary-only", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    models = {}
    if not a.summary_only:
        import easyocr

        models["ocr"] = easyocr.Reader(["en"], gpu=True, verbose=False)

    frames = []
    for s in a.sets:
        for d in sorted((ROOT / a.root / s).glob("*")):
            if not (d / "metadata.csv").exists():
                continue
            if a.summary_only and not (d / "scores_partC.csv").exists():
                continue
            m = score_run(d, models, a.force) if not a.summary_only else merge_ir(pd.read_csv(d / "scores_partC.csv"), d)
            m["set"], m["method"] = s, d.name
            frames.append(m)
            print(f"{s}/{d.name}: n={len(m)} hps2.1={m['hpsv21'].mean():.4f} IR={m['imagereward'].mean():.3f}"
                  + (f" ocr_exact={m['ocr_exact'].mean():.2f} ocr_sim={m['ocr_sim'].mean():.3f}" if "ocr_exact" in m else ""),
                  flush=True)
    df = pd.concat(frames, ignore_index=True)
    df["key"] = df["set"] + "/" + df["idx"].astype(str)
    keep = [c for c in ["set", "method", "idx", "seed", "prompt", "style", "target", "hpsv21", "imagereward",
                        "ocr_exact", "ocr_sim", "ocr_text"] if c in df]
    res = ROOT / "results/partC"
    df[keep].to_csv(res / "per_image_scores.csv", index=False)
    summ = summarize(df)
    summ.to_csv(res / "summary.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 500):
        print(summ.to_string(index=False))


if __name__ == "__main__":
    main()
