"""Score run folders with every metric D reports, then merge them into one file.

    python -m eval.score_all outputs/grid/s20_cfg2.5/*            # all metrics
    python -m eval.score_all DIR ... --skip ir                     # without ImageReward
    python -m eval.score_all DIR ... --ir-python "/path/to/envs/higs-ir/bin/python"

Per folder (must hold ``metadata.csv`` and every image it lists):
    scores_hpsv2.1.csv      HPSv2.1 (A's eval/hpsv2_score.py; the paper's numbers are v2.1)
    scores_clipscore.csv    CLIP cos / CLIP-S / clipped pixels (eval/clipscore.py)
    scores_imagereward.csv  ImageReward, run in the higs-ir env (eval/imagereward_score.py)
    scores_all.csv          idx, prompt, style, seed, file + hpsv21, imagereward, clip_cos,
                            clipscore, clipped   <- what eval/compare_all.py reads

Finished score files are reused, so re-running only fills in what is missing.
"""
from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
HPS_FILE = "scores_hpsv2.1.csv"
CLIP_FILE = "scores_clipscore.csv"
IR_FILE = "scores_imagereward.csv"
EDGE_FILE = "scores_edge.csv"  # ControlNet only (eval/edge_f1.py)
ALL_FILE = "scores_all.csv"
DEFAULT_IR = os.environ.get("IR_PY", "conda run --no-capture-output -n higs-ir python")


def complete(d: Path) -> bool:
    if not (d / "metadata.csv").exists():
        return False
    meta = pd.read_csv(d / "metadata.csv")
    return all((d / f).exists() for f in meta["file"])


def done(d: Path, name: str) -> bool:
    f = d / name
    return f.exists() and len(pd.read_csv(f)) == len(pd.read_csv(d / "metadata.csv"))


def merge(d: str | Path) -> pd.DataFrame:
    """Join the per-metric files of one folder on ``idx`` (missing metrics are left out)."""
    d = Path(d)
    meta = pd.read_csv(d / "metadata.csv")
    keep = [c for c in ("idx", "prompt", "style", "seed", "file") if c in meta]
    out = meta[keep].copy()
    parts = [(HPS_FILE, {"hpsv2": "hpsv21"}, ["hpsv21"]),
             (IR_FILE, {}, ["imagereward"]),
             (CLIP_FILE, {}, ["clip_cos", "clipscore", "clipped"]),
             (EDGE_FILE, {}, ["edge_f1", "edge_precision", "edge_recall"])]
    for name, ren, cols in parts:
        f = d / name
        if not f.exists():
            continue
        s = pd.read_csv(f).rename(columns=ren)
        out = out.merge(s[["idx"] + [c for c in cols if c in s]], on="idx", how="left")
    out.to_csv(d / ALL_FILE, index=False)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--skip", nargs="*", default=[], choices=["hps", "clip", "ir"])
    ap.add_argument("--ir-python", default=DEFAULT_IR,
                    help="command that runs python in the ImageReward env (default: $IR_PY or conda run -n higs-ir)")
    a = ap.parse_args()

    dirs = []
    for d in map(Path, a.dirs):
        if complete(d):
            dirs.append(d)
        elif (d / "metadata.csv").exists():
            print(f"WARNING {d}: images missing, not scored", flush=True)
    if not dirs:
        sys.exit("nothing to score")

    if "hps" not in a.skip:
        todo = [d for d in dirs if not done(d, HPS_FILE)]
        if todo:
            from eval.hpsv2_score import score_dir
            for d in todo:
                m = score_dir(d, "v2.1")
                print(f"{d}: HPSv2.1={m['hpsv2'].mean():.4f}", flush=True)
    if "clip" not in a.skip:
        todo = [d for d in dirs if not done(d, CLIP_FILE)]
        if todo:
            from eval import clipscore
            for d in todo:
                s = clipscore.score_dir(d)
                print(f"{d}: CLIP cos={s.clip_cos.mean():.4f}", flush=True)
    if "ir" not in a.skip:
        todo = [str(d) for d in dirs if not done(d, IR_FILE)]
        if todo:
            # free the GPU before the second process loads its model
            try:
                import torch
                torch.cuda.empty_cache()
            except ImportError:
                pass
            cmd = shlex.split(a.ir_python) + ["-m", "eval.imagereward_score"] + todo
            r = subprocess.run(cmd, cwd=ROOT)
            if r.returncode:
                print(f"WARNING: ImageReward failed ({r.returncode}); set --ir-python / IR_PY "
                      "or run scripts/setup_ir_env.sh. Other metrics are kept.", flush=True)

    for d in dirs:
        m = merge(d)
        means = {c: round(m[c].mean(), 4) for c in ("hpsv21", "imagereward", "clip_cos", "clipped") if c in m}
        print(f"{d}: {means}", flush=True)


if __name__ == "__main__":
    main()
