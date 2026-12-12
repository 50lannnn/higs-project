"""ImageReward for generated folders. Runs in its OWN env (``higs-ir``): the image-reward
package pins old transformers / timm and breaks the main env. Set it up once with
``bash scripts/setup_ir_env.sh``. Normally called by ``eval/score_all.py``; by hand:

    conda activate higs-ir
    python -m eval.imagereward_score outputs/grid/s20_cfg2.5/cfg ...

Writes ``<dir>/scores_imagereward.csv`` (idx, imagereward). Skips folders already scored.
Only needs pandas / torch / ImageReward (no import of the rest of the repo).
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

FILE = "scores_imagereward.csv"


def main(dirs: list[str]):
    import torch
    import ImageReward as RM

    model = None
    for d in map(Path, dirs):
        meta = pd.read_csv(d / "metadata.csv")
        out = d / FILE
        if out.exists() and len(pd.read_csv(out)) == len(meta):
            print(f"{d}: ImageReward already done", flush=True)
            continue
        missing = [f for f in meta["file"] if not (d / f).exists()]
        if missing:
            print(f"{d}: {len(missing)} images missing, skipped", flush=True)
            continue
        if model is None:
            model = RM.load("ImageReward-v1.0")
        with torch.no_grad():
            s = [float(model.score(p, str(d / f))) for p, f in zip(meta["prompt"], meta["file"])]
        pd.DataFrame({"idx": meta["idx"], "imagereward": s}).to_csv(out, index=False)
        print(f"{d}: ImageReward={sum(s) / len(s):.4f}  n={len(s)}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
