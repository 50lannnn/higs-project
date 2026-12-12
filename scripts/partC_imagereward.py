"""ImageReward scores for Part C runs. Needs its own env (the image-reward package pins
old transformers / timm and breaks the main env):

    conda create -n higs-ir python=3.11 -y && conda activate higs-ir
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
    pip install image-reward openai-clip "transformers==4.44.2" "huggingface_hub<0.26" pandas
    python scripts/partC_imagereward.py outputs/partC/*/*

Writes ``<run>/scores_imagereward.csv`` (idx, imagereward); scripts/partC_eval.py merges it.
"""
import sys
from pathlib import Path

import pandas as pd
import torch

import ImageReward as RM


def main(dirs):
    model = RM.load("ImageReward-v1.0")
    for d in map(Path, dirs):
        if not (d / "metadata.csv").exists():
            continue
        out = d / "scores_imagereward.csv"
        meta = pd.read_csv(d / "metadata.csv")
        meta = meta[[(d / f).exists() for f in meta["file"]]]
        if out.exists() and len(pd.read_csv(out)) == len(meta):
            continue
        with torch.no_grad():
            s = [float(model.score(p, str(d / f))) for p, f in zip(meta["prompt"], meta["file"])]
        pd.DataFrame({"idx": meta["idx"], "imagereward": s}).to_csv(out, index=False)
        print(f"{d}: IR={sum(s) / len(s):.3f} n={len(s)}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
