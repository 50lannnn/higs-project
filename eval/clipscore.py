"""CLIP Score and clipped-pixel share for generated folders (main env, uses open_clip).

    python -m eval.clipscore outputs/grid/s20_cfg2.5/cfg outputs/grid/s20_cfg2.5/higs

CLIP ViT-B/32 with the original OpenAI weights (``ViT-B-32-quickgelu`` / ``openai`` in
open_clip, the same weights as the ``clip`` package Part C used).

Writes ``<dir>/scores_clipscore.csv`` with, per image (``idx``):
    clip_cos   cosine(image, prompt). The paper's "CLIP Score" (Table 5: ~0.31 on SDXL) is
               this raw cosine, so compare with the paper using this column.
    clipscore  2.5 * max(cos, 0), the CLIP-S of Hessel et al. 2021 (Part C's ``clipscore``, ~0.83).
    clipped    share of pixels whose brightest channel is 255 or darkest is 0
               (blown highlights / crushed shadows; Part C uses it to spot over-pushing).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

FILE = "scores_clipscore.csv"
_MODEL = {}


def load_clip(device: str = "cuda"):
    if device not in _MODEL:
        import open_clip

        model, _, preprocess = open_clip.create_model_and_transforms(
            "ViT-B-32-quickgelu", pretrained="openai", device=device)
        model.eval()
        _MODEL[device] = (model, preprocess, open_clip.get_tokenizer("ViT-B-32-quickgelu"))
    return _MODEL[device]


def clipped_share(im) -> float:
    a = np.asarray(im)
    return float(((a.max(-1) == 255) | (a.min(-1) == 0)).mean())


def score_dir(d: str | Path, batch_size: int = 32, device: str = "cuda") -> pd.DataFrame:
    import torch
    from PIL import Image

    d = Path(d)
    model, preprocess, tok = load_clip(device)
    meta = pd.read_csv(d / "metadata.csv")
    rows = []
    with torch.no_grad():
        for i in range(0, len(meta), batch_size):
            b = meta.iloc[i : i + batch_size]
            ims = [Image.open(d / f).convert("RGB") for f in b["file"]]
            x = torch.stack([preprocess(im) for im in ims]).to(device)
            t = tok(b["prompt"].tolist()).to(device)  # truncates to 77 tokens
            fi = torch.nn.functional.normalize(model.encode_image(x).float(), dim=-1)
            ft = torch.nn.functional.normalize(model.encode_text(t).float(), dim=-1)
            cos = (fi * ft).sum(-1).cpu().tolist()
            for idx, c, im in zip(b["idx"], cos, ims):
                rows.append({"idx": int(idx), "clip_cos": c, "clipscore": 2.5 * max(c, 0.0),
                             "clipped": clipped_share(im)})
    out = pd.DataFrame(rows)
    out.to_csv(d / FILE, index=False)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--batch-size", type=int, default=32)
    a = ap.parse_args()
    for d in a.dirs:
        s = score_dir(d, a.batch_size)
        print(f"{d}: CLIP cos={s.clip_cos.mean():.4f}  CLIP-S={s.clipscore.mean():.4f}  "
              f"clipped={s.clipped.mean():.4f}  n={len(s)}")
