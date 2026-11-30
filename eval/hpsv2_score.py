"""Score a generated folder with HPSv2 (loads the model once, batched).

    python -m eval.hpsv2_score outputs/sdxl_cfg_s20 [--version v2.0]

Reads ``<dir>/metadata.csv`` (written by scripts/generate.py) and writes
``<dir>/scores_hpsv2.csv`` (v2.0) or ``<dir>/scores_hpsv2.1.csv`` (v2.1), each with an
``hpsv2`` column. Paper numbers use HPSv2 (v2.0).
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm

_MODEL = {}


def load_hps(version: str = "v2.0", device: str = "cuda"):
    key = (version, device)
    if key in _MODEL:
        return _MODEL[key]
    import huggingface_hub
    from hpsv2.src.open_clip import create_model_and_transforms, get_tokenizer
    from hpsv2.utils import hps_version_map

    model, _, preprocess = create_model_and_transforms(
        # pretrained=None: the HPS checkpoint holds the full state_dict, so skip the 4GB LAION download
        "ViT-H-14", None, precision="amp", device=device, jit=False,
        force_quick_gelu=False, force_custom_text=False, force_patch_dropout=False,
        force_image_size=None, pretrained_image=False, image_mean=None, image_std=None,
        light_augmentation=True, aug_cfg={}, output_dict=True,
        with_score_predictor=False, with_region_predictor=False,
    )
    cp = huggingface_hub.hf_hub_download("xswu/HPSv2", hps_version_map[version])
    state = torch.load(cp, map_location=device, weights_only=False)
    model.load_state_dict(state["state_dict"])
    model.eval().to(device)
    tok = get_tokenizer("ViT-H-14")
    _MODEL[key] = (model, preprocess, tok)
    return _MODEL[key]


@torch.no_grad()
def score_pairs(images: list, prompts: list[str], version="v2.0", batch_size=16, device="cuda"):
    model, preprocess, tok = load_hps(version, device)
    out = []
    for i in tqdm(range(0, len(images), batch_size), desc="HPSv2"):
        ims = [im if isinstance(im, Image.Image) else Image.open(im) for im in images[i : i + batch_size]]
        x = torch.stack([preprocess(im.convert("RGB")) for im in ims]).to(device)
        t = tok(prompts[i : i + batch_size]).to(device)
        with torch.autocast("cuda", dtype=torch.float16):
            o = model(x, t)
            s = (o["image_features"] * o["text_features"]).sum(-1)  # diagonal of logits
        out += s.float().cpu().tolist()
    return out


def scores_filename(version: str) -> str:
    return "scores_hpsv2.csv" if version == "v2.0" else f"scores_hps{version}.csv"


def score_dir(d: str | Path, version="v2.0", batch_size=16):
    d = Path(d)
    meta = pd.read_csv(d / "metadata.csv")
    paths = [str(d / f) for f in meta["file"]]
    meta["hpsv2"] = score_pairs(paths, meta["prompt"].tolist(), version, batch_size)
    meta.to_csv(d / scores_filename(version), index=False)
    return meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--version", default="v2.0", choices=["v2.0", "v2.1"])
    ap.add_argument("--batch-size", type=int, default=16)
    a = ap.parse_args()
    for d in a.dirs:
        m = score_dir(d, a.version, a.batch_size)
        by_style = m.groupby("style")["hpsv2"].mean().round(4).to_dict() if "style" in m else {}
        print(f"{d}: HPS{a.version}={m['hpsv2'].mean():.4f}  n={len(m)}  {by_style}")
