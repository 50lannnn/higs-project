"""Do simple look changes alone move the scores? Post-processing only, no new images.

    python scripts/partC_saturation_test.py OUT/dev OUT/sat

Every image of ``src`` is changed so that one property equals that of the same prompt's image in
``ref``; the content stays that of ``src``. Properties:
    sat       mean HSV saturation
    contrast  mean and std of the luminance
    sharp     std of the luminance's fine detail (unsharp mask, sigma 1.5 px)
    all       sharp, then contrast, then sat
Score OUT/sat with partC_fdg_score.py + partC_imagereward.py, then compare with OUT/dev/<src>.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import gaussian_filter

SAT = [("cfg2.5", "higs"), ("cfg5", "cfg5+higs"), ("cfg7.5", "cfg7.5+higs"),  # plain CFG as vivid as HiGS
       ("higs", "cfg2.5"), ("cfg5+higs", "cfg5"),                             # HiGS as dull as plain CFG
       ("fdg2.5-7.5+higs", "cfg5+higs")]
JOBS = [("sat", s, r) for s, r in SAT] + [(k, s, r) for k in ("contrast", "sharp", "all")
                                          for s, r in (("cfg2.5", "higs"), ("cfg5", "cfg5+higs"))]


def rgb(im):
    return np.asarray(im.convert("RGB"), dtype=np.float32)


def lum(x):
    return x @ np.array([0.299, 0.587, 0.114], dtype=np.float32)


def fine(y):
    return y - gaussian_filter(y, 1.5)


def image(x):
    return Image.fromarray(np.clip(x, 0, 255).round().astype(np.uint8), "RGB")


def sat(src, ref):
    target = np.asarray(ref.convert("HSV"))[..., 1].mean()
    hsv = np.array(src.convert("HSV"))
    s = hsv[..., 1].astype(np.float32)
    lo, hi = 0.0, 20.0
    for _ in range(30):  # mean(min(k * s, 255)) grows with k
        k = (lo + hi) / 2
        lo, hi = (k, hi) if np.minimum(s * k, 255).mean() < target else (lo, k)
    hsv[..., 1] = np.minimum(s * lo, 255).round().astype(np.uint8)
    return Image.fromarray(hsv, "HSV").convert("RGB")


def contrast(src, ref):
    x = rgb(src)
    y, yr = lum(x), lum(rgb(ref))
    new = (y - y.mean()) * (yr.std() / max(y.std(), 1e-3)) + yr.mean()
    return image(x + (new - y)[..., None])  # same shift on R, G, B


def sharp(src, ref):
    target = fine(lum(rgb(ref))).std()
    x = rgb(src)
    for _ in range(5):
        h = fine(lum(x))
        x = np.clip(x + (target / max(h.std(), 1e-3) - 1.0) * h[..., None], 0, 255)
    return image(x)


def all_(src, ref):
    return sat(contrast(sharp(src, ref), ref), ref)


KINDS = {"sat": sat, "contrast": contrast, "sharp": sharp, "all": all_}


def main():
    src_root, out_root = Path(sys.argv[1]), Path(sys.argv[2])
    for kind, src, ref in [a.split(":") for a in sys.argv[3:]] or JOBS:  # e.g. all:cfg2.5:higs
        out = out_root / f"{src}__{kind}_of__{ref}"
        out.mkdir(parents=True, exist_ok=True)
        meta = pd.read_csv(src_root / src / "metadata.csv")
        for f in meta["file"]:
            if not (out / f).exists():
                KINDS[kind](Image.open(src_root / src / f), Image.open(src_root / ref / f)).save(out / f)
        meta.to_csv(out / "metadata.csv", index=False)
        print(out.name, flush=True)


if __name__ == "__main__":
    main()
