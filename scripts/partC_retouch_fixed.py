"""Retouch test without looking at the target image: one fixed setting for every image.

    python scripts/partC_retouch_fixed.py DEV_ROOT TEST_ROOT OUT_ROOT

partC_saturation_test.py matches each image to the same prompt's HiGS image, which uses
information we would not have at sampling time. Here the change is learned once on the dev set
(median over prompts) and then applied unchanged to every test image:
    sharp     add g x (fine detail), g fixed
    contrast  scale luminance around its mean by c, then shift by b
    sat       multiply HSV saturation by k
Pairs: cfg2.5 -> higs and cfg7.5 -> cfg7.5+higs. Writes OUT_ROOT/<src>__fixed_of__<ref>/ and
OUT_ROOT/fixed_params.csv. Score with partC_fdg_score.py and partC_imagereward.py.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from partC_saturation_test import fine, image, lum, rgb  # noqa: E402

PAIRS = [("cfg2.5", "higs"), ("cfg7.5", "cfg7.5+higs")]


def stats(im):
    x = rgb(im)
    y = lum(x)
    return y.mean(), y.std(), fine(y).std(), np.asarray(im.convert("HSV"))[..., 1].astype(np.float32).mean()


def learn(dev, src, ref):
    files = pd.read_csv(dev / src / "metadata.csv")["file"]
    s = np.array([stats(Image.open(dev / src / f)) for f in files])
    r = np.array([stats(Image.open(dev / ref / f)) for f in files])
    return {"sharp_gain": float(np.median(r[:, 2] / s[:, 2])), "contrast": float(np.median(r[:, 1] / s[:, 1])),
            "shift": float(np.median(r[:, 0] - s[:, 0])), "sat": float(np.median(r[:, 3] / s[:, 3]))}


def apply(im, p):
    x = rgb(im)
    x = np.clip(x + (p["sharp_gain"] - 1.0) * fine(lum(x))[..., None], 0, 255)
    y = lum(x)
    x = x + ((y - y.mean()) * (p["contrast"] - 1.0) + p["shift"])[..., None]
    hsv = np.array(image(x).convert("HSV"))
    hsv[..., 1] = np.clip(hsv[..., 1].astype(np.float32) * p["sat"], 0, 255).round().astype(np.uint8)
    return Image.fromarray(hsv, "HSV").convert("RGB")


def main():
    dev, test, out_root = map(Path, sys.argv[1:4])
    rows = []
    for src, ref in PAIRS:
        p = learn(dev, src, ref)
        rows.append({"src": src, "ref": ref, **p})
        out = out_root / f"{src}__fixed_of__{ref}"
        out.mkdir(parents=True, exist_ok=True)
        meta = pd.read_csv(test / src / "metadata.csv")
        for f in meta["file"]:
            if not (out / f).exists():
                apply(Image.open(test / src / f), p).save(out / f)
        meta.to_csv(out / "metadata.csv", index=False)
        print(out.name, p, flush=True)
    pd.DataFrame(rows).to_csv(out_root / "fixed_params.csv", index=False)


if __name__ == "__main__":
    main()
