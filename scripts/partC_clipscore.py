"""CLIPScore (Hessel et al. 2021, arXiv 2104.08718: 2.5 * max(cos, 0), CLIP ViT-B/32) and the share
of clipped pixels, for every finished run under the given folders. Run in the higs-ir env
(it has the openai ``clip`` package):

    python scripts/partC_clipscore.py OUT/test OUT/look_test

Writes <run>/scores_clipscore.csv (idx, clipscore, clipped). clipped = share of pixels whose
brightest channel is 255 or darkest channel is 0 (blown highlights / crushed shadows).
"""
import sys
from pathlib import Path

import clip
import numpy as np
import pandas as pd
import torch
from PIL import Image


@torch.no_grad()
def main(roots):
    model, prep = clip.load("ViT-B/32", device="cuda")
    for root in map(Path, roots):
        for d in sorted(p for p in root.iterdir() if (p / "metadata.csv").exists()):
            meta = pd.read_csv(d / "metadata.csv")
            out = d / "scores_clipscore.csv"
            if out.exists() or not all((d / f).exists() for f in meta["file"]):
                continue
            rows = []
            for i in range(0, len(meta), 32):
                b = meta.iloc[i : i + 32]
                ims = [Image.open(d / f).convert("RGB") for f in b["file"]]
                x = torch.stack([prep(im) for im in ims]).cuda()
                t = clip.tokenize(b["prompt"].tolist(), truncate=True).cuda()
                fi, ft = model.encode_image(x).float(), model.encode_text(t).float()
                cos = torch.nn.functional.cosine_similarity(fi, ft)
                for idx, c, im in zip(b["idx"], cos.tolist(), ims):
                    a = np.asarray(im)
                    rows.append({"idx": idx, "clipscore": 2.5 * max(c, 0.0),
                                 "clipped": float(((a.max(-1) == 255) | (a.min(-1) == 0)).mean())})
            pd.DataFrame(rows).to_csv(out, index=False)
            print(f"{d.name}: CLIPScore={np.mean([r['clipscore'] for r in rows]):.4f} "
                  f"clipped={np.mean([r['clipped'] for r in rows]):.4f}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
