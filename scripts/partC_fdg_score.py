"""HPSv2.1 + colour saturation for every finished run under the given folders (skips scored runs).

    python scripts/partC_fdg_score.py OUT/dev      # then, in the higs-ir env:
    python scripts/partC_imagereward.py OUT/dev/*
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

from eval.hpsv2_score import score_dir  # noqa: E402

for root in sys.argv[1:]:
    for d in sorted(p for p in Path(root).iterdir() if (p / "metadata.csv").exists()):
        meta = pd.read_csv(d / "metadata.csv")
        if not all((d / f).exists() for f in meta["file"]):
            print(f"{d.name}: not finished, skipped", flush=True)
            continue
        if not (d / "scores_hpsv2.1.csv").exists():
            m = score_dir(d, "v2.1")
            print(f"{d.name}: HPSv2.1={m['hpsv2'].mean():.4f}", flush=True)
        if not (d / "saturation.csv").exists():
            sat = [np.asarray(Image.open(d / f).convert("HSV").resize((256, 256)))[..., 1].mean() / 255
                   for f in meta["file"]]
            pd.DataFrame({"idx": meta["idx"], "saturation": sat}).to_csv(d / "saturation.csv", index=False)
print("SCORE_DONE", flush=True)
