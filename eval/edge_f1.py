"""How well a ControlNet output follows its edge map: edge F1 with a small tolerance.

    python -m eval.edge_f1 outputs/controlnet/cfg2.5_c0.5/cfg outputs/controlnet/cfg2.5_c0.5/higs

For each image: Canny edges of the output (same thresholds as the control) vs the control's
edges. An edge pixel counts as matched if the other map has an edge within ``tol`` pixels.
    precision = matched output edges / output edges   (does it draw edges that aren't asked for?)
    recall    = matched control edges / control edges  (does it keep the requested edges?)
    edge_f1   = 2PR / (P + R)
The control maps are in ``<run>/../control/`` (scripts/controlnet_generate.py).
Writes ``<run>/scores_edge.csv`` (idx, edge_precision, edge_recall, edge_f1).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

FILE = "scores_edge.csv"


def edge_scores(out_edges: np.ndarray, ctrl_edges: np.ndarray, tol: int = 2) -> dict:
    """Both inputs: 2D arrays, nonzero = edge."""
    import cv2

    o, c = out_edges > 0, ctrl_edges > 0
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tol + 1, 2 * tol + 1))
    c_near = cv2.dilate(c.astype(np.uint8), k) > 0
    o_near = cv2.dilate(o.astype(np.uint8), k) > 0
    p = float((o & c_near).sum() / max(o.sum(), 1))
    r = float((c & o_near).sum() / max(c.sum(), 1))
    f = 0.0 if p + r == 0 else 2 * p * r / (p + r)
    return {"edge_precision": p, "edge_recall": r, "edge_f1": f}


def score_dir(d: str | Path, tol: int = 2, low: int = 100, high: int = 200) -> pd.DataFrame:
    import cv2
    from PIL import Image

    d = Path(d)
    ctrl = d.parent / "control"
    meta = pd.read_csv(d / "metadata.csv")
    rows = []
    for idx, f in zip(meta["idx"], meta["file"]):
        g = cv2.cvtColor(np.asarray(Image.open(d / f).convert("RGB")), cv2.COLOR_RGB2GRAY)
        oe = cv2.Canny(g, low, high)
        ce = np.asarray(Image.open(ctrl / f).convert("L"))
        rows.append({"idx": int(idx), **edge_scores(oe, ce, tol)})
    out = pd.DataFrame(rows)
    out.to_csv(d / FILE, index=False)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--tol", type=int, default=2)
    a = ap.parse_args()
    for d in a.dirs:
        s = score_dir(d, a.tol)
        print(f"{d}: edge F1={s.edge_f1.mean():.4f}  P={s.edge_precision.mean():.4f}  R={s.edge_recall.mean():.4f}")
