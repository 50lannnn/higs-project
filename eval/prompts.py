"""Prompt sets.

* ``hps``      : HPSv2 benchmark (anime / concept-art / paintings / photo, 800 each).
                 ``n`` prompts are taken stratified over the 4 styles with a fixed seed,
                 so every config / teammate gets the *same* subset.
* ``file``     : a .txt (one prompt per line) or .csv with a ``prompt`` column.
* ``list``     : prompts given inline in the config (``prompts.items``).
"""
from __future__ import annotations

import random
from pathlib import Path

HPS_STYLES = ["anime", "concept-art", "paintings", "photo"]


def load_hps_prompts(n: int | None = 500, seed: int = 0, styles=HPS_STYLES):
    import hpsv2

    allp = hpsv2.benchmark_prompts("all")
    rows = []
    per_style = None if n is None else n // len(styles)
    for s in styles:
        idx = list(range(len(allp[s])))
        if per_style is not None:
            idx = sorted(random.Random(f"{seed}-{s}").sample(idx, per_style))
        rows += [{"prompt": allp[s][i], "style": s, "src_index": i} for i in idx]
    return rows


def load_prompts(pcfg: dict):
    kind = pcfg.get("set", "hps")
    if kind == "hps":
        return load_hps_prompts(pcfg.get("n", 500), pcfg.get("seed", 0))
    if kind == "file":
        path = Path(pcfg["path"])
        if path.suffix == ".csv":
            import pandas as pd

            df = pd.read_csv(path)
            rows = df.to_dict("records")
        else:
            lines = [l.strip() for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
            rows = [{"prompt": l} for l in lines]
    elif kind == "list":
        rows = [{"prompt": p} for p in pcfg["items"]]
    else:
        raise ValueError(f"unknown prompt set {kind}")
    n = pcfg.get("n")
    return rows[:n] if n else rows
