"""Part C main experiment: CFG / HiGS uniform / spatial masks on 3 prompt sets.

    python scripts/partC_run.py                                   # everything
    python scripts/partC_run.py --sets hands --methods uniform delta_boost
    python scripts/partC_run.py --set sampling.steps=10           # extra overrides for every run

Images -> outputs/partC/<set>/<method>/ (gitignored), via A's scripts/generate.run,
so seeds (= idx), metadata.csv, config.yaml and higs_stats.csv are the same as A's runs.
Timing per run is appended to results/partC/timing.csv.

methods:
    cfg            configs/sdxl_cfg.yaml          (no HiGS)
    baseline       configs/sdxl_higs.yaml         (A's HiGS, for the equality check)
    uniform / delta_boost / delta_suppress / consistency / xattn
                   configs/sdxl_spatial.yaml with higs.mask_type=<method>
    <mask>@energy  same mask with higs.normalize=energy
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import pandas as pd  # noqa: E402

from higs.config import load_config  # noqa: E402

SETS = {
    "general": "results/partC/prompts_general.csv",
    "hands": "results/partC/prompts_hands.csv",
    "text": "results/partC/prompts_text.csv",
}
METHODS = ["cfg", "uniform", "delta_boost", "delta_suppress", "consistency", "xattn"]


def method_config(method: str, prompts: dict, out_dir: str, extra: list[str] | None = None) -> dict:
    ov = [f"output.dir={out_dir}", "sampling.batch_size=1"]  # bs=1: each image regenerable alone
    for k, v in prompts.items():
        ov.append(f"prompts.{k}={v}")
    if method == "cfg":
        path = "configs/sdxl_cfg.yaml"
    elif method == "baseline":
        path = "configs/sdxl_higs.yaml"
    else:
        mask, _, norm = method.partition("@")
        path = "configs/sdxl_spatial.yaml"
        ov.append(f"higs.mask_type={mask}")
        if norm:
            ov.append(f"higs.normalize={norm}")
    return load_config(ROOT / path, ov + list(extra or []))


class XAttnContext:
    """Install the cross-attention store + extras provider only for xattn runs."""

    def __init__(self, pipe, method: str):
        self.pipe, self.on = pipe, method.startswith("xattn")
        self.store = None

    def __enter__(self):
        if self.on:
            from higs.spatial_xattn import XAttnStore
            from higs.variants.spatial_adaptive import set_extras_provider

            self.store = XAttnStore(self.pipe).install()
            set_extras_provider(self.store.extras)
        return self.store

    def __exit__(self, *exc):
        if self.store is not None:
            from higs.variants.spatial_adaptive import set_extras_provider

            set_extras_provider(None)
            self.store.remove()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="+", default=list(SETS))
    ap.add_argument("--methods", nargs="+", default=METHODS)
    ap.add_argument("--out", default="outputs/partC")
    ap.add_argument("--n", type=int, default=None, help="only the first n prompts of each set")
    ap.add_argument("--set", nargs="*", default=[], help="extra dotted overrides for every run")
    a = ap.parse_args()

    from generate import run
    from pipelines import disable_higs, load_pipeline

    pipe = None
    timing = ROOT / "results/partC/timing.csv"
    for s in a.sets:
        for m in a.methods:
            prompts = {"set": "file", "path": str(ROOT / SETS[s]), "n": a.n if a.n else "null"}
            cfg = method_config(m, prompts, f"{a.out}/{s}/{m}", a.set)
            if pipe is None:
                pipe = load_pipeline(cfg["model"])
            disable_higs(pipe)  # generate.run only enables; never leave a previous HiGS attached
            n_before = len(list(Path(cfg["output"]["dir"]).glob("*.png")))
            t0 = time.time()
            with XAttnContext(pipe, m):
                run(cfg, pipe)
            dt = time.time() - t0
            n_new = len(list(Path(cfg["output"]["dir"]).glob("*.png"))) - n_before
            if n_new:
                row = {"set": s, "method": m, "n_images": n_new, "seconds": round(dt, 1),
                       "s_per_img": round(dt / n_new, 2)}
                pd.DataFrame([row]).to_csv(timing, mode="a", header=not timing.exists(), index=False)
    disable_higs(pipe) if pipe is not None else None


if __name__ == "__main__":
    main()
