"""Generate images for one config.

    python scripts/generate.py configs/sdxl_higs.yaml
    python scripts/generate.py configs/sdxl_higs.yaml --set sampling.steps=10 prompts.n=40

Writes to ``output.dir``:
    00000.png ...          images (gitignored; upload to Drive)
    metadata.csv           idx, prompt, style, seed, file   (+ any prompt-set columns)
    config.yaml            fully-resolved config (for reproducibility)
    higs_stats.csv         per-step HiGS stats (t, sigma, scale, diff_norm), if enabled

Seeds: image i uses ``sampling.seed + i`` -> CFG and HiGS runs on the same
config share the initial noise, so per-image win rates are meaningful.
Re-running skips images that already exist (resume after a crash).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import torch  # noqa: E402
from tqdm import tqdm  # noqa: E402

from eval.prompts import load_prompts  # noqa: E402
from higs import build_guidance  # noqa: E402
from higs.config import dump_config, load_config  # noqa: E402
from pipelines import enable_higs, load_pipeline  # noqa: E402


def env_info() -> dict:
    import platform

    import diffusers
    import transformers

    info = {
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "torch": torch.__version__,  # TorchVersion (a str subclass) -> yaml can't dump it as-is
        "cuda": torch.version.cuda,
        "diffusers": diffusers.__version__,
        "transformers": transformers.__version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
    }
    return {k: (None if v is None else str(v)) for k, v in info.items()}


def run(cfg: dict, pipe=None):
    out_dir = Path(cfg["output"]["dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    # build first so a bad higs.type fails before loading the model
    guidance = build_guidance(cfg.get("higs", {}))
    dump_config({**cfg, "env": env_info()}, out_dir / "config.yaml")

    rows = load_prompts(cfg["prompts"])
    s = cfg["sampling"]
    for i, r in enumerate(rows):
        r["idx"] = i
        r["seed"] = int(s["seed"]) + i
        r["file"] = f"{i:05d}.png"
    pd.DataFrame(rows).to_csv(out_dir / "metadata.csv", index=False)

    if pipe is None:
        pipe = load_pipeline(cfg["model"])
    if guidance is not None:
        enable_higs(pipe, guidance)

    todo = [r for r in rows if not (out_dir / r["file"]).exists()]
    bs = int(s.get("batch_size", 1))
    res = int(cfg["model"].get("resolution", 1024))
    stats = []
    t0 = time.time()
    for b in tqdm(range(0, len(todo), bs), desc=cfg.get("name", "gen")):
        batch = todo[b : b + bs]
        gens = [torch.Generator("cuda").manual_seed(r["seed"]) for r in batch]
        kw = dict(
            prompt=[r["prompt"] for r in batch],
            num_inference_steps=int(s["steps"]),
            guidance_scale=float(s["cfg"]),
            generator=gens,
            height=res,
            width=res,
        )
        if s.get("negative_prompt"):
            kw["negative_prompt"] = [s["negative_prompt"]] * len(batch)
        images = pipe(**kw).images
        for r, im in zip(batch, images):
            im.save(out_dir / r["file"])
        if guidance is not None and b == 0:
            stats = list(pipe.scheduler.higs_stats)  # identical schedule for every batch
    if stats:
        pd.DataFrame(stats).to_csv(out_dir / "higs_stats.csv", index=False)
    n = max(len(todo), 1)
    print(f"[{cfg.get('name')}] {len(todo)} images in {time.time() - t0:.1f}s ({(time.time() - t0) / n:.2f}s/img) -> {out_dir}")
    return pipe


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--set", nargs="*", default=[], help="dotted overrides, e.g. sampling.steps=10")
    a = ap.parse_args()
    cfg = load_config(a.config, a.set)
    run(cfg)


if __name__ == "__main__":
    main()
