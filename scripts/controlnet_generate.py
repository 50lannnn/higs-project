"""Part D extension: HiGS with ControlNet (SDXL + Canny edges).

    python scripts/controlnet_generate.py --src outputs/grid/s20_cfg2.5/cfg \
        --out outputs/controlnet/cfg2.5_c0.5 --cfg 2.5 --cond-scale 0.5 --n 100

Control images come from the grid's own CFG images (same prompts as the grid, no extra
dataset): the Canny edges of image i become the control for prompt i. Generation then uses
a NEW seed (10000 + idx), so ControlNet really has to rebuild the image from the edges
instead of re-tracing the same noise.

For every prompt it makes two images with the same seed and the same control:
    <out>/cfg/   plain CFG + ControlNet
    <out>/higs/  + paper HiGS (configs/sdxl_higs.yaml, Table 11 parameters)
and <out>/control/ holds the edge maps (eval/edge_f1.py compares the outputs with them).
Both runs load the model once. Re-running skips finished images.

Prompts: every (len(src) // n)-th row of the source set, so the 4 HPS styles stay balanced
(the source lists them style by style).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

CONTROLNET_ID = "diffusers/controlnet-canny-sdxl-1.0"
SEED_OFFSET = 10000


def canny_image(path, low: int = 100, high: int = 200):
    """Canny edges of an RGB image as a 3-channel PIL image (white edges on black)."""
    import cv2
    from PIL import Image

    a = np.asarray(Image.open(path).convert("RGB"))
    e = cv2.Canny(cv2.cvtColor(a, cv2.COLOR_RGB2GRAY), low, high)
    return Image.fromarray(np.stack([e] * 3, axis=-1))


def pick_rows(meta: pd.DataFrame, n: int) -> pd.DataFrame:
    step = max(len(meta) // n, 1)
    return meta.iloc[::step].head(n).reset_index(drop=True)


def load_pipe(cpu_offload: bool):
    import torch
    from diffusers import ControlNetModel, StableDiffusionXLControlNetPipeline

    cn = ControlNetModel.from_pretrained(CONTROLNET_ID, torch_dtype=torch.float16, use_safetensors=True)
    pipe = StableDiffusionXLControlNetPipeline.from_pretrained(
        "stabilityai/stable-diffusion-xl-base-1.0", controlnet=cn,
        torch_dtype=torch.float16, variant="fp16", use_safetensors=True)
    pipe.vae.enable_slicing()
    if cpu_offload:
        pipe.enable_model_cpu_offload()
    else:
        pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)
    return pipe


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="grid run whose images give the edges, e.g. outputs/grid/s20_cfg2.5/cfg")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--cfg", type=float, default=2.5)
    ap.add_argument("--cond-scale", type=float, default=0.5, help="controlnet_conditioning_scale")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--methods", nargs="+", default=["cfg", "higs"], choices=["cfg", "higs"])
    ap.add_argument("--no-offload", action="store_true", help="GPUs with >= 16GB")
    a = ap.parse_args()

    import torch
    from higs import build_guidance
    from higs.config import dump_config, load_config
    from pipelines import disable_higs, enable_higs
    from generate import env_info

    src, out = Path(a.src), Path(a.out)
    rows = pick_rows(pd.read_csv(src / "metadata.csv"), a.n)
    rows = rows.rename(columns={"idx": "src_idx", "seed": "src_seed", "file": "src_file"})
    rows["idx"] = range(len(rows))
    rows["seed"] = SEED_OFFSET + rows["src_idx"]
    rows["file"] = [f"{i:05d}.png" for i in rows["idx"]]

    (out / "control").mkdir(parents=True, exist_ok=True)
    for f, s in zip(rows["file"], rows["src_file"]):
        if not (out / "control" / f).exists():
            canny_image(src / s).save(out / "control" / f)

    higs_cfg = load_config(ROOT / "configs/sdxl_higs.yaml")["higs"]
    pipe = load_pipe(not a.no_offload)
    for m in a.methods:
        d = out / m
        d.mkdir(parents=True, exist_ok=True)
        rows.to_csv(d / "metadata.csv", index=False)
        dump_config({"name": f"controlnet_{m}", "controlnet": CONTROLNET_ID, "src": str(src),
                     "sampling": {"steps": a.steps, "cfg": a.cfg, "cond_scale": a.cond_scale,
                                  "seed": f"{SEED_OFFSET} + src idx", "cpu_offload": not a.no_offload},
                     "higs": higs_cfg if m == "higs" else {"enabled": False}, "env": env_info()},
                    d / "config.yaml")
        disable_higs(pipe)
        if m == "higs":
            enable_higs(pipe, build_guidance(higs_cfg))
        todo = rows[[not (d / f).exists() for f in rows["file"]]]
        t0 = time.time()
        for _, r in todo.iterrows():
            from PIL import Image

            im = pipe(prompt=r["prompt"], image=Image.open(out / "control" / r["file"]),
                      controlnet_conditioning_scale=a.cond_scale, num_inference_steps=a.steps,
                      guidance_scale=a.cfg, height=1024, width=1024,
                      generator=torch.Generator("cuda").manual_seed(int(r["seed"]))).images[0]
            im.save(d / r["file"])
        n = max(len(todo), 1)
        print(f"[{out.name}/{m}] {len(todo)} images, {(time.time() - t0) / n:.1f} s/img", flush=True)
    disable_higs(pipe)


if __name__ == "__main__":
    main()
