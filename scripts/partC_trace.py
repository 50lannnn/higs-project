"""Part C smoke test + per-step logging (Step 2 / Step 3.1).

    python scripts/partC_trace.py                    # 4 fixed prompts x all methods

For each (prompt, method):
  * generates the image (timed) -> outputs/partC/smoke/<method>/<i>.png
  * records every denoising step: t_norm, gamma, mean|dD|, mask stats -> results/partC/trace_stats.csv
  * decodes the x0-prediction D at every step with the VAE and overlays the mask heatmap
    (log2 m, blue = weaker than baseline, red = stronger) -> outputs/partC/trace/<i>_<method>.png
Also checks (GPU, real SDXL) that mask_type=uniform == A's baseline, pixel for pixel,
and that the baseline is deterministic (baseline run twice) -> results/partC/smoke_checks.csv.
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
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from higs import build_guidance  # noqa: E402
from partC_run import XAttnContext, method_config  # noqa: E402
from pipelines import disable_higs, enable_higs, load_pipeline  # noqa: E402

PROMPTS = [  # fixed: 1 HPS-style, 1 hands, 1 text, 1 scene with several objects
    "a portrait of an old fisherman with a grey beard, oil painting",
    "a child giving a thumbs up and smiling, outdoor portrait",
    'a neon sign that says "OPEN" on a brick wall at night',
    "a red fox and a white rabbit sitting together in a snowy forest, photo",
]
METHODS = ["cfg", "baseline", "uniform", "delta_boost", "delta_suppress", "consistency", "xattn"]


@torch.no_grad()
def decode(pipe, lat: torch.Tensor, size: int = 256) -> Image.Image:
    vae = pipe.vae
    x = lat.to(pipe.device, torch.float32) / vae.config.scaling_factor
    dtype = vae.dtype
    vae.to(torch.float32)
    img = vae.decode(x).sample
    vae.to(dtype)
    img = ((img[0].clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy()
    return Image.fromarray(img).resize((size, size), Image.BICUBIC)


def overlay(img: Image.Image, mask: torch.Tensor | None, alpha=0.5) -> Image.Image:
    import matplotlib

    if mask is None:
        return img
    m = torch.log2(mask[0, 0].float().clamp_min(1e-6)).numpy()
    m = np.clip((m + 2) / 4, 0, 1)  # log2 m in [-2, 2] -> [0, 1]; 0.5 = baseline weight
    rgb = (matplotlib.colormaps["coolwarm"](m)[..., :3] * 255).astype(np.uint8)
    heat = Image.fromarray(rgb).resize(img.size, Image.BILINEAR)
    return Image.blend(img.convert("RGB"), heat, alpha)


def grid(panels, titles, cols=5, size=256, path=None, suptitle=""):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = (len(panels) + cols - 1) // cols
    fig, axs = plt.subplots(rows, cols, figsize=(cols * 2.6, rows * 2.8))
    for ax in np.ravel(axs):
        ax.axis("off")
    for ax, p, t in zip(np.ravel(axs), panels, titles):
        ax.imshow(p)
        ax.set_title(t, fontsize=7)
    fig.suptitle(suptitle, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", default=METHODS)
    ap.add_argument("--out", default="outputs/partC")
    ap.add_argument("--no-decode", action="store_true")
    a = ap.parse_args()

    out = ROOT / a.out
    pipe = None
    stats_rows, timing_rows, imgs = [], [], {}
    runs = [(m, 0) for m in a.methods] + ([("baseline", 1)] if "baseline" in a.methods else [])
    for m, rep in runs:
        cfg = method_config(m, {"set": "list", "items": PROMPTS}, f"{a.out}/smoke/{m}")
        if pipe is None:
            pipe = load_pipeline(cfg["model"])
        disable_higs(pipe)
        g = build_guidance(cfg["higs"])
        if g is not None:
            enable_higs(pipe, g)
            if hasattr(g, "trace"):
                g.trace = []
        s = cfg["sampling"]
        d = out / "smoke" / m
        d.mkdir(parents=True, exist_ok=True)
        with XAttnContext(pipe, m) as store:
            for i, p in enumerate(PROMPTS):
                torch.cuda.synchronize()
                t0 = time.time()
                im = pipe(prompt=p, num_inference_steps=int(s["steps"]), guidance_scale=float(s["cfg"]),
                          generator=torch.Generator("cuda").manual_seed(int(s["seed"]) + i),
                          height=1024, width=1024).images[0]
                torch.cuda.synchronize()
                dt = time.time() - t0
                imgs[(m, rep, i)] = np.asarray(im).astype(np.int16)
                if rep:
                    continue
                im.save(d / f"{i}.png")
                timing_rows.append({"method": m, "prompt_id": i, "seconds": round(dt, 2)})
                hs = list(pipe.scheduler.higs_stats) if g is not None else []
                for r in hs:
                    stats_rows.append({"method": m, "prompt_id": i, **r})
                tr = list(getattr(g, "trace", None) or [])
                if tr and not a.no_decode:
                    panels, titles = [], []
                    for k, e in enumerate(tr):
                        panels.append(overlay(decode(pipe, e["D"]), e["mask"]))
                        on = "on" if e.get("gamma", 0) > 0 and k > 0 else "off"
                        mm = f" m[{e['mask_min']:.2f},{e['mask_max']:.2f}]" if "mask_min" in e else ""
                        titles.append(f"step {k} t={e['t']:.3f} γ={e.get('gamma', 0):.2f} ({on})\n"
                                      f"|ΔD|={e.get('mean_abs_dD', 0):.4f}{mm}")
                    words = f"  nouns={store.noun_words[0]} kept={store.kept_words[0] if store.kept_words else []}" if store is not None else ""
                    (out / "trace").mkdir(parents=True, exist_ok=True)
                    grid(panels, titles, path=out / "trace" / f"{i}_{m}.png",
                         suptitle=f"[{m}] {p}{words}\nD(x0-pred) per step; heatmap = log2 m (blue<1<red)")
        print(f"[{m}{'#2' if rep else ''}] done", flush=True)

    res = ROOT / "results/partC"
    pd.DataFrame(stats_rows).to_csv(res / "trace_stats.csv", index=False)
    pd.DataFrame(timing_rows).to_csv(res / "smoke_timing.csv", index=False)
    checks = []
    for i in range(len(PROMPTS)):
        for x, y in [(("baseline", 0), ("uniform", 0)), (("baseline", 0), ("baseline", 1)), (("cfg", 0), ("baseline", 0))]:
            if (*x, i) in imgs and (*y, i) in imgs:
                diff = np.abs(imgs[(*x, i)] - imgs[(*y, i)])
                checks.append({"a": x[0] + ("#2" if x[1] else ""), "b": y[0] + ("#2" if y[1] else ""),
                               "prompt_id": i, "max_pixel_diff": int(diff.max()), "mean_pixel_diff": float(diff.mean())})
    pd.DataFrame(checks).to_csv(res / "smoke_checks.csv", index=False)
    print(pd.DataFrame(checks).to_string())
    print(pd.DataFrame(timing_rows).groupby("method")["seconds"].mean().round(2).to_string())


if __name__ == "__main__":
    main()
