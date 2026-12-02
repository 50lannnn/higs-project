"""Part C report figures -> outputs/partC/figures/ (gitignored).

    python scripts/partC_figures.py

For each mask: the image where it helps most and the one where it hurts most
(vs HiGS-uniform, by HPSv2.1; for the text set by OCR similarity first):
    CFG | HiGS uniform | mask method | mean mask over HiGS-active steps | zoom (uniform vs method)
The mask is recovered by regenerating that single image with tracing on (same prompt,
seed, batch size 1); the regenerated image is checked against the saved one.
Also draws the summary chart of diff-vs-uniform with 95% CIs.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from higs import build_guidance  # noqa: E402
from partC_run import SETS, XAttnContext, method_config  # noqa: E402
from pipelines import disable_higs, enable_higs, load_pipeline  # noqa: E402

OUT = ROOT / "outputs/partC"
FIG = OUT / "figures"
MASKS = ["delta_boost", "delta_suppress", "consistency", "xattn", "delta_boost@energy", "delta_suppress@energy"]
NAMES = {"cfg": "CFG", "uniform": "HiGS uniform", "delta_boost": "delta_boost", "delta_suppress": "delta_suppress",
         "consistency": "consistency", "xattn": "xattn"}


def mean_mask(pipe, method, set_name, idx):
    cfg = method_config(method, {"set": "file", "path": str(ROOT / SETS[set_name]), "n": "null"}, "/tmp/unused")
    rows = pd.read_csv(OUT / set_name / method / "metadata.csv")
    r = rows[rows.idx == idx].iloc[0]
    disable_higs(pipe)
    g = build_guidance(cfg["higs"])
    enable_higs(pipe, g)
    g.trace = []
    s = cfg["sampling"]
    with XAttnContext(pipe, method):
        im = pipe(prompt=[r["prompt"]], num_inference_steps=int(s["steps"]), guidance_scale=float(s["cfg"]),
                  generator=[torch.Generator("cuda").manual_seed(int(r["seed"]))], height=1024, width=1024).images[0]
    disable_higs(pipe)
    saved = np.asarray(Image.open(OUT / set_name / method / r["file"]).convert("RGB")).astype(int)
    same = int(np.abs(np.asarray(im).astype(int) - saved).max())
    ms = [e["mask"] for e in g.trace if e.get("mask") is not None and e.get("gamma", 0) > 0]
    m = torch.stack(ms).mean(0)[0, 0].numpy() if ms else np.ones((128, 128))
    return m, same


def zoom_box(a, b, size=1024, box=256):
    d = np.abs(a.astype(float) - b.astype(float)).mean(-1)
    k = np.ones(box // 8) / (box // 8)
    small = d[::8, ::8]
    sm = np.apply_along_axis(lambda x: np.convolve(x, k, "same"), 0, small)
    sm = np.apply_along_axis(lambda x: np.convolve(x, k, "same"), 1, sm)
    y, x = np.unravel_index(np.argmax(sm), sm.shape)
    y0 = int(np.clip(y * 8 - box // 2, 0, size - box))
    x0 = int(np.clip(x * 8 - box // 2, 0, size - box))
    return x0, y0, box


def figure(pipe, df, method, set_name, idx, tag):
    def load(m):
        row = df[(df.set == set_name) & (df.method == m) & (df.idx == idx)].iloc[0]
        return np.asarray(Image.open(OUT / set_name / m / f"{idx:05d}.png").convert("RGB")), row

    (c, rc), (u, ru), (x, rx) = load("cfg"), load("uniform"), load(method)
    mask, same = mean_mask(pipe, method, set_name, idx)
    x0, y0, b = zoom_box(u, x)
    fig, axs = plt.subplots(1, 6, figsize=(21, 4.2))
    keys = "hpsv21", "imagereward"
    lab = lambda r: f"HPS2.1 {r.hpsv21:.4f}  IR {r.imagereward:+.2f}" + (  # noqa: E731
        f"\nOCR {r.ocr_text!s:.30}" if set_name == "text" else "")
    for ax, im, t in zip(axs[:3], (c, u, x), (f"CFG\n{lab(rc)}", f"HiGS uniform\n{lab(ru)}", f"{method}\n{lab(rx)}")):
        ax.imshow(im)
        ax.set_title(t, fontsize=8)
    axs[2].add_patch(plt.Rectangle((x0, y0), b, b, fill=False, ec="yellow", lw=2))
    axs[1].add_patch(plt.Rectangle((x0, y0), b, b, fill=False, ec="yellow", lw=2))
    axs[3].imshow(x)
    h = axs[3].imshow(np.log2(np.kron(mask, np.ones((8, 8)))), cmap="coolwarm", vmin=-2, vmax=2, alpha=0.55)
    axs[3].set_title(f"mean mask m(x) over active steps\nrange [{mask.min():.2f}, {mask.max():.2f}] (log2 colour)", fontsize=8)
    fig.colorbar(h, ax=axs[3], fraction=0.046, ticks=[-2, -1, 0, 1, 2]).ax.set_yticklabels(["¼", "½", "1", "2", "4"])
    axs[4].imshow(u[y0:y0 + b, x0:x0 + b])
    axs[4].set_title("zoom: uniform", fontsize=8)
    axs[5].imshow(x[y0:y0 + b, x0:x0 + b])
    axs[5].set_title(f"zoom: {method}", fontsize=8)
    for ax in axs:
        ax.axis("off")
    dh = rx.hpsv21 - ru.hpsv21
    di = rx.imagereward - ru.imagereward
    extra = f", ΔOCR-sim {rx.ocr_sim - ru.ocr_sim:+.2f}" if set_name == "text" else ""
    fig.suptitle(f"[{tag}] {set_name}#{idx}: {rx.prompt}\nKEY: ΔHPSv2.1 vs uniform = {dh:+.4f}, ΔImageReward = {di:+.2f}{extra}"
                 f"   (regenerated == saved: max pixel diff {same})", fontsize=10)
    fig.tight_layout()
    p = FIG / f"{method}_{tag}.png"
    fig.savefig(p, dpi=90)
    plt.close(fig)
    return {"method": method, "tag": tag, "set": set_name, "idx": idx, "prompt": rx.prompt,
            "d_hps21": round(dh, 4), "d_ir": round(di, 3), "regen_max_pixel_diff": same, "file": str(p.relative_to(ROOT))}


def pick(df, method):
    """(best, worst) image keys vs uniform. Score = z(HPS2.1 diff) + z(IR diff)."""
    u = df[df.method == "uniform"].set_index("key")
    m = df[df.method == method].set_index("key")
    k = u.index.intersection(m.index)
    dh = (m.loc[k, "hpsv21"] - u.loc[k, "hpsv21"])
    di = (m.loc[k, "imagereward"] - u.loc[k, "imagereward"])
    s = dh / dh.std() + di / di.std()
    return s.idxmax(), s.idxmin()


def summary_chart(summ):
    s = summ[(summ.set == "all") & summ.diff_vs_uniform.notna()]
    metrics = ["hpsv21", "imagereward"]
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, met in zip(axs, metrics):
        g = s[s.metric == met]
        lo = g.diff_ci95.str.strip("[]").str.split(",").map(lambda v: float(v[0]))
        hi = g.diff_ci95.str.strip("[]").str.split(",").map(lambda v: float(v[1]))
        y = np.arange(len(g))
        ax.errorbar(g.diff_vs_uniform, y, xerr=[g.diff_vs_uniform - lo, hi - g.diff_vs_uniform], fmt="o", capsize=3)
        ax.axvline(0, color="grey", lw=1)
        ax.set_yticks(y, g.method)
        ax.set_title(f"{met}: method − HiGS uniform (95% CI), all 90 prompts", fontsize=9)
        ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(FIG / "summary_diffs.png", dpi=110)
    plt.close(fig)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(ROOT / "results/partC/per_image_scores.csv")
    df["key"] = df["set"] + "/" + df["idx"].astype(str)
    summary_chart(pd.read_csv(ROOT / "results/partC/summary.csv"))
    cfg = method_config("uniform", {"set": "list", "items": ["x"]}, "/tmp/unused")
    pipe = load_pipeline(cfg["model"])
    rows = []
    for m in MASKS:
        if m not in set(df.method):
            continue
        best, worst = pick(df, m)
        for tag, key in (("best", best), ("worst", worst)):
            s, i = key.split("/")
            rows.append(figure(pipe, df, m, s, int(i), tag))
            print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(ROOT / "results/partC/figure_examples.csv", index=False)


if __name__ == "__main__":
    main()
