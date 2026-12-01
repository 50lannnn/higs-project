"""Part B figures for the report / slides -> docs/b/*.png

    python analysis/b_figures.py

Reads results/b_dev100.csv, results/b_dev100_strength.csv, results/b_test500.csv and the
traces / images in outputs/ (images are only needed for the example grid).
"""
from __future__ import annotations

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "b"
# reference categorical palette, fixed order: 1 blue, 2 orange, 3 aqua
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 11, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight",
})


def _ci(s: str):
    lo, hi = (float(x) for x in s.strip("[]").split(","))
    return lo, hi


def _cmp(csv, a, b):
    d = pd.read_csv(ROOT / csv)
    r = d[d.run_a.str.endswith("/" + a) & d.run_b.str.endswith("/" + b)].iloc[-1]
    lo, hi = _ci(r.diff_ci95)
    return float(r["diff"]), lo, hi


def fig_w_curve():
    """dHPS vs paper HiGS as a function of w, plain vs M1 (dev100)."""
    plain = {1.25: "w1.25", 1.75: "higs", 2.25: "w2.25", 2.75: "w2.75", 3.25: "w3.25"}
    m1 = {1.75: "m1_b0.5", 2.25: "m1_b0.5_w2.25", 2.75: "m1_b0.5_w2.75", 3.25: "m1_b0.5_w3.25", 3.75: "m1_b0.5_w3.75"}
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for runs, color, label, dx in ((plain, BLUE, "HiGS (paper), larger w", -0.02), (m1, ORANGE, "HiGS + M1 (ours, β=0.5)", 0.02)):
        xs, ys, lo, hi = [], [], [], []
        for w, name in runs.items():
            if name == "higs":
                y, l, h = 0.0, 0.0, 0.0
            else:
                y, l, h = _cmp("results/b_dev100.csv", "higs", name)
            xs.append(w + dx); ys.append(y); lo.append(y - l); hi.append(h - y)
        ax.errorbar(xs, ys, yerr=[lo, hi], color=color, lw=2, marker="o", ms=7, capsize=3,
                    mec="white", mew=1.5, label=label)
    ax.axhline(0, color=INK2, lw=1)
    ax.axvline(1.75, color=INK2, lw=1, ls=":")
    ax.text(1.77, ax.get_ylim()[0] * 0.92, "paper w", color=INK2, fontsize=9)
    ax.set_xlabel("w_HiGS")
    ax.set_ylabel("ΔHPSv2.1 vs paper HiGS (95% CI)")
    ax.set_title("M1 lets HiGS push harder without overshooting (SDXL, dev 100)", fontsize=11, color=INK, loc="left")
    ax.legend(loc="lower right")
    fig.savefig(OUT / "fig_w_curve.png")
    plt.close(fig)


def fig_strength():
    """Every dev variant: total applied guidance vs dHPS, with the w-only curve."""
    d = pd.read_csv(ROOT / "results/b_dev100_strength.csv")
    is_w = d.run.str.fullmatch(r"w[\d.]+") | (d.run == "higs")
    is_m1 = d.run.str.startswith("m1_")
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    wd = d[is_w].sort_values("rel_strength")
    coef = np.polyfit(wd.rel_strength, wd["diff"], 2)
    xs = np.linspace(d.rel_strength.min() * 0.95, d.rel_strength.max() * 1.02, 100)
    ax.plot(xs, np.polyval(coef, xs), color=BLUE, lw=2, alpha=0.5)
    groups = ((is_w, BLUE, "w only (sqrt schedule)"), (is_m1, ORANGE, "M1 (norm-adaptive)"),
              (~is_w & ~is_m1, AQUA, "other temporal variants"))
    for mask, color, label in groups:
        g = d[mask]
        ax.scatter(g.rel_strength, g["diff"], s=60, color=color, edgecolor="white", lw=1.5, zorder=3, label=label)
    names = {"higs": "paper", "sched_const": "constant sched.", "sched_linear": "linear sched.",
             "biascorr": "EMA bias corr.", "m2raw_g0.5": "raw-cos gate", "m1_b0.5_w2.75": "M1 w2.75",
             "m1_b0.5_w3.25": "M1 w3.25", "w3.25": "w3.25", "w2.75": "w2.75"}
    for _, r in d.iterrows():
        if r.run in names:
            ax.annotate(names[r.run], (r.rel_strength, r["diff"]), textcoords="offset points",
                        xytext=(6, -12 if r.run in ("w2.75", "sched_linear") else 5), fontsize=8.5, color=INK2)
    ax.axhline(0, color=INK2, lw=1)
    ax.set_xlabel("total applied guidance  Σ_k w_k‖filtered ΔD_k‖  (paper = 1)")
    ax.set_ylabel("ΔHPSv2.1 vs paper HiGS")
    ax.set_title("HPS is mostly a function of how hard HiGS pushes (dev 100)", fontsize=11, color=INK, loc="left")
    ax.legend(loc="lower right")
    fig.savefig(OUT / "fig_strength.png")
    plt.close(fig)


def fig_test():
    """Test-set HPS gain over CFG."""
    rows = [("HiGS (paper, w=1.75)", "cfg", "higs", BLUE), ("HiGS, w=2.75", "cfg", "w2.75", BLUE),
            ("HiGS + M1, w=2.75 (ours)", "cfg", "m1_b0.5_w2.75", ORANGE)]
    sc = {run: pd.read_csv(ROOT / "outputs/test500" / run / "scores_hpsv2.1.csv").hpsv2.mean()
          for run in ("cfg", "higs", "w2.75", "m1_b0.5_w2.75")}
    fig, ax = plt.subplots(figsize=(6.4, 2.6))
    for i, (label, a, b, color) in enumerate(rows):
        v = sc[b] - sc[a]
        ax.barh(i, v, height=0.55, color=color)
        ax.text(v + 0.0004, i, f"+{v:.4f}", va="center", fontsize=10, color=INK)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 0.036)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("HPSv2.1 gain over CFG (CFG = %.4f)" % sc["cfg"])
    ax.set_title("Test set: 500 HPSv2 prompts, SDXL, 20 steps", fontsize=11, color=INK, loc="left")
    fig.savefig(OUT / "fig_test500.png")
    plt.close(fig)


def fig_trace():
    """Per-step spread of ||dD|| across images under the paper baseline (motivation for M1)."""
    tr = pd.read_csv(ROOT / "outputs/dev100/higs/trace.csv")
    tr = tr[tr.k >= 1]
    g = tr.groupby("k")
    t = g.t.first()
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.fill_between(t, g.diff_norm.quantile(0.1), g.diff_norm.quantile(0.9), color=BLUE, alpha=0.18, lw=0,
                    label="10–90% of images")
    ax.plot(t, g.diff_norm.median(), color=BLUE, lw=2, label="median")
    ax.axvspan(0.0, 0.4, color=GRID, alpha=0.6, lw=0)
    ax.text(0.2, 12, "HiGS off (t ≤ 0.4)", ha="center", va="bottom", fontsize=9, color=INK2)
    ax.set_xlim(1.0, 0.0)
    ax.set_xlabel("t  (1 = noise → 0 = image)")
    ax.set_ylabel("‖ΔD‖ = ‖D_t − EMA‖")
    ax.set_title("Same schedule, very different histories per image (paper HiGS, dev 100)", fontsize=11, color=INK, loc="left")
    ax.legend(loc="upper center")
    fig.savefig(OUT / "fig_trace_dD.png")
    plt.close(fig)


def fig_examples(n=4, seed=0, size=256):
    """Random (not cherry-picked) test prompts: CFG / paper HiGS / w2.75 / M1."""
    from PIL import Image, ImageDraw, ImageFont

    base = ROOT / "outputs/test500"
    cols = [("CFG", "cfg"), ("HiGS (paper)", "higs"), ("HiGS w=2.75", "w2.75"), ("+ M1 (ours)", "m1_b0.5_w2.75")]
    meta = pd.read_csv(base / "cfg/metadata.csv")
    pick = meta.sample(n=n, random_state=seed)
    pad, head = 6, 28
    W = len(cols) * (size + pad) + pad
    H = head + n * (size + pad) + pad
    canvas = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 16)
    except OSError:
        font = ImageFont.load_default()
    for j, (title, _) in enumerate(cols):
        draw.text((pad + j * (size + pad) + 4, 6), title, fill=INK, font=font)
    for i, r in enumerate(pick.itertuples()):
        for j, (_, run) in enumerate(cols):
            im = Image.open(base / run / r.file).convert("RGB").resize((size, size), Image.LANCZOS)
            canvas.paste(im, (pad + j * (size + pad), head + i * (size + pad)))
    canvas.save(OUT / "fig_examples_test500.png", optimize=True)
    pick[["idx", "style", "prompt"]].to_csv(OUT / "fig_examples_prompts.csv", index=False)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    fig_w_curve()
    fig_strength()
    fig_test()
    fig_trace()
    if (ROOT / "outputs/test500/m1_b0.5_w2.75").exists():
        fig_examples()
    print("figures ->", OUT)
