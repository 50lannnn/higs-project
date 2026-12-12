"""Figures for docs/c/PART_C.md.

    python scripts/partC_report_figures.py TEST_ROOT LOOK_ROOT docs/c

fig_push.png      HPSv2.1 and ImageReward against the measured push (w_eff), test set
fig_retouch.png   share of the HiGS gain that retouching alone gives back
fig_examples.png  4 test prompts drawn at random (seed 0, not picked by hand)
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from partC_fdg_analyze import is_plain, load  # noqa: E402

test, look, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
R, L = load(test), load(look)


def m(run, k):
    return R[run][k].mean()


# 1. score against push ------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
for ax, k, name in zip(axes, ("hps", "ir"), ("HPSv2.1", "ImageReward")):
    plain = sorted((r for r in R if is_plain(r)), key=lambda r: m(r, "w_eff"))
    ax.plot([m(r, "w_eff") for r in plain], [m(r, k) for r in plain], "o-", c="tab:blue", label="CFG g + HiGS (g = 2.5 ... 10)")
    for r in plain:
        ax.annotate(r.replace("+higs", "").replace("higs", "cfg2.5") , (m(r, "w_eff"), m(r, k)), fontsize=7,
                    xytext=(4, -10), textcoords="offset points", color="tab:blue")
    cfg = [r for r in ("cfg2.5", "cfg7.5") if r in R]
    ax.plot([m(r, "w_eff") for r in cfg], [m(r, k) for r in cfg], "s--", c="gray", label="CFG only (2.5, 7.5)")
    groups = {"FDG low-high + HiGS": ([r for r in R if r.startswith("fdg")], "tab:orange", "^"),
              "HiGS split (perp / par)": ([r for r in R if r.endswith(("perp", "par"))], "tab:green", "D"),
              "Part B": ([r for r in R if r.startswith("higs2.75")], "tab:purple", "v")}
    for lab, (runs, c, mk) in groups.items():
        if not runs:
            continue
        ax.scatter([m(r, "w_eff") for r in runs], [m(r, k) for r in runs], c=c, marker=mk, label=lab, zorder=3)
        for r in runs:
            ax.annotate(r.replace("+higs", "").replace("cfg5+higs+", ""), (m(r, "w_eff"), m(r, k)), fontsize=7,
                        xytext=(4, 3), textcoords="offset points", color=c)
    ax.set_xlabel("measured push w_eff (effective CFG scale)")
    ax.set_ylabel(name)
    ax.grid(alpha=0.3)
axes[0].legend(fontsize=8, loc="lower right")
fig.suptitle("Test set, 436 prompts: the score mostly follows how hard the sampler pushes")
fig.tight_layout()
fig.savefig(out / "fig_push.png", dpi=130)

# 2. retouch shares ----------------------------------------------------------------
rows = []
for src, ref in (("cfg2.5", "higs"), ("cfg7.5", "cfg7.5+higs")):
    for kind in ("sat", "contrast", "sharp", "all", "fixed"):
        name = f"{src}__{kind}_of__{ref}"
        if name not in L:
            continue
        for k in ("hps", "ir") if src == "cfg2.5" else ("hps",):  # HiGS's IR gain at cfg7.5 is not
            gain = m(ref, k) - m(src, k)                            # significant: its share is unstable
            rows.append({"pair": f"{src} -> {ref}", "kind": kind, "metric": k,
                         "share": (L[name][k].mean() - m(src, k)) / gain})
t = pd.DataFrame(rows)
t.to_csv(out / "retouch_shares.csv", index=False)
labels = {"sat": "saturation\nonly", "contrast": "contrast\nonly", "sharp": "sharpness\nonly",
          "all": "all three\n(per image)", "fixed": "all three\n(one fixed setting)"}
fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for ax, pair in zip(axes, t["pair"].unique()):
    s = t[t["pair"] == pair]
    kinds = [k for k in labels if k in set(s["kind"])]
    x = np.arange(len(kinds))
    for j, (k, c) in enumerate((("hps", "tab:blue"), ("ir", "tab:red"))):
        if k not in set(s["metric"]):
            continue
        v = [s[(s["kind"] == q) & (s["metric"] == k)]["share"].iloc[0] for q in kinds]
        ax.bar(x + (j - 0.5) * 0.38, v, 0.38, color=c, label="HPSv2.1" if k == "hps" else "ImageReward")
    ax.set_xticks(x, [labels[q] for q in kinds], fontsize=8)
    ax.axhline(1, c="k", lw=0.8, ls=":")
    ax.set_title(pair.replace("->", "→"), fontsize=10)
    ax.grid(axis="y", alpha=0.3)
axes[0].set_ylabel("share of the HiGS gain given back by retouching")
axes[0].legend(fontsize=8)
fig.suptitle("Retouching a CFG image (no new sampling) recovers about half of HiGS's score gain")
fig.tight_layout()
fig.savefig(out / "fig_retouch.png", dpi=130)

# 3. examples ------------------------------------------------------------------------
cols = [("CFG 2.5", test / "cfg2.5"), ("CFG 2.5, retouched\n(one fixed setting)", look / "cfg2.5__fixed_of__higs"),
        ("HiGS (paper)", test / "higs"), ("CFG 7.5, no HiGS", test / "cfg7.5"),
        ("CFG 10 + HiGS", test / "cfg10+higs"), ("FDG 10/5 + HiGS", test / "fdg10-5+higs")]
cols = [(a, b) for a, b in cols if b.exists()]
meta = pd.read_csv(test / "higs" / "metadata.csv")
pick = sorted(np.random.default_rng(0).choice(len(meta), 4, replace=False))
S, H = 256, 34
canvas = Image.new("RGB", (S * len(cols), H + S * len(pick)), "white")
d = ImageDraw.Draw(canvas)
for j, (lab, _) in enumerate(cols):
    d.multiline_text((j * S + 6, 2), lab, fill="black")
for i, row in enumerate(pick):
    f = meta["file"].iloc[row]
    for j, (_, p) in enumerate(cols):
        canvas.paste(Image.open(p / f).convert("RGB").resize((S, S), Image.LANCZOS), (j * S, H + i * S))
canvas.save(out / "fig_examples.png", optimize=True)
meta.iloc[pick][["idx", "file", "style", "prompt"]].to_csv(out / "fig_examples_prompts.csv", index=False)
print(t.round(3).to_string(index=False))
