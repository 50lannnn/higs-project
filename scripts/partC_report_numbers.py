"""Every number quoted in docs/c/PART_C.md that is not in test_hypotheses.csv, with paired
bootstrap 95% CIs (resampling prompts).

    python scripts/partC_report_numbers.py TEST_ROOT LOOK_ROOT results/partC_fdg/report_numbers.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from partC_fdg_analyze import METRICS, load  # noqa: E402

METRICS["clip"] = ("scores_clipscore.csv", "clipscore")
METRICS["clipped"] = ("scores_clipscore.csv", "clipped")
R, L = load(Path(sys.argv[1])), load(Path(sys.argv[2]))
R.update(L)
n = len(R["higs"])
idx = np.vstack([np.arange(n), np.random.default_rng(0).integers(0, n, (5000, n))])
rows = []


def mean(run, k):
    return R[run][k].to_numpy()[idx].mean(1)


def add(group, what, s):
    lo, hi = np.percentile(s[1:], [2.5, 97.5])
    rows.append({"group": group, "what": what, "value": round(s[0], 4), "low": round(lo, 4), "high": round(hi, 4)})


# per-run means
for r in sorted(R):
    for k in ("hps", "ir", "clip", "sat", "clipped", "w_eff"):
        if k in R[r]:
            add("mean", f"{r} [{k}]", mean(r, k))
# retouch: gain and share of the HiGS gain
for src, ref in (("cfg2.5", "higs"), ("cfg7.5", "cfg7.5+higs")):
    for kind in ("sat", "contrast", "sharp", "all", "fixed"):
        name = f"{src}__{kind}_of__{ref}"
        if name not in R:
            continue
        for k in ("hps", "ir", "clip"):
            gain, part = mean(ref, k) - mean(src, k), mean(name, k) - mean(src, k)
            add("retouch", f"{src} -> {ref}, {kind}: HiGS gain [{k}]", gain)
            add("retouch", f"{src} -> {ref}, {kind}: retouch gain [{k}]", part)
            add("retouch", f"{src} -> {ref}, {kind}: share [{k}]", part / gain)
# Part B on the same prompts, seeds and card family
for a, b in (("higs2.75+m1", "higs"), ("higs2.75", "higs"), ("higs2.75+m1", "higs2.75"),
             ("cfg7.5", "higs2.75+m1"), ("cfg5+higs", "higs2.75+m1"), ("fdg10-5+higs", "cfg10+higs"),
             ("fdg10-5+higs", "cfg7.5+higs"), ("cfg7.5", "higs")):
    if a in R and b in R:
        for k in ("hps", "ir", "clip", "sat"):
            add("pairs", f"{a} - {b} [{k}]", mean(a, k) - mean(b, k))
t = pd.DataFrame(rows)
t.to_csv(sys.argv[3], index=False)
with pd.option_context("display.width", 200, "display.max_rows", 500, "display.max_colwidth", 70):
    print(t[t["group"] != "mean"].to_string(index=False))
