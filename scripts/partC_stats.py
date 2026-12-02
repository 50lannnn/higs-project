"""Part C extra statistics (run after scripts/partC_eval.py):

    python scripts/partC_stats.py

* results/partC/extra_pairs.csv           direct paired comparisons (e.g. suppress@energy vs boost@energy)
* results/partC/multiple_comparisons.csv  every "mask vs uniform" test per subset, sign-flip permutation
                                          p-value + Benjamini-Hochberg q-value
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import pandas as pd

from compare import paired_stats

RES = ROOT / "results/partC"
PAIRS = [("delta_suppress@energy", "delta_boost@energy"), ("delta_suppress", "delta_boost"),
         ("delta_boost", "delta_boost@energy"), ("delta_suppress", "delta_suppress@energy"), ("cfg", "uniform")]

df = pd.read_csv(RES / "per_image_scores.csv")
df["key"] = df.set + "/" + df.idx.astype(str)


def col(g, method, metric):
    return g[g.method == method].set_index("key")[metric].dropna()


rows = []
for s in ["general", "hands", "text", "all"]:
    g = df if s == "all" else df[df.set == s]
    for metric in ["hpsv21", "imagereward", "ocr_sim"]:
        for a, b in PAIRS:
            A, B = col(g, a, metric), col(g, b, metric)
            k = A.index.intersection(B.index)
            if len(k) == 0:
                continue
            st = paired_stats(B.loc[k].to_numpy(), A.loc[k].to_numpy())
            rows.append(dict(set=s, metric=metric, a=a, b=b, n=len(k), diff_a_minus_b=round(st["diff"], 4),
                             ci95=f"[{st['diff_lo']:.4f}, {st['diff_hi']:.4f}]", win_a=round(st["win"], 3)))
pd.DataFrame(rows).to_csv(RES / "extra_pairs.csv", index=False)

summ = pd.read_csv(RES / "summary.csv")
rng = np.random.default_rng(0)
ps = []
for _, r in summ[(~summ.method.isin(["uniform", "cfg"])) & (summ.set != "all")].iterrows():
    g = df[df.set == r.set]
    U, M = col(g, "uniform", r.metric), col(g, r.method, r.metric)
    k = U.index.intersection(M.index)
    d = (M.loc[k] - U.loc[k]).to_numpy()
    if np.all(d == 0):
        p = 1.0
    else:
        null = np.abs((rng.choice([-1, 1], size=(20000, len(d))) * d).mean(1))
        p = (np.sum(null >= abs(d.mean())) + 1) / 20001
    ps.append(dict(set=r.set, metric=r.metric, method=r.method, diff=r.diff_vs_uniform, p=p))
P = pd.DataFrame(ps).sort_values("p").reset_index(drop=True)
m = len(P)
P["bh_q"] = (P.p * m / (np.arange(m) + 1))[::-1].cummin()[::-1].clip(upper=1).round(4)
P["p"] = P.p.round(4)
P.to_csv(RES / "multiple_comparisons.csv", index=False)
print(P.head(8).to_string(index=False))
