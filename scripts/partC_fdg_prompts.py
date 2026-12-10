"""Prompt sets for the FDG + HiGS experiment -> results/partC_fdg/prompts_{dev,test}.csv

dev  = B's dev set (HPS n=100 seed=1), used to choose settings.
test = B's test set (HPS n=500 seed=0) minus every prompt already seen while choosing:
       the dev prompts and the 50 general prompts of the first Part C experiment.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from eval.prompts import load_hps_prompts  # noqa: E402

out = ROOT / "results/partC_fdg"
out.mkdir(parents=True, exist_ok=True)
dev, test = (pd.DataFrame(load_hps_prompts(n, s)) for n, s in ((100, 1), (500, 0)))
for d in (dev, test):
    d["seed"] = range(len(d))
seen = set(dev["prompt"]) | set(pd.read_csv(ROOT / "results/partC/prompts_general.csv")["prompt"])
test = test[~test["prompt"].isin(seen)]
dev.to_csv(out / "prompts_dev.csv", index=False)
test.to_csv(out / "prompts_test.csv", index=False)
print("dev", len(dev), "test", len(test), test["style"].value_counts().to_dict())
