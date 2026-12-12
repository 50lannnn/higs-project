"""Part C Step 0: which steps does A's HiGS act on for SDXL?  -> results/partC/step0_schedule.csv

t_norm (A) = timestep / 1000 (as in pipelines/higs_scheduler.py). For comparison we also list a
sigma-based normalisation t_sigma = sigma / sigma_max, which some EDM-style code uses.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import pandas as pd
from diffusers import EulerDiscreteScheduler

from higs import square_root_schedule
from higs.config import load_config

cfg = load_config(ROOT / "configs/sdxl_higs.yaml")
h, steps = cfg["higs"], cfg["sampling"]["steps"]
s = EulerDiscreteScheduler.from_pretrained(cfg["model"]["id"], subfolder="scheduler")
s.set_timesteps(steps)
smax = float(s.sigmas[0])
rows = []
for i, t in enumerate(s.timesteps):
    tn = float(t) / s.config.num_train_timesteps
    sig = float(s.sigmas[i])
    g = square_root_schedule(tn, h["t_min"], h["t_max"])
    ts = sig / smax
    rows.append({"step": i, "timestep": int(t), "t_norm": round(tn, 4), "sigma": round(sig, 4),
                 "gamma": round(g, 4), "w_gamma": round(h["w_higs"] * g, 4),
                 "active": bool(g > 0 and i > 0),  # step 0: EMA empty -> no guidance
                 "t_sigma": round(ts, 4), "gamma_if_sigma_based": round(square_root_schedule(ts, h["t_min"], h["t_max"]), 4)})
df = pd.DataFrame(rows)
df.to_csv(ROOT / "results/partC/step0_schedule.csv", index=False)
print(s.config.timestep_spacing, s.config.steps_offset, s.config.prediction_type, "sigma_max", round(smax, 3))
print(df.to_string(index=False))
print(f"active steps: {df.active.sum()}/{len(df)} = {df.active.mean():.0%};  if sigma-based: "
      f"{((df.gamma_if_sigma_based > 0) & (df.step > 0)).sum()}/{len(df)}")
