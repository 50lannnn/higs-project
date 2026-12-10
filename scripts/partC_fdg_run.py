"""Part C, FDG + HiGS: generate images.

    python scripts/partC_fdg_run.py --prompts results/partC_fdg/prompts_dev.csv --out OUT/dev
    python scripts/partC_fdg_run.py --prompts ... --out ... --methods higs fdg2.5-7.5+higs

Method names are the settings, joined by "+":
    cfg<g>            plain CFG with scale g
    fdg<low>-<high>   FDG with these two scales (instead of cfg)
    higs[<w>][e<eta>] HiGS, default w=1.75 eta=1        e.g. higs  higs2.75  higs2.75e0
"higs" alone means cfg2.5+higs, the paper setting. Image i uses the CSV's ``seed`` column, so all
methods share the initial noise. Re-running skips finished images.
"""
from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import pandas as pd  # noqa: E402
import torch  # noqa: E402

STAGE1 = ["higs", "cfg2.5", "higs2.75", "cfg3.5+higs", "cfg5+higs", "cfg7.5+higs",
          "fdg2.5-5+higs", "fdg2.5-7.5+higs", "fdg2.5-12+higs", "higse0", "higs2.75e0",
          "fdg2.5-7.5", "fdg2.5-7.5+higs2.75"]


def parse_method(name: str) -> dict:
    m = {"cfg": 2.5, "fdg": None, "higs": None}
    for part in name.split("+"):
        if r := re.fullmatch(r"cfg([\d.]+)", part):
            m["cfg"] = float(r[1])
        elif r := re.fullmatch(r"fdg([\d.]+)-([\d.]+)", part):
            m["fdg"] = (float(r[1]), float(r[2]))
        elif r := re.fullmatch(r"higs([\d.]+)?(?:e([\d.]+))?", part):
            m["higs"] = {"w_higs": float(r[1] or 1.75), "eta": float(r[2] or 1.0)}
        else:
            raise ValueError(f"cannot parse {part!r} in method {name!r}")
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--methods", nargs="+", default=STAGE1)
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--bs", type=int, default=2)
    a = ap.parse_args()

    from generate import env_info
    from higs import build_guidance
    from higs.config import dump_config, load_config
    from higs.fdg import GuidanceProbe
    from pipelines import disable_higs, enable_higs, load_pipeline

    plan = {name: parse_method(name) for name in a.methods}  # fail before loading the model
    rows = pd.read_csv(a.prompts)[: a.n]
    rows["idx"] = range(len(rows))
    rows["file"] = [f"{i:05d}.png" for i in rows["idx"]]
    base = load_config(ROOT / "configs/sdxl_higs.yaml")
    pipe = load_pipeline(base["model"])
    probe = GuidanceProbe(pipe)

    for name, m in plan.items():
        out = Path(a.out) / name
        out.mkdir(parents=True, exist_ok=True)
        rows.to_csv(out / "metadata.csv", index=False)
        higs = None if m["higs"] is None else {**base["higs"], **m["higs"]}
        dump_config({"name": name, "model": base["model"],
                     "sampling": {"steps": 20, "cfg": m["cfg"], "batch_size": a.bs},
                     "fdg": None if m["fdg"] is None else list(m["fdg"]), "higs": higs or {"enabled": False},
                     "prompts": str(a.prompts), "env": env_info()}, out / "config.yaml")
        disable_higs(pipe)
        guidance = build_guidance(higs)
        if guidance is not None:
            enable_higs(pipe, guidance)
        probe.set_fdg(m["fdg"])

        todo = rows[[not (out / f).exists() for f in rows["file"]]]
        t0 = time.time()
        for b in range(0, len(todo), a.bs):
            batch = todo.iloc[b : b + a.bs]
            ims = pipe(prompt=batch["prompt"].tolist(), num_inference_steps=20, guidance_scale=m["cfg"],
                       generator=[torch.Generator("cuda").manual_seed(int(s)) for s in batch["seed"]],
                       height=1024, width=1024).images
            f = out / "w_eff.csv"  # before the images: every image on disk then has its row
            pd.DataFrame({"idx": batch["idx"].tolist(), "w_eff": probe.pop()}).to_csv(
                f, mode="a", header=not f.exists(), index=False)
            for file, im in zip(batch["file"], ims):
                im.save(out / file)
        dt = time.time() - t0
        print(f"{time.strftime('%H:%M:%S')} {name}: {len(todo)} images, {dt / max(len(todo), 1):.2f} s/img", flush=True)
    print("GEN_DONE", flush=True)


if __name__ == "__main__":
    main()
