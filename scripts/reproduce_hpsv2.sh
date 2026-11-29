#!/bin/bash
# Part A: reproduce the paper's SDXL "HPS Prompts" row of Table 2 on a 500-prompt subset.
# Paper (full 3200 prompts): CFG HPSv2 0.245 -> HiGS 0.275, win rate 0.96.
#   bash scripts/reproduce_hpsv2.sh            # 500 prompts
#   N=40 bash scripts/reproduce_hpsv2.sh       # quick check
set -e
cd "$(dirname "$0")/.."
N=${N:-500}

python scripts/generate.py configs/sdxl_cfg.yaml  --set prompts.n=$N
python scripts/generate.py configs/sdxl_higs.yaml --set prompts.n=$N

A=outputs/sdxl_cfg_s20_cfg2.5
B=outputs/sdxl_higs_s20_cfg2.5_w1.75
python -m eval.hpsv2_score $A $B
python scripts/compare.py $A $B --out results/repro_sdxl_hps${N}.csv
