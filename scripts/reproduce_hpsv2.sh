#!/bin/bash
# Part A: reproduce the "HPS Prompts" rows of the paper's Table 2.
# Paper (all 3200 prompts):  SDXL  CFG 0.245 -> HiGS 0.275, win rate 0.96
#                            SD3.5 CFG 0.274 -> HiGS 0.289, win rate 0.82
#   bash scripts/reproduce_hpsv2.sh                  # SDXL, all 3200 prompts (~9 h on a 5070 Ti)
#   N=500 bash scripts/reproduce_hpsv2.sh            # stratified subset
#   N=8 bash scripts/reproduce_hpsv2.sh              # smoke test
#   MODEL=sd35 N=8 bash scripts/reproduce_hpsv2.sh   # SD3.5 Medium (gated: accept license + hf auth login)
# Each MODEL/N gets its own folder, so runs never overwrite each other.
# Re-running the same command resumes: existing images are skipped.
set -e
cd "$(dirname "$0")/.."
MODEL=${MODEL:-sdxl}
N=${N:-all}
if [ "$N" = "all" ]; then NSET=null; else NSET=$N; fi
TAG=hps${N}
if [ "$MODEL" = "sdxl" ]; then OUT=outputs/repro_${TAG}; else OUT=outputs/repro_${MODEL}_${TAG}; fi
A=$OUT/cfg
B=$OUT/higs

python scripts/generate.py configs/${MODEL}_cfg.yaml  --set prompts.n=$NSET output.dir=$A
python scripts/generate.py configs/${MODEL}_higs.yaml --set prompts.n=$NSET output.dir=$B

# v2.0 / v2.1: the paper's numbers match HPSv2.1 (see README)
python -m eval.hpsv2_score $A $B --version v2.0
python scripts/compare.py $A $B --out results/repro_${MODEL}_${TAG}.csv
echo "REPRO_DONE (v2.0)"

set +e
python -m eval.hpsv2_score $A $B --version v2.1 \
  && python scripts/compare.py $A $B --scores scores_hpsv2.1.csv --out results/repro_${MODEL}_${TAG}_v2.1.csv \
  || echo "v2.1 scoring failed (v2.0 result above is unaffected)"
echo "REPRO_DONE"
