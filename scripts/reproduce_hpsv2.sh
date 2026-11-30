#!/bin/bash
# Part A: reproduce the paper's SDXL "HPS Prompts" row of Table 2.
# Paper (all 3200 prompts): CFG HPSv2 0.245 -> HiGS 0.275, win rate 0.96.
#   bash scripts/reproduce_hpsv2.sh            # all 3200 prompts (~9 h on a 5070 Ti)
#   N=500 bash scripts/reproduce_hpsv2.sh      # stratified subset
#   N=8 bash scripts/reproduce_hpsv2.sh        # smoke test
# Each N gets its own folder (outputs/repro_hps<N>/), so runs never overwrite each other.
# Re-running the same command resumes: existing images are skipped.
set -e
cd "$(dirname "$0")/.."
N=${N:-all}
if [ "$N" = "all" ]; then NSET=null; else NSET=$N; fi
TAG=hps${N}
A=outputs/repro_${TAG}/cfg
B=outputs/repro_${TAG}/higs

python scripts/generate.py configs/sdxl_cfg.yaml  --set prompts.n=$NSET output.dir=$A
python scripts/generate.py configs/sdxl_higs.yaml --set prompts.n=$NSET output.dir=$B

# v2.0 = the paper's metric
python -m eval.hpsv2_score $A $B --version v2.0
python scripts/compare.py $A $B --out results/repro_sdxl_${TAG}.csv
echo "REPRO_DONE (v2.0)"

# v2.1 only to investigate absolute-score differences; a failure here must not hide the v2.0 result
set +e
python -m eval.hpsv2_score $A $B --version v2.1 \
  && python scripts/compare.py $A $B --scores scores_hpsv2.1.csv --out results/repro_sdxl_${TAG}_v2.1.csv \
  || echo "v2.1 scoring failed (v2.0 result above is unaffected)"
echo "REPRO_DONE"
