#!/bin/bash
# Part C, second test batch (PLAN.md stage 4) on the local RTX 3090.
#   bash scripts/partC_run_test2_local.sh OUT_ROOT      # OUT_ROOT/test holds the first batch
# Resumable: finished images and scores are skipped. Every step has a time limit.
cd "$(dirname "$0")/.." || exit 1
R=$1
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
PY="nice -n 19 $HOME/miniforge3/envs/higs/bin/python -B -u"
IR="nice -n 19 $HOME/miniforge3/envs/higs-ir/bin/python -B -u"
P=results/partC_fdg/prompts_test.csv

free_gpu() {  # SDXL needs about 15 GB; the desktop uses about 0.6 GB
  used=$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits)
  [ "$used" -lt 4000 ] || { echo "GPU is in use (${used} MiB), stopping"; exit 1; }
}
score() {
  timeout -k 60 1h $PY scripts/partC_fdg_score.py "$1" && timeout -k 60 1h $IR scripts/partC_imagereward.py "$1"/*
}
gen() { free_gpu; timeout -k 60 5h $PY scripts/partC_fdg_run.py --prompts $P --out $R/test --methods "$@"; }

set -e -o pipefail
# the first batch was made on an RTX 4090: redo 16 of its images here to see how much the card matters
free_gpu
timeout -k 60 30m $PY scripts/partC_fdg_run.py --prompts $P --out $R/hwcheck --n 16 --methods higs cfg7.5+higs
score $R/hwcheck; echo HWCHECK_DONE
timeout -k 60 1h $PY scripts/partC_saturation_test.py $R/test $R/look_test all:cfg2.5:higs all:cfg7.5:cfg7.5+higs \
  sat:cfg2.5:higs contrast:cfg2.5:higs sharp:cfg2.5:higs
score $R/look_test; echo LOOK_DONE
gen cfg5+higs fdg7.5c5-5+higs fdg10-5+higs fdg7.5-2.5+higs
score $R/test; echo BATCH1_DONE
gen cfg5+higs+perp cfg5+higs+par
score $R/test; echo ALL_DONE
