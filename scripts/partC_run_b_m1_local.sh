#!/bin/bash
# Part B's M1 and plain w=2.75 on the same 436 test prompts and seeds, on the local RTX 3090,
# so B's method can be compared with Part C's runs on one card.
#   bash scripts/partC_run_b_m1_local.sh CODE_DIR OUT_ROOT
# CODE_DIR = this branch plus B's higs/variants/temporal_adaptive.py and results/b_refs_sdxl_s20_dev100.json
cd "$1" || exit 1
R=$2
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
PY="nice -n 19 $HOME/miniforge3/envs/higs/bin/python -B -u"
used=$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits)
[ "$used" -lt 4000 ] || { echo "GPU is in use (${used} MiB), stopping"; exit 1; }
set -e
timeout -k 60 3h $PY scripts/partC_fdg_run.py --prompts results/partC_fdg/prompts_test.csv --out $R/test --methods higs2.75+m1 higs2.75
timeout -k 60 1h $PY scripts/partC_fdg_score.py $R/test
timeout -k 60 1h nice -n 19 $HOME/miniforge3/envs/higs-ir/bin/python -B -u scripts/partC_imagereward.py $R/test/higs2.75+m1 $R/test/higs2.75
echo M1_ALL_DONE
