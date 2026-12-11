#!/bin/bash
# Redo two reference runs on the local RTX 3090 (the first batch was made on an RTX 4090), to check
# that H6 does not depend on the card.   bash scripts/partC_run_hwcheck_local.sh OUT_ROOT PID_TO_WAIT_FOR
cd "$(dirname "$0")/.." || exit 1
R=$1
while kill -0 "$2" 2>/dev/null; do sleep 20; done
grep -q ALL_DONE $R/logs/test2_local.log || { echo "main batch did not finish, stopping"; exit 1; }
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
used=$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits)
[ "$used" -lt 4000 ] || { echo "GPU is in use (${used} MiB), stopping"; exit 1; }
set -e
timeout -k 60 3h nice -n 19 $HOME/miniforge3/envs/higs/bin/python -B -u scripts/partC_fdg_run.py \
  --prompts results/partC_fdg/prompts_test.csv --out $R/hw3090 --methods cfg7.5+higs cfg10+higs
timeout -k 60 1h nice -n 19 $HOME/miniforge3/envs/higs/bin/python -B -u scripts/partC_fdg_score.py $R/hw3090
timeout -k 60 1h nice -n 19 $HOME/miniforge3/envs/higs-ir/bin/python -B -u scripts/partC_imagereward.py $R/hw3090/*
echo HW_ALL_DONE
