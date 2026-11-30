#!/bin/bash
# One-time environment setup without Docker (Linux / WSL). Usage:
#   conda create -n higs python=3.11 -y && conda activate higs
#   bash scripts/setup_env.sh                 # default: CUDA 12.8 wheels (needed for RTX 50xx)
#   CUDA=cu124 bash scripts/setup_env.sh      # older GPU / driver (check `nvidia-smi`)
#   CUDA=cpu   bash scripts/setup_env.sh      # no GPU (tests only)
# With Docker, use the Dockerfile instead (see README).
set -e
cd "$(dirname "$0")/.."
CUDA=${CUDA:-cu128}
pip install torch torchvision --index-url https://download.pytorch.org/whl/${CUDA}
pip install -r requirements.txt
python scripts/patch_hpsv2.py
