#!/bin/bash
# One-time setup of the ImageReward env (``higs-ir``). The image-reward package pins old
# transformers / timm, so it cannot live in the main ``higs`` env (same recipe Part C used).
#   bash scripts/setup_ir_env.sh              # CUDA 12.8 wheels
#   CUDA=cu124 bash scripts/setup_ir_env.sh   # older driver (check nvidia-smi)
# Then eval/score_all.py runs ImageReward through `conda run -n higs-ir python`
# (or set IR_PY=/path/to/envs/higs-ir/bin/python).
set -e
CUDA=${CUDA:-cu128}
eval "$(conda shell.bash hook)"
conda env list | grep -qE "^higs-ir\s" || conda create -n higs-ir python=3.11 -y
conda activate higs-ir
pip install torch torchvision --index-url https://download.pytorch.org/whl/${CUDA}
pip install image-reward openai-clip "transformers==4.44.2" "huggingface_hub<0.26" pandas
python -c "import ImageReward as RM; RM.load('ImageReward-v1.0'); print('ImageReward OK')"
