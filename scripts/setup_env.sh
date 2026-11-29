#!/bin/bash
# One-time environment setup (Linux / WSL). Usage:
#   conda create -n higs python=3.11 -y && conda activate higs
#   bash scripts/setup_env.sh
set -e
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt

# hpsv2 1.2.0 on PyPI ships without the CLIP BPE vocab file -> copy it from open_clip.
python - <<'EOF'
import os, shutil, hpsv2, open_clip
dst = os.path.join(os.path.dirname(hpsv2.__file__), "src/open_clip/bpe_simple_vocab_16e6.txt.gz")
src = os.path.join(os.path.dirname(open_clip.__file__), "bpe_simple_vocab_16e6.txt.gz")
if not os.path.exists(dst):
    shutil.copy(src, dst)
    print("patched hpsv2 BPE vocab ->", dst)
else:
    print("hpsv2 BPE vocab OK")
EOF
