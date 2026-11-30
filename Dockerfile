# Image with all dependencies; the code itself is mounted at /workspace (not copied),
# so `git pull` on the host takes effect without rebuilding.
#
#   docker build -t higs:latest .
# CUDA 12.x images run on any driver >= 525 (nvidia-smi "Driver Version").
# If the server's driver is older (CUDA 11.x), use:
#   docker build --build-arg BASE=pytorch/pytorch:2.7.1-cuda11.8-cudnn9-runtime -t higs:latest .
ARG BASE=pytorch/pytorch:2.7.1-cuda12.6-cudnn9-runtime
FROM ${BASE}

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/hf \
    HPS_ROOT=/hf/hpsv2

RUN apt-get update && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace
COPY requirements.txt /tmp/requirements.txt
COPY scripts/patch_hpsv2.py /tmp/patch_hpsv2.py
# torch comes from the base image; the constraint file stops pip from replacing it
RUN pip freeze | grep -iE "^(torch|torchvision)==" > /tmp/constraints.txt \
    && pip install -c /tmp/constraints.txt -r /tmp/requirements.txt \
    && python /tmp/patch_hpsv2.py \
    && python -c "import torch, diffusers; print('torch', torch.__version__, 'diffusers', diffusers.__version__)"

CMD ["bash"]
