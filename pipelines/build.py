"""Build diffusers pipelines from the ``model`` section of a config."""
from __future__ import annotations

import torch

DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}

DEFAULT_IDS = {
    "sdxl": "stabilityai/stable-diffusion-xl-base-1.0",
    "sd3": "stabilityai/stable-diffusion-3-medium-diffusers",
    "sd3.5": "stabilityai/stable-diffusion-3.5-medium",
}


def load_pipeline(model_cfg: dict, device: str = "cuda"):
    name = model_cfg["name"]
    model_id = model_cfg.get("id") or DEFAULT_IDS[name]
    dtype = DTYPES[model_cfg.get("dtype", "fp16")]

    if name == "sdxl":
        from diffusers import StableDiffusionXLPipeline

        kw = {"variant": "fp16"} if dtype == torch.float16 else {}
        pipe = StableDiffusionXLPipeline.from_pretrained(model_id, torch_dtype=dtype, use_safetensors=True, **kw)
    elif name in ("sd3", "sd3.5"):
        from diffusers import StableDiffusion3Pipeline

        # T5-XXL alone is ~9.5GB in bf16. On a 16GB GPU / 16GB-RAM machine, quantize it
        # (diffusers' recommended recipe) instead of CPU offload, which loads every
        # component into RAM first and can freeze WSL.
        t5 = model_cfg.get("t5", "full")  # full | 8bit | 4bit | drop
        kw = {}
        if t5 in ("8bit", "4bit"):
            from transformers import BitsAndBytesConfig, T5EncoderModel

            q = BitsAndBytesConfig(load_in_8bit=True) if t5 == "8bit" else BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype)
            kw["text_encoder_3"] = T5EncoderModel.from_pretrained(
                model_id, subfolder="text_encoder_3", quantization_config=q, torch_dtype=dtype)
        elif t5 == "drop":  # lowest memory, but changes the model's text conditioning
            kw.update(text_encoder_3=None, tokenizer_3=None)
        elif t5 != "full":
            raise ValueError(f"model.t5 must be full|8bit|4bit|drop, got {t5}")
        pipe = StableDiffusion3Pipeline.from_pretrained(model_id, torch_dtype=dtype, **kw)
    else:
        raise ValueError(f"unknown model {name}")

    # SDXL's VAE upcasts to fp32; decoding a 1024px batch at once can exceed 16GB and
    # silently spill into shared memory (10x slower). Decode one image at a time.
    if model_cfg.get("vae_slicing", True) and hasattr(pipe, "vae"):
        pipe.vae.enable_slicing()

    if model_cfg.get("cpu_offload", False):
        pipe.enable_model_cpu_offload()
    else:
        pipe.to(device)
    pipe.set_progress_bar_config(disable=True)
    return pipe
