"""Plug HiGS into any diffusers pipeline by wrapping ``scheduler.step``.

Every diffusers pipeline (txt2img, img2img, inpainting, ControlNet, ...) ends
each denoising iteration with ``scheduler.step(model_output, t, latents)``
where ``model_output`` is already the CFG-combined prediction. We intercept it,
convert to the denoised prediction D(z_t) (x0-space), add the HiGS term, and
convert back. So HiGS works with *any* pipeline using a supported scheduler
without copying pipeline code.

Supported schedulers (x0 = z - sigma * model_output in both cases):
  * EulerDiscreteScheduler with prediction_type="epsilon"  (SD1.5 / SDXL)
  * FlowMatchEulerDiscreteScheduler                        (SD3 / SD3.5 / Flux)

Usage:
    guidance = HiGSGuidance(HiGSConfig(...))
    enable_higs(pipe, guidance)     # patch
    images = pipe(prompt, ...).images
    disable_higs(pipe)              # restore
"""
from __future__ import annotations

import types

import torch

from higs import HiGSGuidance

_SUPPORTED = {"EulerDiscreteScheduler", "FlowMatchEulerDiscreteScheduler"}


def _check_scheduler(sch):
    name = type(sch).__name__
    if name not in _SUPPORTED:
        raise NotImplementedError(
            f"HiGS wrapper supports {_SUPPORTED}, got {name}. "
            "Add the x0 <-> model_output conversion for this scheduler first."
        )
    if name == "EulerDiscreteScheduler":
        pt = sch.config.prediction_type
        if pt != "epsilon":
            raise NotImplementedError(f"EulerDiscreteScheduler prediction_type={pt} not supported")


def enable_higs(pipe, guidance: HiGSGuidance, record_stats: bool = True):
    """Patch ``pipe.scheduler`` in place. Returns the scheduler."""
    sch = pipe.scheduler
    _check_scheduler(sch)
    if getattr(sch, "_higs_orig_step", None) is not None:
        disable_higs(pipe)

    sch._higs_orig_step = sch.step
    sch._higs_orig_set_timesteps = sch.set_timesteps
    sch.higs = guidance
    sch.higs_stats = []

    def set_timesteps(self, *args, **kwargs):
        # new generation -> fresh history
        self.higs.reset()
        self.higs_stats = []
        return self._higs_orig_set_timesteps(*args, **kwargs)

    def step(self, model_output, timestep, sample, *args, **kwargs):
        if kwargs.get("s_churn", 0.0):
            raise NotImplementedError("stochastic Euler (s_churn > 0) is not supported with HiGS")
        if self.step_index is None:
            self._init_step_index(timestep)
        sigma = self.sigmas[self.step_index].to(device=sample.device, dtype=torch.float32)
        t_norm = float(timestep) / float(self.config.num_train_timesteps)

        if float(sigma) > 0:
            out32 = model_output.float()
            x0 = sample.float() - sigma * out32           # D(z_t) after CFG
            delta = self.higs.step(x0, t_norm)            # HiGS correction in x0-space
            # x0' = x0 + delta  <=>  out' = (z - x0') / sigma = out - delta / sigma
            model_output = (out32 - delta / sigma).to(model_output.dtype)
            if record_stats:
                self.higs_stats.append({"step": int(self.step_index), "sigma": float(sigma), **self.higs.last_stats})
        return self._higs_orig_step(model_output, timestep, sample, *args, **kwargs)

    sch.set_timesteps = types.MethodType(set_timesteps, sch)
    sch.step = types.MethodType(step, sch)
    return sch


def disable_higs(pipe):
    sch = pipe.scheduler
    if getattr(sch, "_higs_orig_step", None) is None:
        return
    sch.step = sch._higs_orig_step
    sch.set_timesteps = sch._higs_orig_set_timesteps
    sch._higs_orig_step = None
    sch._higs_orig_set_timesteps = None
    sch.higs = None
