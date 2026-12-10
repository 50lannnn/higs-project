"""Frequency-Decoupled Guidance (FDG, arXiv 2506.19713) for SDXL, usable together with HiGS.

Plain CFG pushes every frequency with one scale w:   eps = u + w * (c - u)
FDG uses two:                                        eps = u + w_low * L(c - u) + w_high * H(c - u)

with L / H the low / high band of a one-level Laplacian pyramid (L + H = identity). The paper
states it on x0 predictions; L and H are linear and x0 = z - sigma * eps, so doing it on eps
is the same thing. No extra network evaluation.

How it is hooked in (no change to A's files): a forward hook on the UNet replaces both halves
of its output by the FDG prediction, so the pipeline's own ``u + g * (c - u)`` returns exactly
that, whatever ``g`` is. HiGS (which patches scheduler.step) then sees the FDG prediction.

``GuidanceProbe`` also measures how hard every method really pushes: the effective CFG scale
of GA-Eval (arXiv 2602.22570), w_eff = <eps_final - u, c - u> / <c - u, c - u>, averaged over
the steps. It is measured after HiGS, for every method, so methods can be compared at equal push.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def _blur(x: torch.Tensor) -> torch.Tensor:
    k = torch.tensor([1.0, 4.0, 6.0, 4.0, 1.0], device=x.device, dtype=x.dtype) / 16.0
    c = x.shape[1]
    x = F.conv2d(F.pad(x, (2, 2, 0, 0), mode="reflect"), k.view(1, 1, 1, 5).expand(c, 1, 1, 5), groups=c)
    return F.conv2d(F.pad(x, (0, 0, 2, 2), mode="reflect"), k.view(1, 1, 5, 1).expand(c, 1, 5, 1), groups=c)


def low_band(x: torch.Tensor) -> torch.Tensor:
    """pyrup(pyrdown(x)): the low band of a one-level Laplacian pyramid."""
    h, w = x.shape[-2:]
    d = F.interpolate(_blur(x), size=(h // 2, w // 2), mode="bilinear", align_corners=False)
    return _blur(F.interpolate(d, size=(h, w), mode="bilinear", align_corners=False))


def fdg_combine(u: torch.Tensor, delta: torch.Tensor, w_low: float, w_high: float) -> torch.Tensor:
    if w_low == w_high:
        return u + w_low * delta
    low = low_band(delta)
    return u + w_low * low + w_high * (delta - low)


class GuidanceProbe:
    """Installs FDG (optional) on ``pipe.unet`` and records w_eff at ``pipe.scheduler.step``.

    Install once, *before* ``enable_higs``, so that HiGS wraps the recorder and the recorder
    sees the prediction after HiGS.
    """

    def __init__(self, pipe):
        self.scales = None
        self.u = self.delta = None
        self.w_eff: list[torch.Tensor] = []
        pipe.unet.register_forward_hook(self._unet_hook)
        self._orig_step = pipe.scheduler.step
        pipe.scheduler.step = self._step

    def set_fdg(self, scales):
        """``(w_low, w_high)`` to use FDG, ``None`` for the pipeline's own CFG."""
        self.scales = None if scales is None else (float(scales[0]), float(scales[1]))

    def _unet_hook(self, module, args, out):
        eps = out[0]
        if eps.shape[0] % 2:
            raise RuntimeError("GuidanceProbe needs CFG (guidance_scale > 1)")
        u, c = eps.float().chunk(2)  # diffusers order: unconditional first
        self.u, self.delta = u, c - u
        if self.scales is None:
            return None
        g = fdg_combine(u, self.delta, *self.scales).to(eps.dtype)
        return (torch.cat([g, g]),) + tuple(out[1:])

    def _step(self, model_output, *args, **kwargs):
        d = self.delta.flatten(1)
        push = (model_output.float() - self.u).flatten(1)
        self.w_eff.append(((push * d).sum(1) / d.pow(2).sum(1)).cpu())
        return self._orig_step(model_output, *args, **kwargs)

    def pop(self) -> list[float]:
        """Per-image w_eff (mean over the steps) of the generation that just finished."""
        w = torch.stack(self.w_eff).mean(0).tolist()
        self.w_eff = []
        return w
