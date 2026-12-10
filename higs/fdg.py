"""Guidance variants on top of SDXL's CFG, usable together with HiGS (Part C).

Plain CFG pushes everything with one scale:   eps = u + w * (c - u).   Variants:

* FDG (arXiv 2506.19713): low / high frequency get different scales,
      eps = u + w_low * L(c - u) + w_high * H(c - u)
  with L / H the bands of a one-level Laplacian pyramid (L + H = identity). The paper states it on
  x0 predictions; L and H are linear and x0 = z - sigma * eps, so doing it on eps is the same.
  Optionally the colour channels of SDXL's latent (1, 2) get their own w_low.
* time schedule: w_k = 1 + (w - 1) * f_k, f averages 1 over the steps.
* spatial map:   w * m(x), mean(m) = 1, from how much the guided prediction turned at x.
None needs an extra network evaluation.

How it is hooked in (no change to A's files): a forward hook on the UNet replaces both halves
of its output by the guided prediction, so the pipeline's own ``u + g * (c - u)`` returns exactly
that, whatever ``g`` is. HiGS (which patches scheduler.step) then sees the new prediction.

``GuidanceProbe`` also measures how hard every method really pushes: the effective CFG scale
of GA-Eval (arXiv 2602.22570), w_eff = <eps_final - u, c - u> / <c - u, c - u>, averaged over
the steps. It is measured after HiGS, for every method, so methods can be compared at equal push.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .guidance import apply_high_freq_dct_mask
from .spatial import gaussian_blur

N_STEPS = 20
COLOUR = (1, 2)  # SDXL latent: 0 luminance, 1 and 2 colour, 3 structure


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


def fdg_push(delta: torch.Tensor, w_low: float, w_high: float, w_low_colour: float | None = None) -> torch.Tensor:
    """The guidance term added to u."""
    if w_low == w_high and w_low_colour in (None, w_low):
        return w_low * delta
    low = low_band(delta)
    wl = torch.full((1, delta.shape[1], 1, 1), float(w_low), device=delta.device, dtype=delta.dtype)
    if w_low_colour is not None:
        wl[:, list(COLOUR)] = float(w_low_colour)
    return wl * low + w_high * (delta - low)


def fdg_combine(u, delta, w_low, w_high, w_low_colour=None):
    return u + fdg_push(delta, w_low, w_high, w_low_colour)


def time_factor(kind: str, k: int, n: int = N_STEPS) -> float:
    """f_k with mean 1 over k = 0..n-1 (0 = first, noisiest step)."""
    x = k / (n - 1)
    if kind == "early":
        return 1.6 - 1.2 * x
    if kind == "late":
        return 0.4 + 1.2 * x
    if kind == "mid":  # no guidance (w = 1) on the first 3 and the last 3 steps
        return n / (n - 6) if 3 <= k < n - 3 else 0.0
    raise ValueError(kind)


def turn_map(e1: torch.Tensor, e2: torch.Tensor, sign: float, flip: bool) -> torch.Tensor:
    """[B,1,H,W], mean 1. sign=+1: larger where the prediction's direction changed more between the
    last two steps; -1: smaller there. flip: same values at the wrong places (control)."""
    d = 1.0 - F.cosine_similarity(e1, e2, dim=1).unsqueeze(1)
    d = gaussian_blur(d, 3.0)
    z = (d - d.mean(dim=(1, 2, 3), keepdim=True)) / d.std(dim=(1, 2, 3), keepdim=True).clamp_min(1e-8)
    m = (1.0 + sign * 0.5 * z).clamp(0.4, 1.6)
    m = m / m.mean(dim=(1, 2, 3), keepdim=True)
    return m.flip(-1, -2) if flip else m


class GuidanceProbe:
    """Installs the CFG variant (optional) on ``pipe.unet`` and records w_eff at ``scheduler.step``.

    Install once, *before* ``enable_higs``, so that HiGS wraps the recorder and the recorder
    sees the prediction after HiGS.
    """

    def __init__(self, pipe):
        self.configure()
        self.u = self.delta = None
        self.w_eff: list[torch.Tensor] = []
        self.recent: list[torch.Tensor] = []  # last two final predictions, newest last
        pipe.unet.register_forward_hook(self._unet_hook)
        self._orig_step = pipe.scheduler.step
        pipe.scheduler.step = self._step

    def configure(self, scales=None, time=None, space=None):
        """scales: (w_low, w_high[, w_low_colour]) or None = leave the pipeline's own CFG alone.
        time: None | early | late | mid.  space: None | (sign, flip), see turn_map."""
        if scales is None and (time or space):
            raise ValueError("time / space need scales")
        self.scales, self.time, self.space = scales, time, space

    def set_fdg(self, scales):
        self.configure(scales)

    def _unet_hook(self, module, args, out):
        eps = out[0]
        if eps.shape[0] % 2:
            raise RuntimeError("GuidanceProbe needs CFG (guidance_scale > 1)")
        u, c = eps.float().chunk(2)  # diffusers order: unconditional first
        self.u, self.delta = u, c - u
        if self.scales is None:
            return None
        push = fdg_push(self.delta, *self.scales)
        if self.time:
            push = self.delta + time_factor(self.time, len(self.w_eff)) * (push - self.delta)
        if self.space and len(self.recent) == 2:
            push = turn_map(self.recent[1], self.recent[0], *self.space) * push
        g = (u + push).to(eps.dtype)
        return (torch.cat([g, g]),) + tuple(out[1:])

    def _step(self, model_output, *args, **kwargs):
        e = model_output.float()
        d = self.delta.flatten(1)
        self.w_eff.append((((e - self.u).flatten(1) * d).sum(1) / d.pow(2).sum(1)).cpu())
        self.recent = (self.recent + [e])[-2:]
        return self._orig_step(model_output, *args, **kwargs)

    def pop(self) -> list[float]:
        """Per-image w_eff (mean over the steps) of the generation that just finished."""
        w = torch.stack(self.w_eff).mean(0).tolist()
        self.w_eff, self.recent = [], []
        return w


def tweak_higs(guidance, probe: GuidanceProbe, part=None, colour=None, rc=None):
    """Change one HiGSGuidance object in place (A's class is untouched).

    part:   "perp" drops the part of the HiGS term along the CFG direction c - u (it then cannot
            raise w_eff); "par" keeps only that part.
    colour: factor on the colour channels of the HiGS term.
    rc:     (start, end): DCT cutoff moving linearly from t_max to t_min.
    """
    orig_step, cfg = guidance.step, guidance.cfg

    def step(x0, t):
        out = orig_step(x0, t)
        if part:
            d = probe.delta
            dims = (1, 2, 3)
            par = (out * d).sum(dims, keepdim=True) / d.pow(2).sum(dims, keepdim=True) * d
            out = out - par if part == "perp" else par
        if colour is not None:
            out = out.clone()
            out[:, list(COLOUR)] *= colour
        return out

    def filter_diff(diff, t):
        x = min(max((cfg.t_max - t) / (cfg.t_max - cfg.t_min), 0.0), 1.0)
        return apply_high_freq_dct_mask(diff, rc[0] + (rc[1] - rc[0]) * x, cfg.dct_sharpness)

    if part not in (None, "perp", "par"):
        raise ValueError(part)
    if part or colour is not None:
        guidance.step = step
    if rc is not None:
        guidance.filter_diff = filter_diff
    return guidance
