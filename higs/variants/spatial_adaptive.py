"""Part C: spatially adaptive HiGS (``higs.type: spatial``).

No changes to A's code: we only override ``filter_diff``, which A's
``HiGSGuidance.step`` calls right after the DCT position and right before
``return scale * diff``. So

    A:  return w*gamma(t) * R_c(dD)
    C:  return w*gamma(t) * (mask * R_c(dD))

Config (all keys besides HiGSConfig's land in ``self.extra``)::

    higs:
      enabled: true
      type: spatial
      mask_type: delta_boost   # uniform | delta_boost | delta_suppress | consistency | xattn
      blur_sigma: 3.0
      m_min: 0.25
      m_max: 3.0
      consistency_k: 3

Extra per-step stats (``mask_mean/std/min/max``, ``energy_ratio``, ``gamma``,
``mean_abs_dD``) are merged into ``last_stats`` -> ``higs_stats.csv``.
Set ``guidance.trace = []`` to also keep, per step, D, the mask and the stats
(for the heatmap figures in scripts/partC_trace.py).
"""
from __future__ import annotations

import torch

from higs import HiGSGuidance
from higs.registry import register
from higs.spatial import SpatialConfig, SpatialHistory, SpatialMask

# Optional source of model-internal extras (e.g. cross-attention maps). The xattn
# runner sets this to a zero-argument callable returning a dict; see higs/spatial_xattn.py.
EXTRAS_PROVIDER = None


def set_extras_provider(fn):
    global EXTRAS_PROVIDER
    EXTRAS_PROVIDER = fn


@register("spatial")
class SpatialHiGS(HiGSGuidance):
    def __init__(self, cfg=None, **kwargs):
        super().__init__(cfg, **kwargs)
        self.scfg = SpatialConfig.from_dict(self.extra)
        unknown = set(self.extra) - set(self.scfg.to_dict())
        if unknown:
            raise KeyError(f"unknown spatial keys {sorted(unknown)}")
        self.mask = SpatialMask(self.scfg)
        self.state = SpatialHistory(self.scfg.consistency_k)
        self.trace = None  # list -> record per-step tensors (debug / figures)
        self._sp: dict = {}

    def reset(self):
        super().reset()
        self.state.reset()
        self._sp = {}
        if self.trace is not None:
            self.trace.clear()

    def gamma(self, t: float) -> float:
        return float(self.schedule_fn(t, self.cfg.t_min, self.cfg.t_max))

    def filter_diff(self, diff: torch.Tensor, t: float) -> torch.Tensor:
        diff = super().filter_diff(diff, t)        # A's DCT high-pass
        self.state.push(diff)                       # consistency history (every step)
        self.state.ema = self.history.ema
        g = self.gamma(t)
        mag = float(diff.abs().mean())
        self._sp = {"gamma": g, "mean_abs_dD": mag}
        if g == 0.0 and self.trace is None:
            return diff                              # weight 0: mask cannot matter, skip it
        extras = EXTRAS_PROVIDER() if (EXTRAS_PROVIDER is not None and self.scfg.mask_type == "xattn") else {}
        m = self.mask.compute(diff, self.state, t, extras)
        out = m * diff
        e = float(out.flatten(1).norm(dim=1).mean() / diff.flatten(1).norm(dim=1).mean().clamp_min(1e-30))
        self._sp.update(mask_mean=float(m.mean()), mask_std=float(m.std()), mask_min=float(m.min()),
                        mask_max=float(m.max()), energy_ratio=e)
        self._sp["_mask"] = m
        return out

    def step(self, current_pred: torch.Tensor, timestep: float) -> torch.Tensor:
        self._sp = {}
        out = super().step(current_pred, timestep)
        m = self._sp.pop("_mask", None)
        if not self._sp:  # first step (empty history): A's step returns 0 before filter_diff
            self._sp = {"gamma": self.gamma(timestep), "mean_abs_dD": 0.0}
        self.last_stats.update(self._sp)
        if self.trace is not None:
            self.trace.append({
                **{k: v for k, v in self.last_stats.items()},
                "D": current_pred.detach().float().cpu(),
                "mask": None if m is None else m.detach().cpu(),
            })
        return out
