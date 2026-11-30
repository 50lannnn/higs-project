"""Template for a new HiGS variant (files starting with "_" are NOT auto-imported).

Copy to e.g. higs/variants/temporal_adaptive.py, rename, and select it with
``higs.type: my_variant`` in a config. Extra config keys arrive in ``self.extra``.
"""
import torch

from higs import HiGSGuidance
from higs.registry import register


@register("my_variant")
class MyVariant(HiGSGuidance):
    def reset(self):
        super().reset()
        self.prev_pred = None  # per-generation state goes here

    def weight_at(self, t: float, diff: torch.Tensor, current_pred: torch.Tensor):
        # B: return a scalar or a [B,1,1,1] tensor, e.g. based on ||D_t - D_{t-1}||
        # C: return a [B,1,H,W] spatial map
        base = super().weight_at(t, diff, current_pred)
        self.prev_pred = current_pred
        return base * self.extra.get("gain", 1.0)

    def filter_diff(self, diff: torch.Tensor, t: float) -> torch.Tensor:
        # C: time-varying DCT cutoff, e.g. self.cfg.dct_threshold * f(t)
        return super().filter_diff(diff, t)
