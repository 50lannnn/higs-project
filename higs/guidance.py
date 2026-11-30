"""History-Guided Sampling (HiGS), following Algorithms 2 & 3 of the paper.

All tensors are *denoised predictions* D(z_t) (x0-space), shape [B, C, H, W].
``timestep`` is normalised to [0, 1] with 1 = pure noise.

Extension points for B / C (subclass and override):
  * ``weight_at(t, diff)``      -> scalar or [B,1,1,1] or [B,1,H,W] weight   (B: temporal, C: spatial)
  * ``filter_diff(diff, t)``    -> frequency filtering (C: time-varying Rc)
  * ``history`` object          -> how the history average g(H_k) is formed
"""
from __future__ import annotations

from dataclasses import dataclass, asdict, fields, replace
from typing import Callable, Optional

import torch

from .dct import dct2, idct2


# --------------------------------------------------------------------------- #
# Algorithm 2: utilities
# --------------------------------------------------------------------------- #
def project(v0: torch.Tensor, v1: torch.Tensor):
    """Split v0 into components parallel / orthogonal to v1 (per sample)."""
    dtype = v0.dtype
    v0, v1 = v0.double(), v1.double()
    v1 = torch.nn.functional.normalize(v1, dim=[-1, -2, -3])
    v0_parallel = (v0 * v1).sum(dim=[-1, -2, -3], keepdim=True) * v1
    v0_orthogonal = v0 - v0_parallel
    return v0_parallel.to(dtype), v0_orthogonal.to(dtype)


def square_root_schedule(t: float, start: float = 0.0, end: float = 1.0) -> float:
    if t > end or t <= start:
        return 0.0
    return ((t - start) / (end - start)) ** 0.5


def linear_schedule(t: float, start: float = 0.0, end: float = 1.0) -> float:
    """Eq. (32): w * (t - tmin) / (tmax - tmin) inside the interval."""
    if t > end or t <= start:
        return 0.0
    return (t - start) / (end - start)


def constant_schedule(t: float, start: float = 0.0, end: float = 1.0) -> float:
    """Eq. (31): constant inside the interval."""
    if t > end or t <= start:
        return 0.0
    return 1.0


SCHEDULES: dict[str, Callable[[float, float, float], float]] = {
    "sqrt": square_root_schedule,
    "linear": linear_schedule,
    "constant": constant_schedule,
}


def apply_high_freq_dct_mask(diff: torch.Tensor, threshold: float = 0.05, sharpness: float = 50.0):
    """Sigmoid high-pass filter in the DCT domain, Eq. (8)."""
    B, C, H, W = diff.shape
    device = diff.device
    X = dct2(diff)
    u = torch.arange(H, device=device).view(H, 1) / H
    v = torch.arange(W, device=device).view(1, W) / W
    d = torch.sqrt(u**2 + v**2)  # normalised distance from DC
    mask = torch.sigmoid((d - threshold) * sharpness).to(X.dtype)
    return idct2(X * mask).to(diff.dtype)


class HistoryBuffer:
    """EMA of past predictions, exactly as in Algorithm 2.

    Note: like the paper's code, the EMA starts from zeros, so after the first
    ``add`` it equals ``alpha * D_0`` (not ``D_0``). We keep this for faithful
    reproduction; set ``init_with_first=True`` to start from D_0 instead.
    """

    def __init__(self, ema_alpha: float = 0.75, init_with_first: bool = False):
        self.ema: Optional[torch.Tensor] = None
        self.ema_alpha = ema_alpha
        self.init_with_first = init_with_first

    def add(self, current_pred: torch.Tensor):
        if self.ema is None:
            if self.init_with_first:
                self.ema = current_pred.clone()
                return
            self.ema = torch.zeros_like(current_pred)
        self.ema = self.ema_alpha * current_pred + (1 - self.ema_alpha) * self.ema

    def reset(self):
        self.ema = None


# --------------------------------------------------------------------------- #
# Algorithm 3: HiGS guidance
# --------------------------------------------------------------------------- #
@dataclass
class HiGSConfig:
    w_higs: float = 1.75          # wHiGS
    t_min: float = 0.4
    t_max: float = 1.0
    eta: float = 1.0              # weight of the parallel component (1 = no projection)
    ema_alpha: float = 0.5        # paper: 0.5 for Table 2, 0.75 for Table 1
    dct_threshold: float = 0.05   # Rc; < 0 disables the DCT filter
    dct_sharpness: float = 50.0   # lambda
    schedule: str = "sqrt"        # sqrt | linear | constant
    init_with_first: bool = False  # see HistoryBuffer

    def to_dict(self):
        return asdict(self)


class HiGSGuidance:
    """Returns the additive HiGS term  w(t) * iDCT(H * DCT(dD(eta))).

    Keyword arguments that are HiGSConfig fields override ``cfg``; any other
    keyword (e.g. a B/C variant's own hyper-parameter) is kept in ``self.extra``.
    """

    def __init__(self, cfg: HiGSConfig | None = None, **kwargs):
        names = {f.name for f in fields(HiGSConfig)}
        known = {k: v for k, v in kwargs.items() if k in names}
        self.extra = {k: v for k, v in kwargs.items() if k not in names}
        if cfg is None:
            cfg = HiGSConfig(**known)
        elif known:
            cfg = replace(cfg, **known)
        self.cfg = cfg
        self.history = HistoryBuffer(self.cfg.ema_alpha, self.cfg.init_with_first)
        self.schedule_fn = SCHEDULES[self.cfg.schedule]
        self.last_stats: dict = {}

    # ---- hooks for B / C ------------------------------------------------- #
    def weight_at(self, t: float, diff: torch.Tensor, current_pred: torch.Tensor):
        """Guidance weight. Baseline: w_higs * schedule(t). May return a tensor."""
        return self.cfg.w_higs * self.schedule_fn(t, self.cfg.t_min, self.cfg.t_max)

    def filter_diff(self, diff: torch.Tensor, t: float) -> torch.Tensor:
        if self.cfg.dct_threshold >= 0:
            return apply_high_freq_dct_mask(diff, self.cfg.dct_threshold, self.cfg.dct_sharpness)
        return diff

    # ---- main ------------------------------------------------------------ #
    def reset(self):
        self.history.reset()
        self.last_stats = {}

    def step(self, current_pred: torch.Tensor, timestep: float) -> torch.Tensor:
        """current_pred: CFG-guided x0 prediction (fp32 recommended)."""
        if self.history.ema is None:
            self.history.add(current_pred)
            self.last_stats = {"t": timestep, "scale": 0.0, "diff_norm": 0.0}
            return torch.zeros_like(current_pred)

        diff = current_pred - self.history.ema
        diff_par, diff_orth = project(diff, current_pred)
        diff = diff_orth + diff_par * self.cfg.eta

        scale = self.weight_at(timestep, diff, current_pred)

        self.history.add(current_pred)

        diff = self.filter_diff(diff, timestep)
        self.last_stats = {
            "t": timestep,
            "scale": float(scale.mean()) if torch.is_tensor(scale) else float(scale),
            "diff_norm": float(diff.flatten(1).norm(dim=1).mean()),
        }
        return scale * diff
