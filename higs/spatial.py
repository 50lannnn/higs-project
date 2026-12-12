"""Part C: spatially adaptive HiGS weights m(x, t).

The baseline HiGS term is ``w * gamma(t) * R_c(dD)`` with ONE weight for the whole
image. Here every latent position gets its own weight::

    delta = mask * R_c(dD)          # mask: [B, 1, h, w], applied after the DCT filter
    D'    = D + w * gamma(t) * delta

Every mask goes through the same post-processing (``SpatialMask._finish``):

    raw map  ->  Gaussian blur (blur_sigma, in latent pixels; avoids seams)
             ->  divide by its per-image mean (mean = 1, so the *amount* of guidance
                 matches the baseline and only its *distribution* changes)
             ->  clamp to [m_min, m_max]    (repeat normalise+clamp a few times so the
                 mean stays ~1 after clamping)

Mask types (``mask_type``):
    uniform         m = 1 (identical to the baseline; used as the control)
    delta_boost     m ~ |dD|                -> push harder where D is still changing
    delta_suppress  m ~ 1 / (|dD| + eps)    -> push softer where D is still changing
    consistency     m ~ (1 + mean cos(dD_k, dD_{k-1})) / 2 over the last K steps
                    -> push harder where the change keeps pointing the same way
    xattn           m ~ SDXL cross-attention of the prompt's noun tokens (S-CFG-like)

Used by ``higs/variants/spatial_adaptive.py`` (``higs.type: spatial``).
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import asdict, dataclass, fields
from typing import Optional

import torch
import torch.nn.functional as F

MASK_TYPES = ("uniform", "delta_boost", "delta_suppress", "consistency", "xattn")


@dataclass
class SpatialConfig:
    mask_type: str = "uniform"
    blur_sigma: float = 3.0       # latent pixels (SDXL @1024: 1 latent px = 8 image px)
    m_min: float = 0.25
    m_max: float = 3.0
    consistency_k: int = 3        # number of recent dD kept (-> K-1 neighbouring pairs)
    suppress_eps: float = 0.1     # eps = suppress_eps * mean|dD| (relative, scale-free)
    renorm_iters: int = 5         # normalise -> clamp rounds
    normalize: str = "mean"       # mean: mean(m)=1 (spec)  |  energy: ||m*dD|| = ||dD||

    @classmethod
    def from_dict(cls, d: dict | None) -> "SpatialConfig":
        names = {f.name for f in fields(cls)}
        d = {k: v for k, v in (d or {}).items() if k in names}
        c = cls(**d)
        if c.mask_type not in MASK_TYPES:
            raise ValueError(f"mask_type must be one of {MASK_TYPES}, got {c.mask_type!r}")
        if c.normalize not in ("mean", "energy"):
            raise ValueError(f"normalize must be mean|energy, got {c.normalize!r}")
        return c

    def to_dict(self):
        return asdict(self)


class SpatialHistory:
    """What the mask may look at besides the current dD.

    ``ema``     the HiGS history average (A's HistoryBuffer.ema)
    ``recent``  the last K filtered dD (newest last), for the consistency mask
    """

    def __init__(self, k: int = 3):
        self.recent: deque = deque(maxlen=max(int(k), 1))
        self.ema: Optional[torch.Tensor] = None

    def push(self, delta: torch.Tensor):
        self.recent.append(delta.detach().float())

    def reset(self):
        self.recent.clear()
        self.ema = None


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def gaussian_blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable Gaussian blur of a [B,1,H,W] map, reflect padding (keeps constants constant)."""
    if sigma <= 0:
        return x
    r = int(math.ceil(3 * sigma))
    r = min(r, x.shape[-1] - 1, x.shape[-2] - 1)
    k = torch.arange(-r, r + 1, device=x.device, dtype=x.dtype)
    k = torch.exp(-0.5 * (k / sigma) ** 2)
    k = k / k.sum()
    x = F.pad(x, (r, r, 0, 0), mode="reflect")
    x = F.conv2d(x, k.view(1, 1, 1, -1))
    x = F.pad(x, (0, 0, r, r), mode="reflect")
    x = F.conv2d(x, k.view(1, 1, -1, 1))
    return x


def _per_image_mean(x: torch.Tensor) -> torch.Tensor:
    return x.mean(dim=(1, 2, 3), keepdim=True)


# --------------------------------------------------------------------------- #
# the mask
# --------------------------------------------------------------------------- #
class SpatialMask:
    """``SpatialMask(cfg).compute(delta_D, history_state, t_norm, extras) -> [B,1,h,w]``."""

    def __init__(self, cfg: SpatialConfig | dict | None = None):
        self.cfg = cfg if isinstance(cfg, SpatialConfig) else SpatialConfig.from_dict(cfg)
        self._warned = set()

    # ---- raw maps (before blur / normalise / clamp) ---------------------- #
    def _raw(self, delta: torch.Tensor, hist: SpatialHistory | None, t: float, extras: dict):
        kind = self.cfg.mask_type
        mag = delta.abs().mean(dim=1, keepdim=True)  # channel-mean |dD|, [B,1,h,w]

        if kind == "delta_boost":
            return mag

        if kind == "delta_suppress":
            eps = self.cfg.suppress_eps * _per_image_mean(mag) + 1e-12
            return 1.0 / (mag + eps)

        if kind == "consistency":
            rec = list(hist.recent) if hist is not None else []
            if len(rec) < 2:  # not enough history yet -> uniform
                return None
            cos = []
            for a, b in zip(rec[:-1], rec[1:]):
                cos.append(F.cosine_similarity(a, b, dim=1, eps=1e-8).unsqueeze(1))
            c = torch.stack(cos, 0).mean(0)  # [B,1,h,w] in [-1, 1]
            return (1.0 + c) / 2.0           # [0, 1]: aligned -> 1, oscillating -> 0

        if kind == "xattn":
            a = (extras or {}).get("xattn")
            if a is None:
                if "xattn" not in self._warned:
                    print("[spatial] xattn mask requested but no attention map available -> uniform")
                    self._warned.add("xattn")
                return None
            a = a.to(device=delta.device, dtype=delta.dtype)
            if a.shape[-2:] != delta.shape[-2:]:
                a = F.interpolate(a, size=delta.shape[-2:], mode="bilinear", align_corners=False)
            return a

        raise ValueError(kind)

    def _finish(self, raw: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
        c = self.cfg
        m = gaussian_blur(raw.float(), c.blur_sigma).clamp_min(0)
        if c.normalize == "mean":
            target = lambda m: _per_image_mean(m)  # noqa: E731
        else:  # energy: ||m*dD||_2 == ||dD||_2  <=>  mean(m^2 e) == mean(e), e = sum_c dD^2
            e = delta.float().pow(2).sum(1, keepdim=True)
            target = lambda m: torch.sqrt(_per_image_mean(m.pow(2) * e) / (_per_image_mean(e) + 1e-30))  # noqa: E731
        for _ in range(max(c.renorm_iters, 1)):
            s = target(m)
            m = torch.where(s > 0, m / s.clamp_min(1e-30), torch.ones_like(m))
            m = m.clamp(c.m_min, c.m_max)
        return m

    def compute(self, delta_D: torch.Tensor, history_state: SpatialHistory | None = None,
                t_norm: float = 1.0, extras: dict | None = None) -> torch.Tensor:
        B, _, H, W = delta_D.shape
        ones = torch.ones(B, 1, H, W, device=delta_D.device, dtype=torch.float32)
        if self.cfg.mask_type == "uniform":
            # blur / normalise / clamp of a constant 1 is exactly 1; skip them so the
            # control run is bit-identical to the baseline (no float round-off).
            return ones
        raw = self._raw(delta_D.float(), history_state, t_norm, extras or {})
        if raw is None:
            return ones
        return self._finish(raw, delta_D)
