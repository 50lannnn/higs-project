"""Orthonormal 2D DCT-II / inverse, implemented with cached basis matrices.

Equivalent to ``torch_dct.dct_2d(x, norm="ortho")`` / ``idct_2d`` used in the
paper's Algorithm 2, but with no extra dependency. Latents are small
(e.g. 128x128 for SDXL @1024px), so matmul is cheap.
"""
from __future__ import annotations

import math
from functools import lru_cache

import torch


@lru_cache(maxsize=16)
def _dct_matrix(n: int, device: str, dtype: torch.dtype) -> torch.Tensor:
    # C[k, i] = s_k * cos(pi * (2i + 1) * k / (2n)),  s_0 = sqrt(1/n), s_k = sqrt(2/n)
    i = torch.arange(n, dtype=torch.float64)
    k = i.view(-1, 1)
    c = torch.cos(math.pi * (2 * i + 1) * k / (2 * n)) * math.sqrt(2.0 / n)
    c[0] /= math.sqrt(2.0)
    return c.to(device=device, dtype=dtype)


def _mats(x: torch.Tensor):
    h, w = x.shape[-2], x.shape[-1]
    dev = str(x.device)
    return _dct_matrix(h, dev, x.dtype), _dct_matrix(w, dev, x.dtype)


def dct2(x: torch.Tensor) -> torch.Tensor:
    """2D orthonormal DCT-II over the last two dims."""
    ch, cw = _mats(x)
    return ch @ x @ cw.T


def idct2(x: torch.Tensor) -> torch.Tensor:
    """Inverse of :func:`dct2` (orthonormal => transpose)."""
    ch, cw = _mats(x)
    return ch.T @ x @ cw
