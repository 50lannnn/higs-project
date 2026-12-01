"""Part B: temporally adaptive HiGS.

One variant, ``higs.type: temporal``. Every feature is off by default, in which
case the output is bit-identical to the paper baseline (see tests/test_temporal.py),
so each knob is a clean ablation on top of the paper's method.

Per-image weight  w_i(t) = w_higs * schedule(t) * f_i(t), with f the product of
the enabled factors (all clipped to [factor_min, factor_max]):

  norm_beta   (M1, norm-adaptive strength)
      f = (ref_k / ||dD_i||)^beta, ref_k = reference ||dD|| at step k (median over
      the dev set, ``norm_ref``) -> prompts whose prediction still changes a lot get a
      smaller push, quiet ones a larger one. beta=0 -> baseline, beta=1 -> every image
      gets the same guidance magnitude at a given step.
  cos_gamma   (M2, direction-consistency gate)
      f = 1 + gamma * (cos(dD_k, dD_{k-1}) - cos_ref_k): extrapolate more when the
      history direction is more stable than usual at this step, less when it
      oscillates. Without cos_ref the raw cosine is used, which mostly reshapes the
      schedule (cos rises from ~0.65 to ~0.95 over the active steps on SDXL).

History (EMA) options:
  alpha_mode: fixed | change | stepinv
      change : alpha_i = clip(alpha * (c_i / change_ref_k)^kappa) with
               c_i = ||D_k - D_{k-1}|| / ||D_k||  (big change -> trust history less)
      stepinv: alpha_eff = 1 - (1 - alpha)^(dt / dt_ref): same EMA time constant for
               any number of steps (identical to fixed alpha at dt == dt_ref).
  bias_correct: Adam-style EMA bias correction ema / (1 - (1 - alpha)^n); the paper's
               EMA starts from 0, so early dD contains a spurious +(1-alpha)^n * D part.

Diagnostics: ``trace: path.csv`` appends one row per image per step
(t, ||dD||, ||D||, step change, cosines, weights, alpha) for analysis.
"""
from __future__ import annotations

import atexit
import os

import torch

from higs import HiGSGuidance, project
from higs.registry import register

_EPS = 1e-12


def _norm(x: torch.Tensor) -> torch.Tensor:
    return x.flatten(1).float().norm(dim=1)


def _cos(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    a, b = a.flatten(1).float(), b.flatten(1).float()
    return (a * b).sum(1) / (a.norm(dim=1) * b.norm(dim=1) + _EPS)


def _load_ref(value, key: str):
    """A reference table may be given inline or as ``path.json`` (from analysis/b_trace.py)."""
    if isinstance(value, str):
        import json

        with open(value) as f:
            return json.load(f)[key]
    return value


def _lookup(table, k: int, default: float | None = None):
    """Per-step reference value; ``table`` is a list indexed by step or a scalar."""
    if table is None:
        return default
    if isinstance(table, (int, float)):
        return float(table)
    return float(table[min(k, len(table) - 1)])


@register("temporal")
class TemporalAdaptiveHiGS(HiGSGuidance):
    def __init__(self, cfg=None, **kwargs):
        super().__init__(cfg, **kwargs)
        e = self.extra
        self.norm_beta = float(e.get("norm_beta", 0.0))
        self.norm_ref = _load_ref(e.get("norm_ref"), "norm_ref")  # list per step, scalar or json
        self.cos_gamma = float(e.get("cos_gamma", 0.0))
        self.cos_ref = _load_ref(e.get("cos_ref"), "cos_ref")  # None -> raw cos
        self.fmin = float(e.get("factor_min", 0.0))
        self.fmax = float(e.get("factor_max", 1e9))
        self.alpha_mode = e.get("alpha_mode", "fixed")
        self.kappa = float(e.get("kappa", 1.0))
        self.change_ref = _load_ref(e.get("change_ref"), "change_ref")
        self.alpha_min = float(e.get("alpha_min", 0.05))
        self.alpha_max = float(e.get("alpha_max", 0.95))
        self.dt_ref = float(e.get("dt_ref", 0.05))
        self.bias_correct = bool(e.get("bias_correct", False))
        self.trace_path = e.get("trace")
        self._trace_rows: list[dict] = []
        self._gen = 0
        if self.alpha_mode not in ("fixed", "change", "stepinv"):
            raise ValueError(f"alpha_mode {self.alpha_mode!r}")
        if self.norm_beta and self.norm_ref is None:
            raise ValueError("norm_beta > 0 needs norm_ref (per-step reference ||dD||)")
        if self.alpha_mode == "change" and self.change_ref is None:
            raise ValueError("alpha_mode=change needs change_ref")
        if self.trace_path:
            atexit.register(self._flush)
        self.reset()

    # ------------------------------------------------------------------ #
    def reset(self):
        super().reset()
        self._flush()
        if getattr(self, "k", 0) > 0:  # count only generations that actually ran
            self._gen += 1
        self.k = 0                 # number of step() calls in this generation
        self.n_added = 0           # number of predictions in the EMA
        self.prev_pred = None
        self.prev_diff = None
        self.prev_t = None
        self.history.ema_alpha = self.cfg.ema_alpha

    def _flush(self):
        if not (self.trace_path and self._trace_rows):
            return
        import pandas as pd

        new = not os.path.exists(self.trace_path)
        pd.DataFrame(self._trace_rows).to_csv(self.trace_path, mode="a", header=new, index=False)
        self._trace_rows = []

    # ------------------------------------------------------------------ #
    def _alpha(self, t: float, change: torch.Tensor | None):
        a = self.cfg.ema_alpha
        if self.alpha_mode == "stepinv" and self.prev_t is not None:
            dt = max(self.prev_t - t, 1e-6)
            return 1.0 - (1.0 - a) ** (dt / self.dt_ref)
        if self.alpha_mode == "change" and change is not None:
            ref = _lookup(self.change_ref, self.k)
            al = a * (change / max(ref, _EPS)) ** self.kappa
            return al.clamp(self.alpha_min, self.alpha_max).view(-1, 1, 1, 1)
        return a

    def _history_mean(self) -> torch.Tensor:
        ema = self.history.ema
        if self.bias_correct and not self.history.init_with_first:
            # ema = sum_i w_i D_i + zero_w * 0 with sum_i w_i = 1 - zero_w
            z = self._zero_w
            return ema / ((1.0 - z).clamp_min(1e-3) if torch.is_tensor(z) else max(1.0 - z, 1e-3))
        return ema

    def _add(self, pred: torch.Tensor, alpha):
        self.history.ema_alpha = alpha
        self.history.add(pred)
        self._zero_w = (1.0 - alpha) * (self._zero_w if self.n_added else 1.0)
        self.n_added += 1

    # ------------------------------------------------------------------ #
    def weight_at(self, t, diff, current_pred):
        base = super().weight_at(t, diff, current_pred)
        B = diff.shape[0]
        f = torch.ones(B, device=diff.device)
        dn = _norm(diff)
        if self.norm_beta:
            ref = _lookup(self.norm_ref, self.k)
            f = f * (ref / dn.clamp_min(_EPS)) ** self.norm_beta
        if self.cos_gamma and self.prev_diff is not None:
            c = _cos(diff, self.prev_diff)
            if self.cos_ref is not None:  # per-image deviation from the typical cos at this step
                c = c - _lookup(self.cos_ref, self.k)
            f = f * (1.0 + self.cos_gamma * c)
        f = f.clamp(self.fmin, self.fmax)
        self._last_factor = f
        if not (self.norm_beta or self.cos_gamma):
            return base  # exact baseline path (python float)
        return (base * f).view(-1, 1, 1, 1).to(diff.dtype)

    def step(self, current_pred: torch.Tensor, timestep: float) -> torch.Tensor:
        t = float(timestep)
        change = None
        if self.prev_pred is not None:
            change = _norm(current_pred - self.prev_pred) / _norm(current_pred).clamp_min(_EPS)
        alpha = self._alpha(t, change)

        if self.history.ema is None:  # first step: only record history (Algorithm 2)
            self._add(current_pred, alpha)
            self.last_stats = {"t": t, "scale": 0.0, "diff_norm": 0.0}
            self._record(t, None, current_pred, 0.0, change, alpha, None)
            self._advance(t, current_pred, None)
            return torch.zeros_like(current_pred)

        diff = current_pred - self._history_mean()
        diff_par, diff_orth = project(diff, current_pred)
        diff = diff_orth + diff_par * self.cfg.eta

        scale = self.weight_at(t, diff, current_pred)
        self._add(current_pred, alpha)
        raw_diff = diff
        diff = self.filter_diff(diff, t)
        self.last_stats = {
            "t": t,
            "scale": float(scale.mean()) if torch.is_tensor(scale) else float(scale),
            "diff_norm": float(diff.flatten(1).norm(dim=1).mean()),
        }
        self._record(t, raw_diff, current_pred, scale, change, alpha, diff)
        self._advance(t, current_pred, raw_diff)
        return scale * diff

    def _advance(self, t, pred, diff):
        self.prev_t, self.prev_pred, self.prev_diff = t, pred, diff
        self.k += 1

    def _record(self, t, diff, pred, scale, change, alpha, filtered):
        if not self.trace_path:
            return
        B = pred.shape[0]
        pn = _norm(pred)

        def col(x):
            if x is None:
                return [float("nan")] * B
            if torch.is_tensor(x):
                x = x.flatten().float()
                return (x.expand(B) if x.numel() == 1 else x).tolist()
            return [float(x)] * B

        cols = {
            "pred_norm": col(pn),
            "diff_norm": col(None if diff is None else _norm(diff)),
            "filt_norm": col(None if filtered is None else _norm(filtered)),
            "change": col(change),
            "cos_prev": col(None if diff is None or self.prev_diff is None else _cos(diff, self.prev_diff)),
            "cos_pred": col(None if diff is None else _cos(diff, pred)),
            "scale": col(scale if torch.is_tensor(scale) else float(scale)),
            "alpha": col(alpha),
        }
        for j in range(B):
            row = {"gen": self._gen, "j": j, "k": self.k, "t": t}
            row.update({c: v[j] for c, v in cols.items()})
            self._trace_rows.append(row)
