"""Part B (temporal variant) CPU tests:  python -m pytest -q tests/test_temporal.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import torch

from higs import HiGSGuidance, build_guidance

TS = [round(0.95 - 0.05 * k, 4) for k in range(13)]  # uniform dt = 0.05 like SDXL 20 steps
PAPER = dict(w_higs=1.75, t_min=0.4, t_max=1.0, eta=1.0, ema_alpha=0.5, dct_threshold=0.05)


def _traj(B=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    base = torch.randn(B, 4, 16, 16, generator=g)
    return [base + 0.3 * k * torch.randn(B, 4, 16, 16, generator=g) for k in range(len(TS))]


def _run(guid, preds, ts=TS):
    guid.reset()
    return [guid.step(p, t) for p, t in zip(preds, ts)]


def _temporal(**kw):
    return build_guidance({"enabled": True, "type": "temporal", **PAPER, **kw})


def test_all_off_is_bit_identical_to_baseline():
    preds = _traj()
    ref = _run(HiGSGuidance(**PAPER), preds)
    out = _run(_temporal(), preds)
    for a, b in zip(ref, out):
        assert torch.equal(a, b)


def test_stepinv_matches_baseline_at_reference_dt():
    preds = _traj()
    ref = _run(HiGSGuidance(**PAPER), preds)
    out = _run(_temporal(alpha_mode="stepinv", dt_ref=0.05), preds)
    for a, b in zip(ref, out):
        assert torch.allclose(a, b, atol=1e-5)


def test_bias_correction_on_constant_input_gives_zero_diff():
    x = torch.randn(2, 4, 16, 16)
    g = _temporal(bias_correct=True, dct_threshold=-1)
    outs = _run(g, [x] * 5)
    assert all(o.abs().max() < 1e-5 for o in outs)
    # the paper's uncorrected EMA gives a non-zero push along x
    outs0 = _run(_temporal(dct_threshold=-1), [x] * 5)
    assert outs0[1].abs().max() > 0.1


def test_norm_beta_one_equalises_magnitude():
    preds = _traj(B=4)
    g = _temporal(norm_beta=1.0, norm_ref=10.0, dct_threshold=-1)
    outs = _run(g, preds)
    n = outs[3].flatten(1).norm(dim=1)
    assert torch.allclose(n, n[0].expand_as(n), rtol=1e-4)


def test_cos_gate_and_change_alpha_run():
    preds = _traj()
    g = _temporal(cos_gamma=0.5, factor_min=0.5, factor_max=1.5, alpha_mode="change", change_ref=0.3, kappa=1.0)
    outs = _run(g, preds)
    assert all(torch.isfinite(o).all() for o in outs)
    assert torch.is_tensor(g.history.ema_alpha) and g.history.ema_alpha.shape == (3, 1, 1, 1)
    g.reset()
    assert g.history.ema_alpha == PAPER["ema_alpha"]


def test_trace_rows(tmp_path):
    p = tmp_path / "trace.csv"
    g = _temporal(trace=str(p))
    _run(g, _traj(B=2))
    _run(g, _traj(B=2, seed=1))
    g._flush()
    df = pd.read_csv(p)
    assert len(df) == 2 * 2 * len(TS) and set(df.gen) == {0, 1}
