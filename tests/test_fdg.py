"""FDG unit tests (CPU):  python -m pytest -q tests/test_fdg.py"""
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import pytest
import torch

from higs.fdg import GuidanceProbe, fdg_combine, low_band


def test_low_band_keeps_constant_and_removes_detail():
    x = torch.full((1, 4, 32, 32), 2.0)
    assert torch.allclose(low_band(x), x, atol=1e-5)
    i = torch.arange(32)
    checker = ((-1.0) ** (i[:, None] + i[None])).expand(1, 4, 32, 32)
    assert low_band(checker).abs()[..., 4:-4, 4:-4].max() < 1e-5


def test_equal_scales_is_cfg():
    u, d = torch.randn(2, 4, 32, 32), torch.randn(2, 4, 32, 32)
    assert torch.equal(fdg_combine(u, d, 2.5, 2.5), u + 2.5 * d)
    # the split itself must also sum back to CFG
    assert torch.allclose(fdg_combine(u, d, 2.5, 2.5 + 1e-6), u + 2.5 * d, atol=1e-4)


class _Unet(torch.nn.Module):
    def forward(self, x):
        return (x,)


def _pipe():
    seen = []
    sch = SimpleNamespace(step=lambda eps, *a, **k: seen.append(eps))
    return SimpleNamespace(unet=_Unet(), scheduler=sch), seen


def _cfg_step(pipe, eps, g):  # what diffusers' SDXL pipeline does
    u, c = pipe.unet(eps)[0].chunk(2)
    pipe.scheduler.step(u + g * (c - u), 0, None)


def test_probe_passthrough_reports_cfg_scale():
    pipe, seen = _pipe()
    p = GuidanceProbe(pipe)
    eps = torch.randn(4, 4, 16, 16)
    _cfg_step(pipe, eps, 3.0)
    assert torch.equal(seen[0], eps[:2] + 3.0 * (eps[2:] - eps[:2]))
    assert torch.allclose(torch.tensor(p.pop()), torch.full((2,), 3.0), atol=1e-3)
    assert p.w_eff == []


@pytest.mark.parametrize("g", [2.5, 9.0])
def test_probe_fdg_result_independent_of_pipeline_scale(g):
    pipe, seen = _pipe()
    p = GuidanceProbe(pipe)
    p.set_fdg((2.5, 8.0))
    eps = torch.randn(2, 4, 16, 16)
    _cfg_step(pipe, eps, g)
    assert torch.equal(seen[0], fdg_combine(eps[:1], eps[1:] - eps[:1], 2.5, 8.0))
    assert 2.5 < p.pop()[0] < 8.0


def test_higs_wraps_the_recorder():
    """The probe must see the prediction after HiGS, and disable_higs must leave it installed."""
    from diffusers import EulerDiscreteScheduler

    from higs import HiGSConfig, HiGSGuidance
    from pipelines import disable_higs, enable_higs

    sch = EulerDiscreteScheduler(prediction_type="epsilon")
    pipe = SimpleNamespace(unet=_Unet(), scheduler=sch)
    p = GuidanceProbe(pipe)

    def generate():
        torch.manual_seed(0)
        sch.set_timesteps(20)
        z = torch.randn(1, 4, 32, 32) * sch.init_noise_sigma
        for t in sch.timesteps:
            u, c = pipe.unet(torch.randn(2, 4, 32, 32))[0].chunk(2)
            z = sch.step(u + 2.5 * (c - u), t, z, return_dict=False)[0]
        return p.pop()[0]

    assert generate() == pytest.approx(2.5, abs=1e-3)
    enable_higs(pipe, HiGSGuidance(HiGSConfig()))
    assert abs(generate() - 2.5) > 1e-3
    disable_higs(pipe)
    assert generate() == pytest.approx(2.5, abs=1e-3)


def test_method_names():
    from partC_fdg_run import STAGE1, parse_method

    assert parse_method("higs") == {"cfg": 2.5, "fdg": None, "higs": {"w_higs": 1.75, "eta": 1.0}}
    assert parse_method("higs2.75e0")["higs"] == {"w_higs": 2.75, "eta": 0.0}
    assert parse_method("fdg2.5-7.5+higs")["fdg"] == (2.5, 7.5)
    assert parse_method("cfg5+higs")["cfg"] == 5.0
    for name in STAGE1:
        parse_method(name)
    with pytest.raises(ValueError):
        parse_method("higss")
