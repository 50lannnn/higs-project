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
    from partC_fdg_run import STAGE1, STAGE3, parse_method

    m = parse_method("higs")
    assert m.pop("cfg") == 2.5 and m.pop("higs") == {"w_higs": 1.75, "eta": 1.0} and not any(m.values())
    assert parse_method("higs2.75e0")["higs"] == {"w_higs": 2.75, "eta": 0.0}
    assert parse_method("fdg2.5-7.5+higs")["fdg"] == (2.5, 7.5)
    assert parse_method("cfg5+higs")["cfg"] == 5.0
    assert parse_method("fdg7.5c5-5+higs")["fdg"] == (7.5, 5.0, 5.0)
    assert parse_method("cfg5+higs+turn-x")["space"] == (-1.0, True)
    assert parse_method("cfg5+higs+turn")["fdg"] == (5.0, 5.0)
    assert parse_method("higs+rc0.15")["rc"] == (0.15, 0.15)
    assert parse_method("higs2.75+m1")["higs"]["type"] == "temporal"
    for name in STAGE1 + STAGE3:
        parse_method(name)
    with pytest.raises(ValueError):
        parse_method("higss")


def test_time_factor_averages_one():
    from higs.fdg import time_factor

    for kind in ("early", "late", "mid"):
        f = [time_factor(kind, k) for k in range(20)]
        assert sum(f) / 20 == pytest.approx(1.0)
    assert time_factor("early", 0) > time_factor("early", 19)


def test_turn_map_mean_one_and_places():
    from higs.fdg import turn_map

    a = torch.ones(1, 4, 32, 32)
    b = a.clone()
    b[..., :16, :] *= torch.tensor([1.0, -1.0, 1.0, 1.0]).view(1, 4, 1, 1)  # the top half turned
    for sign, top_higher in ((1.0, True), (-1.0, False)):
        m = turn_map(a, b, sign, False)
        assert m.mean() == pytest.approx(1.0, abs=1e-5)
        assert (m[..., :8, :].mean() > m[..., -8:, :].mean()) == top_higher
        assert torch.equal(turn_map(a, b, sign, True), m.flip(-1, -2))


def test_colour_scale_only_touches_colour_channels():
    from higs.fdg import fdg_push

    d = torch.randn(1, 4, 32, 32)
    p, q = fdg_push(d, 5.0, 2.5), fdg_push(d, 5.0, 2.5, 2.5)
    assert torch.equal(p[:, [0, 3]], q[:, [0, 3]])
    assert torch.allclose(q[:, [1, 2]], 2.5 * d[:, [1, 2]], atol=1e-5)


def test_tweak_higs_parts_split_and_rc():
    from higs import HiGSConfig, HiGSGuidance
    from higs.fdg import tweak_higs

    probe = SimpleNamespace(delta=torch.randn(2, 4, 32, 32))
    D = [torch.randn(2, 4, 32, 32) for _ in range(3)]

    def run(**kw):
        g = tweak_higs(HiGSGuidance(HiGSConfig()), probe, **kw)
        return [g.step(x, t) for x, t in zip(D, (0.95, 0.9, 0.6))][-1]

    full, perp, par = run(), run(part="perp"), run(part="par")
    assert torch.allclose(perp + par, full, atol=1e-4)
    assert (perp * probe.delta).flatten(1).sum(1).abs().max() < 1e-2 * probe.delta.flatten(1).norm(dim=1).max()
    assert torch.allclose(run(rc=(0.05, 0.05)), full, atol=1e-5)
    assert not torch.allclose(run(rc=(0.05, 0.3)), full, atol=1e-3)
    lc = run(colour=0.0)
    assert lc[:, [1, 2]].abs().max() == 0 and torch.equal(lc[:, [0, 3]], full[:, [0, 3]])


def test_hook_cfg_equals_pipeline_cfg():
    """Our hook computing plain CFG gives the pipeline's own CFG."""
    pipe, seen = _pipe()
    p = GuidanceProbe(pipe)
    eps = torch.randn(2, 4, 16, 16)
    _cfg_step(pipe, eps, 5.0)
    p.configure((5.0, 5.0))
    _cfg_step(pipe, eps, 5.0)
    assert torch.allclose(seen[0], seen[1], atol=1e-5)
