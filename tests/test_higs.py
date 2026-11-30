"""CPU unit tests:  python -m pytest -q tests"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest
import torch

from higs import HiGSConfig, HiGSGuidance, apply_high_freq_dct_mask, project
from higs.config import apply_overrides, resolve
from higs.dct import dct2, idct2


def test_dct_matches_scipy():
    from scipy.fft import dctn

    x = torch.randn(2, 4, 16, 24, dtype=torch.float64)
    ref = dctn(x.numpy(), type=2, norm="ortho", axes=(-2, -1))
    assert np.allclose(dct2(x).numpy(), ref, atol=1e-10)
    assert torch.allclose(idct2(dct2(x)), x, atol=1e-10)


def test_project_decomposition():
    a, b = torch.randn(3, 4, 8, 8), torch.randn(3, 4, 8, 8)
    par, orth = project(a, b)
    assert torch.allclose(par + orth, a, atol=1e-5)
    assert (orth * b).sum(dim=[1, 2, 3]).abs().max() < 1e-3


def test_dct_mask_removes_dc():
    x = torch.ones(1, 1, 32, 32)  # pure DC
    y = apply_high_freq_dct_mask(x, threshold=0.05, sharpness=50)
    assert y.abs().max() < 0.1 * x.abs().max()


def test_first_step_is_zero_and_schedule():
    g = HiGSGuidance(HiGSConfig(w_higs=2.0, t_min=0.4, t_max=1.0))
    x = torch.randn(1, 4, 16, 16)
    assert torch.count_nonzero(g.step(x, 0.99)) == 0
    assert torch.count_nonzero(g.step(x + 1, 0.9)) > 0
    assert torch.count_nonzero(g.step(x, 0.3)) == 0  # t <= t_min -> off


def test_ema_matches_paper_formula():
    """EMA after k adds == sum_i alpha (1-alpha)^(k-1-i) D_i  (Eq. 5, zero init)."""
    a = 0.5
    g = HiGSGuidance(HiGSConfig(ema_alpha=a))
    ds = [torch.randn(1, 4, 8, 8) for _ in range(5)]
    for d in ds:
        g.history.add(d)
    k = len(ds)
    ref = sum(a * (1 - a) ** (k - 1 - i) * ds[i] for i in range(k))
    assert torch.allclose(g.history.ema, ref, atol=1e-6)


def test_config_overrides_and_placeholders():
    cfg = {"name": "x_s{sampling.steps}", "sampling": {"steps": 20}, "output": {}}
    cfg = resolve(apply_overrides(cfg, ["sampling.steps=10", "higs.w_higs=2"]))
    assert cfg["name"] == "x_s10" and cfg["output"]["dir"] == "outputs/x_s10"
    assert cfg["higs"]["w_higs"] == 2


def test_registry_build_and_extra_kwargs():
    from higs import REGISTRY, build_guidance, register

    assert build_guidance({"enabled": False, "w_higs": 1.0}) is None
    g = build_guidance({"enabled": True, "w_higs": 2.0, "eta": 0.5})
    assert type(g) is HiGSGuidance and g.cfg.w_higs == 2.0 and g.cfg.eta == 0.5

    @register("_test_variant")
    class V(HiGSGuidance):
        pass

    try:
        v = build_guidance({"enabled": True, "type": "_test_variant", "w_higs": 1.5, "beta": 0.3})
        assert isinstance(v, V) and v.cfg.w_higs == 1.5 and v.extra == {"beta": 0.3}
        with pytest.raises(KeyError):
            build_guidance({"enabled": True, "type": "does_not_exist"})
    finally:
        REGISTRY.pop("_test_variant")


def test_env_info_is_yaml_dumpable(tmp_path):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from generate import env_info

    from higs.config import dump_config

    dump_config({"env": env_info()}, tmp_path / "c.yaml")  # used to raise RepresenterError


def test_paired_bootstrap():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from compare import paired_stats

    rng = np.random.default_rng(0)
    a = rng.normal(0.25, 0.02, 400)
    st = paired_stats(a, a + 0.01)
    assert abs(st["diff"] - 0.01) < 1e-9 and st["win"] == 1.0
    st = paired_stats(a, a)
    assert st["win"] == 0.5 and st["diff_lo"] <= 0 <= st["diff_hi"]


@pytest.mark.parametrize("kind", ["euler", "flow"])
def test_scheduler_wrapper(kind):
    """w_higs=0 -> identical to plain scheduler; w>0 -> x0 shifted by exactly the HiGS term."""
    from diffusers import EulerDiscreteScheduler, FlowMatchEulerDiscreteScheduler

    from pipelines import disable_higs, enable_higs

    class P:  # minimal stand-in for a pipeline
        pass

    def make():
        s = EulerDiscreteScheduler() if kind == "euler" else FlowMatchEulerDiscreteScheduler()
        s.set_timesteps(10)
        return s

    torch.manual_seed(0)
    z0 = torch.randn(1, 4, 16, 16)
    outs = [torch.randn(1, 4, 16, 16) for _ in range(10)]

    def roll(pipe_or_s):
        s = pipe_or_s.scheduler if isinstance(pipe_or_s, P) else pipe_or_s
        s.set_timesteps(10)
        z = z0.clone()
        for t, o in zip(s.timesteps, outs):
            z = s.step(o, t, z).prev_sample
        return z

    ref = roll(make())

    p = P()
    p.scheduler = make()
    enable_higs(p, HiGSGuidance(HiGSConfig(w_higs=0.0)))
    assert torch.allclose(roll(p), ref, atol=1e-5)
    disable_higs(p)
    assert torch.allclose(roll(p), ref, atol=1e-5)

    enable_higs(p, HiGSGuidance(HiGSConfig(w_higs=2.0)))
    z = roll(p)
    assert not torch.allclose(z, ref, atol=1e-3)
    assert len(p.scheduler.higs_stats) > 0
