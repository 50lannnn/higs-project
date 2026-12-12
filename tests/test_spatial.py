"""Part C unit tests (CPU):  python -m pytest -q tests/test_spatial.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
import torch

from higs import HiGSConfig, HiGSGuidance, build_guidance
from higs.spatial import SpatialConfig, SpatialHistory, SpatialMask, gaussian_blur

TYPES = ["uniform", "delta_boost", "delta_suppress", "consistency"]


def _spatial(mask_type, **kw):
    return build_guidance({"enabled": True, "type": "spatial", "mask_type": mask_type, **kw})


def test_unknown_key_rejected():
    with pytest.raises(KeyError):
        _spatial("uniform", blur_sigmaa=2.0)
    with pytest.raises(ValueError):
        _spatial("nope")


def test_blur_keeps_constant():
    x = torch.full((2, 1, 32, 32), 3.0)
    assert torch.allclose(gaussian_blur(x, 3.0), x, atol=1e-5)


@pytest.mark.parametrize("kind", ["euler", "flow"])
def test_uniform_identical_to_baseline(kind):
    """Spec: mask_type=uniform must reproduce A's baseline exactly (max diff < 1e-4)."""
    from diffusers import EulerDiscreteScheduler, FlowMatchEulerDiscreteScheduler

    from pipelines import enable_higs

    class P:
        pass

    torch.manual_seed(0)
    z0 = torch.randn(2, 4, 32, 32)
    outs = [torch.randn(2, 4, 32, 32) for _ in range(20)]

    def roll(guidance):
        p = P()
        p.scheduler = EulerDiscreteScheduler() if kind == "euler" else FlowMatchEulerDiscreteScheduler()
        enable_higs(p, guidance)
        s = p.scheduler
        s.set_timesteps(20)
        z = z0.clone()
        for t, o in zip(s.timesteps, outs):
            z = s.step(o, t, z).prev_sample
        return z, s.higs_stats

    ref, _ = roll(HiGSGuidance(HiGSConfig()))
    got, stats = roll(_spatial("uniform"))
    assert (got - ref).abs().max() < 1e-4
    assert torch.equal(got, ref)  # in fact bit-identical
    assert any("mask_mean" in s for s in stats)

    for mt in TYPES[1:]:  # the others must actually change something
        z, _ = roll(_spatial(mt))
        assert (z - ref).abs().max() > 1e-4, mt


@pytest.mark.parametrize("mt", TYPES[1:])
def test_mask_mean_one_and_clamped(mt):
    torch.manual_seed(1)
    m = SpatialMask({"mask_type": mt, "blur_sigma": 1.0, "m_min": 0.25, "m_max": 3.0})
    h = SpatialHistory(3)
    for _ in range(3):
        d = torch.randn(2, 4, 32, 32) * torch.linspace(0.1, 2, 32).view(1, 1, 1, -1)
        h.push(d)
    mask = m.compute(d, h, 0.8, {})
    assert mask.shape == (2, 1, 32, 32)
    assert mask.min() >= 0.25 - 1e-6 and mask.max() <= 3.0 + 1e-6
    assert torch.allclose(mask.mean(dim=(1, 2, 3)), torch.ones(2), atol=0.02)


def test_boost_vs_suppress_direction():
    d = torch.randn(1, 4, 32, 32)
    d[..., 16:] *= 5  # right half changes a lot
    boost = SpatialMask({"mask_type": "delta_boost", "blur_sigma": 1.0}).compute(d)
    supp = SpatialMask({"mask_type": "delta_suppress", "blur_sigma": 1.0}).compute(d)
    assert boost[..., 20:].mean() > boost[..., :12].mean()
    assert supp[..., 20:].mean() < supp[..., :12].mean()


def test_consistency_direction():
    torch.manual_seed(2)
    base = torch.randn(1, 4, 32, 32)
    h = SpatialHistory(3)
    for k in range(3):
        d = base.clone()
        d[..., 16:] *= (-1) ** k  # right half flips sign every step (oscillates)
        h.push(d)
    m = SpatialMask({"mask_type": "consistency", "blur_sigma": 1.0}).compute(d, h)
    assert m[..., :12].mean() > 1.5 and m[..., 20:].mean() < 0.5
    # not enough history -> uniform
    h2 = SpatialHistory(3)
    h2.push(d)
    assert torch.equal(SpatialMask({"mask_type": "consistency"}).compute(d, h2), torch.ones(1, 1, 32, 32))


def test_energy_normalisation():
    d = torch.randn(1, 4, 32, 32)
    d[..., 16:] *= 5
    m = SpatialMask({"mask_type": "delta_boost", "normalize": "energy", "blur_sigma": 1.0}).compute(d)
    assert abs(float((m * d).norm() / d.norm()) - 1) < 0.02


def test_xattn_without_maps_is_uniform():
    m = SpatialMask({"mask_type": "xattn"}).compute(torch.randn(1, 4, 16, 16), None, 0.9, {})
    assert torch.equal(m, torch.ones(1, 1, 16, 16))
    a = torch.zeros(1, 1, 8, 8)
    a[..., :4, :] = 1  # attention on the top half
    m = SpatialMask({"mask_type": "xattn", "blur_sigma": 0.5}).compute(torch.randn(1, 4, 16, 16), None, 0.9, {"xattn": a})
    assert m[..., :6, :].mean() > m[..., 10:, :].mean()


def test_noun_tokens():
    tr = pytest.importorskip("transformers")
    pytest.importorskip("nltk")
    try:
        tok = tr.CLIPTokenizer.from_pretrained("stabilityai/stable-diffusion-xl-base-1.0", subfolder="tokenizer",
                                               local_files_only=True)
    except Exception:
        pytest.skip("SDXL tokenizer not cached")
    from higs.spatial_xattn import noun_token_indices

    idx, words, spans = noun_token_indices(tok, "a photo of a cat sitting on a wooden table")
    assert "cat" in words and "table" in words and "sitting" not in words
    ids = tok("a photo of a cat sitting on a wooden table").input_ids
    assert tok.convert_ids_to_tokens(ids[idx[words.index("cat")]]) == "cat</w>"
