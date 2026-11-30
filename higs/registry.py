"""Select HiGS variants from the config with ``higs.type``.

    # higs/variants/temporal_adaptive.py   (B)
    from higs import HiGSGuidance
    from higs.registry import register

    @register("temporal_adaptive")
    class TemporalAdaptiveHiGS(HiGSGuidance):
        def weight_at(self, t, diff, current_pred):
            beta = self.extra.get("beta", 1.0)       # extra keys from the config
            ...

    # configs/sdxl_temporal.yaml
    base: sdxl_higs.yaml
    higs:
      type: temporal_adaptive
      beta: 0.5

Every module in ``higs/variants/`` (except names starting with ``_``) is imported
automatically, so a new file is all that is needed: no edits to shared scripts.
"""
from __future__ import annotations

import importlib
import pkgutil

from .guidance import HiGSGuidance

REGISTRY: dict[str, type] = {"baseline": HiGSGuidance}
_loaded = False


def register(name: str):
    def deco(cls):
        if name in REGISTRY and REGISTRY[name] is not cls:
            raise ValueError(f"HiGS variant {name!r} registered twice")
        REGISTRY[name] = cls
        return cls

    return deco


def _load_variants():
    global _loaded
    if _loaded:
        return
    from . import variants

    for m in pkgutil.iter_modules(variants.__path__):
        if not m.name.startswith("_"):
            importlib.import_module(f"{variants.__name__}.{m.name}")
    _loaded = True


def build_guidance(hcfg: dict | None):
    """``higs`` config section -> guidance object, or None when disabled."""
    hcfg = dict(hcfg or {})
    if not hcfg.pop("enabled", False):
        return None
    kind = hcfg.pop("type", "baseline")
    _load_variants()
    if kind not in REGISTRY:
        raise KeyError(f"unknown higs.type {kind!r}; available: {sorted(REGISTRY)}")
    return REGISTRY[kind](**hcfg)
