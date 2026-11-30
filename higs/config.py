"""Tiny YAML config system.

* ``base: other.yaml`` inherits (recursively, relative to the file) and deep-merges.
* CLI overrides with dotted keys:  ``--set sampling.steps=10 higs.w_higs=2.0``
  (values parsed as YAML, so ``true``, ``1e-2``, ``[1,2]`` work).
* ``{...}`` placeholders in ``name`` / ``output.dir`` are filled from the config,
  e.g. ``name: sdxl_s{sampling.steps}_cfg{sampling.cfg}``.
"""
from __future__ import annotations

import copy
import re
from pathlib import Path

import yaml


def deep_merge(a: dict, b: dict) -> dict:
    out = copy.deepcopy(a)
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_yaml(path: str | Path) -> dict:
    path = Path(path)
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    base = cfg.pop("base", None)
    if base:
        cfg = deep_merge(load_yaml(path.parent / base), cfg)
    return cfg


def get_dotted(cfg: dict, key: str):
    cur = cfg
    for part in key.split("."):
        cur = cur[part]
    return cur


def set_dotted(cfg: dict, key: str, value):
    parts = key.split(".")
    cur = cfg
    for p in parts[:-1]:
        cur = cur.setdefault(p, {})
    cur[parts[-1]] = value


def apply_overrides(cfg: dict, overrides: list[str] | None) -> dict:
    cfg = copy.deepcopy(cfg)
    for ov in overrides or []:
        if "=" not in ov:
            raise ValueError(f"override must be key=value, got {ov!r}")
        k, v = ov.split("=", 1)
        set_dotted(cfg, k.strip(), yaml.safe_load(v))
    return cfg


_PLACEHOLDER = re.compile(r"\{([a-zA-Z0-9_.]+)\}")


def _fill(s: str, cfg: dict) -> str:
    return _PLACEHOLDER.sub(lambda m: str(get_dotted(cfg, m.group(1))), s)


def resolve(cfg: dict) -> dict:
    cfg = copy.deepcopy(cfg)
    if isinstance(cfg.get("name"), str):
        cfg["name"] = _fill(cfg["name"], cfg)
    out = cfg.setdefault("output", {})
    out["dir"] = _fill(out.get("dir", "outputs/{name}"), cfg)
    return cfg


def load_config(path: str | Path, overrides: list[str] | None = None) -> dict:
    return resolve(apply_overrides(load_yaml(path), overrides))


def dump_config(cfg: dict, path: str | Path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
