"""YAML config loading, dot-access and hashing."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import yaml


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path) as f:
        data = yaml.safe_load(f)
    return data or {}


def config_hash(cfg: dict[str, Any] | str | Path) -> str:
    """Deterministic sha256 of a config dict or YAML file contents."""
    if isinstance(cfg, (str, Path)):
        with open(cfg, "rb") as f:
            return "sha256:" + hashlib.sha256(f.read()).hexdigest()
    canon = json.dumps(cfg, sort_keys=True, default=str).encode()
    return "sha256:" + hashlib.sha256(canon).hexdigest()


def deep_get(cfg: dict[str, Any], dotted: str, default: Any = None) -> Any:
    node: Any = cfg
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            return default
        node = node[part]
    return node
