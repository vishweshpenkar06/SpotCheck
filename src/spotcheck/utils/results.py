"""Result JSON writing + metadata validation (schema frozen at G1/G2)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

REQUIRED_META = [
    "run_id",
    "experiment",
    "model",
    "dataset",
    "split",
    "split_hash",
    "seed",
    "config_hash",
    "commit",
    "timestamp",
    "command",
]


def validate_meta(meta: dict[str, Any]) -> list[str]:
    errors = []
    for k in REQUIRED_META:
        if k not in meta or meta[k] in (None, ""):
            errors.append(f"missing meta.{k}")
    return errors


def write_result(path: str | Path, payload: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    errors = validate_meta(payload.get("meta", {}))
    if errors:
        raise ValueError(f"invalid result metadata for {path}: {errors}")
    payload = {"schema_version": 1, **payload}
    path.write_text(json.dumps(payload, indent=2, default=str))
