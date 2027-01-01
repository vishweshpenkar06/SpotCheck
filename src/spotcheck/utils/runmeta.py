"""Metadata attached to every result JSON: git commit, config hash, run id, seed."""

from __future__ import annotations

import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import config_hash
from .logging import now_iso


def git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=Path(__file__).resolve().parents[3],
            stderr=subprocess.DEVNULL,
        )
        return out.decode().strip()
    except Exception:
        return "unknown"


def run_id(experiment: str, model: str, dataset: str, split: str, seed: int) -> str:
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    return f"{experiment}_{model}_{dataset}_{split}_seed{seed}_{ts}"


def build_metadata(
    experiment: str,
    model: str,
    dataset: str,
    split: str,
    seed: int,
    cfg: dict[str, Any] | str | Path,
    split_hash: str = "",
    command: str = "",
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "run_id": run_id(experiment, model, dataset, split, seed),
        "experiment": experiment,
        "model": model,
        "dataset": dataset,
        "split": split,
        "split_hash": split_hash,
        "seed": seed,
        "config_hash": config_hash(cfg) if cfg is not None else "",
        "commit": git_commit(),
        "timestamp": now_iso(),
        "command": command,
        **(extra or {}),
    }
