"""Common embedder helpers: L2 normalisation, embedding cache I/O."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd


def l2_normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    n = np.linalg.norm(x, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return x / n


def save_embeddings(path: str | Path, row_ids: Sequence[str], embs: np.ndarray) -> None:
    """Persist embeddings keyed by row_id (parquet: row_id + one column per dimension is slow for
    wide data; store as list<float32> column)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    embs = np.asarray(embs, dtype=np.float32)
    df = pd.DataFrame({"row_id": list(row_ids), "dim": [embs.shape[1]] * len(row_ids)})
    df["emb"] = [e for e in embs]
    df.to_parquet(path, index=False)


def load_embeddings(path: str | Path) -> tuple[list[str], np.ndarray]:
    df = pd.read_parquet(path)
    row_ids = df["row_id"].tolist()
    embs = np.stack([np.asarray(e, dtype=np.float32) for e in df["emb"]], axis=0)
    return row_ids, embs
