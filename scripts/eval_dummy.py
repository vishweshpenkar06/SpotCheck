#!/usr/bin/env python3
"""End-to-end harness check with a deterministic dummy embedder (validates result schema at G1)."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from spotcheck.data import dataset as D  # noqa: E402
from spotcheck.data import splits as S  # noqa: E402
from spotcheck.eval import harness as H  # noqa: E402
from spotcheck.utils.results import write_result  # noqa: E402
from spotcheck.utils.runmeta import build_metadata  # noqa: E402


def dummy_embed(row_ids: list[str], dim: int = 32) -> np.ndarray:
    out = []
    for rid in row_ids:
        h = hashlib.sha256(rid.encode()).digest()
        v = np.frombuffer((h * (dim // len(h) + 1))[:dim], dtype=np.uint8).astype(np.float32) / 255.0
        out.append(v - 0.5)
    return H.l2_normalize(np.stack(out))


def main() -> None:
    ds, seed = "D2", 42
    sdf = D.load_dataset(ds, seed)
    g = sdf[sdf["split"] == "train"].reset_index(drop=True)
    q = sdf[sdf["split"].isin(D.VAL_SPLITS)].reset_index(drop=True)
    ge = dummy_embed(g["row_id"].tolist())
    qe = dummy_embed(q["row_id"].tolist())
    preds = H.score_queries(
        qe,
        q[["row_id", "image_id", "identity", "is_unknown", "viewpoint"]],
        ge,
        g[["row_id", "image_id", "identity"]],
    )
    metrics = H.compute_metrics(preds)
    meta = build_metadata(
        "dummy",
        "DUMMY",
        ds,
        "val",
        seed,
        ROOT / "configs/eval.yaml",
        split_hash=S.split_hash(S.load_split(ds, seed)),
        command="python scripts/eval_dummy.py",
    )
    write_result(
        ROOT / "results/metrics/dummy_harness_val.json",
        {
            "meta": meta,
            "metrics": metrics,
            "note": "dummy random-hash embedder — plumbing check only, NOT a result",
        },
    )
    print(
        "dummy harness OK: top1 =", metrics["closed"]["top1"], "auroc =", metrics["open"]["top1_sim"]["auroc"]
    )


if __name__ == "__main__":
    main()
