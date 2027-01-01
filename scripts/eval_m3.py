#!/usr/bin/env python3
"""Evaluate a fine-tuned M3 checkpoint on validation (D1 crops or D2 full frames) and cache train+val embeddings."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from spotcheck.data import dataset as D  # noqa: E402
from spotcheck.data import splits as S  # noqa: E402
from spotcheck.eval import harness as H  # noqa: E402
from spotcheck.eval import metrics as M  # noqa: E402
from spotcheck.models.base import save_embeddings  # noqa: E402
from spotcheck.pipeline import TimmEmbedder  # noqa: E402
from spotcheck.utils.logging import get_logger  # noqa: E402
from spotcheck.utils.results import write_result  # noqa: E402
from spotcheck.utils.runmeta import build_metadata  # noqa: E402

log = get_logger("spotcheck.eval_m3")
EMB = ROOT / "data/interim/embeddings"
PRED = ROOT / "data/interim/preds"


def embed_rows(emb: TimmEmbedder, rows: pd.DataFrame, chunk: int = 64) -> np.ndarray:
    from PIL import Image

    out = []
    paths = [D.crop_path(r, 256) for _, r in rows.iterrows()]
    for i in range(0, len(paths), chunk):
        imgs = []
        for p in paths[i : i + chunk]:
            with Image.open(p) as im:
                imgs.append(im.convert("RGB").copy())
        out.append(emb.embed_images(imgs))
    return np.concatenate(out, axis=0) if out else np.zeros((0, emb.dim), dtype=np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--aug", default="degrade_aug")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--datasets", nargs="+", default=["D1", "D2"])
    ap.add_argument("--split-seed", type=int, default=42)
    args = ap.parse_args()
    ckpt = Path(args.checkpoint)
    if not ckpt.is_absolute():
        ckpt = ROOT / ckpt
    emb_model = TimmEmbedder("M3", checkpoint=ckpt)
    for ds in args.datasets:
        sdf = D.load_dataset(ds, args.split_seed)
        trainval = sdf[sdf["split"].isin(["train", "val_known", "u_val"])].reset_index(drop=True)
        cache = EMB / f"M3_{args.aug}_seed{args.seed}_{ds}_crops256.parquet"
        log.info("embedding %s train+val rows: %d", ds, len(trainval))
        embs = embed_rows(emb_model, trainval)
        save_embeddings(cache, trainval["row_id"].tolist(), embs)
        order = {r: i for i, r in enumerate(trainval["row_id"])}
        g = trainval[trainval["split"] == "train"].reset_index(drop=True)
        q = trainval[trainval["split"].isin(D.VAL_SPLITS)].reset_index(drop=True)
        ge = embs[[order[r] for r in g["row_id"]]]
        qe = embs[[order[r] for r in q["row_id"]]]
        preds = H.score_queries(
            qe,
            q[["row_id", "image_id", "identity", "is_unknown", "viewpoint"]],
            ge,
            g[["row_id", "image_id", "identity"]],
        )
        H.save_preds(preds, PRED / f"M3_M3_{ds}_val_seed{args.seed}.parquet")
        closed = M.closed_set_metrics(preds)
        op = M.open_set_metrics(preds, "top1_sim")
        meta = build_metadata(
            "E4",
            "M3",
            ds,
            "val",
            args.seed,
            ROOT / "configs/eval.yaml",
            split_hash=S.split_hash(S.load_split(ds, args.split_seed)),
            command=" ".join(sys.argv),
            extra={
                "contaminated": ds == "D1",
                "augmentation": args.aug,
                "checkpoint": str(ckpt.relative_to(ROOT)),
            },
        )
        write_result(
            ROOT / f"results/metrics/M3_{args.aug}_seed{args.seed}_{ds}_val.json",
            {
                "meta": meta,
                "metrics": {"closed": closed, "open": {"top1_sim": op}},
                "meta_details": {"split": "val", "n": int(len(q))},
            },
        )
        log.info(
            "M3 (%s) %s val top1=%.3f auroc=%.3f (contaminated=%s)",
            args.aug,
            ds,
            closed["top1"] or 0,
            op["auroc"] or 0,
            ds == "D1",
        )


if __name__ == "__main__":
    main()
