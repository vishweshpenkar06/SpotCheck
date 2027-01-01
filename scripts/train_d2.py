#!/usr/bin/env python3
"""E13 — Train M3D2 on the clean Hugging Face dataset LeopardID102 (D2) train split only.

Protocol: train on D2 split `train` (50 identities, 265 rows at split seed 42); select checkpoint on D2 validation
(`val_known` + `u_val`: closed top-1 tie broken by open AUROC); test is touched only by the allowlisted
`scripts/final_eval_d2trained.py` (ledgered). No D2 test rows are read here.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from spotcheck.data import dataset as D  # noqa: E402
from spotcheck.data import splits as S  # noqa: E402
from spotcheck.eval import harness as H  # noqa: E402
from spotcheck.eval import metrics as M  # noqa: E402
from spotcheck.models.base import l2_normalize  # noqa: E402
from spotcheck.train.losses import ArcFaceHead  # noqa: E402
from spotcheck.train.sampler import PKSampler  # noqa: E402
from spotcheck.utils.logging import JsonlLogger, get_logger  # noqa: E402
from spotcheck.utils.results import write_result  # noqa: E402
from spotcheck.utils.runmeta import build_metadata, git_commit  # noqa: E402
from spotcheck.utils.seed import set_seed  # noqa: E402

log = get_logger("spotcheck.train_d2")
CKPT = ROOT / "checkpoints/m3d2_seed42.pt"


def _hash_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


@torch.no_grad()
def embed_backbone(backbone, rows: pd.DataFrame, device: str, batch_size: int = 32) -> np.ndarray:
    from PIL import Image
    from torchvision import transforms as T

    tf = T.Compose([T.Resize((224, 224)), T.ToTensor(), T.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])
    backbone.eval()
    paths = [D.crop_path(r, 256) for _, r in rows.iterrows()]
    out = []
    for i in range(0, len(paths), batch_size):
        xs = []
        for p in paths[i : i + batch_size]:
            with Image.open(p) as im:
                xs.append(tf(im.convert("RGB")))
        x = torch.stack(xs).to(device)
        with torch.autocast(device_type="cuda", enabled=device == "cuda", dtype=torch.float16):
            f = backbone(x)
        out.append(f.float().cpu().numpy())
    return l2_normalize(np.concatenate(out, axis=0))


def evaluate(backbone, gallery: pd.DataFrame, val: pd.DataFrame, device: str) -> dict:
    ge = embed_backbone(backbone, gallery, device)
    qe = embed_backbone(backbone, val, device)
    preds = H.score_queries(
        qe,
        val[["row_id", "image_id", "identity", "is_unknown", "viewpoint"]],
        ge,
        gallery[["row_id", "image_id", "identity"]],
    )
    closed = M.closed_set_metrics(preds)
    op = M.open_set_metrics(preds, "top1_sim")
    return {
        "top1": closed["top1"],
        "top5": closed["top5"],
        "balanced_top1": closed["balanced_top1"],
        "open_auroc_top1": op["auroc"],
        "n_val": int(len(val)),
        "n_val_known": int((~val["is_unknown"]).sum()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--split-seed", type=int, default=42)
    ap.add_argument("--P", type=int, default=8)
    ap.add_argument("--K", type=int, default=3)
    ap.add_argument("--grad-accum", type=int, default=2)
    args = ap.parse_args()
    set_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    device = "cuda" if torch.cuda.is_available() else "cpu"
    import timm
    from torchvision import transforms as T

    sdf = D.load_dataset("D2", args.split_seed)
    train_rows = sdf[sdf["split"] == "train"].reset_index(drop=True)
    val_rows = sdf[sdf["split"].isin(D.VAL_SPLITS)].reset_index(drop=True)
    assert (train_rows["split"] == "train").all()
    identities = sorted(train_rows["identity"].astype(str).unique())
    id_to_idx = {k: i for i, k in enumerate(identities)}
    labels = [id_to_idx[x] for x in train_rows["identity"].astype(str)]
    log.info(
        "M3D2 train=%d rows / %d ids; val=%d rows (%d known, %d unknown)",
        len(train_rows),
        len(identities),
        len(val_rows),
        int((~val_rows["is_unknown"]).sum()),
        int(val_rows["is_unknown"].sum()),
    )

    backbone = timm.create_model("hf-hub:BVRA/MegaDescriptor-T-224", pretrained=True, num_classes=0).to(
        device
    )
    with torch.no_grad():
        dim = int(backbone(torch.zeros(1, 3, 224, 224, device=device)).shape[1])
    head = ArcFaceHead(dim, len(identities), margin=0.3, scale=30.0).to(device)
    params = [
        {"params": list(backbone.parameters()), "lr": 1e-5},
        {"params": list(head.parameters()), "lr": 1e-3},
    ]
    opt = torch.optim.AdamW(params, weight_decay=0.05)
    base_lrs = [g["lr"] for g in opt.param_groups]
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
    aug = T.Compose(
        [
            T.RandomResizedCrop(224, scale=(0.8, 1.0)),
            T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02),
            T.RandomRotation(degrees=7),
            T.ToTensor(),
            T.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ]
    )
    sampler = PKSampler(labels, P=args.P, K=args.K, seed=args.seed)
    jl = JsonlLogger(ROOT / f"results/logs/m3d2_seed{args.seed}.jsonl")
    best_key = (-1.0, -1.0)
    best_epoch = 0
    best_val: dict = {}
    bad = 0
    t0 = time.time()
    last: dict = {}
    P, K = args.P, args.K
    for epoch in range(1, args.epochs + 1):
        t_ep = time.time()
        backbone.train()
        head.train()
        sampler.P, sampler.K = P, K
        opt.zero_grad(set_to_none=True)
        losses = []
        for step, batch in enumerate(sampler):
            try:
                from PIL import Image

                xs = []
                for ix in batch:
                    with Image.open(D.crop_path(train_rows.iloc[ix], 256)) as im:
                        xs.append(aug(im.convert("RGB")))
                x = torch.stack(xs).to(device)
                y = torch.tensor([labels[i] for i in batch], dtype=torch.long, device=device)
                with torch.autocast(device_type="cuda", enabled=device == "cuda", dtype=torch.float16):
                    f = backbone(x)
                    loss = head.loss(f, y) / args.grad_accum
                scaler.scale(loss).backward()
                losses.append(float(loss.detach().cpu()) * args.grad_accum)
                if (step + 1) % args.grad_accum == 0:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(list(backbone.parameters()) + list(head.parameters()), 1.0)
                    scaler.step(opt)
                    scaler.update()
                    opt.zero_grad(set_to_none=True)
                    warmup = 2 * len(sampler)
                    gstep = (epoch - 1) * len(sampler) + step + 1
                    total = args.epochs * len(sampler)
                    if gstep <= warmup:
                        mul = gstep / warmup
                    else:
                        prog = min(1.0, max(0.0, (gstep - warmup) / max(1, total - warmup)))
                        mul = 0.5 * (1 + math.cos(math.pi * prog))
                    for g, b in zip(opt.param_groups, base_lrs, strict=False):
                        g["lr"] = b * mul
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                P = max(2, P // 2)
                K = max(1, K - 1)
                opt.zero_grad(set_to_none=True)
                continue
        val = evaluate(backbone, train_rows, val_rows, device)
        last = val
        rec = {
            "epoch": epoch,
            "loss": float(np.mean(losses)) if losses else None,
            "seconds": round(time.time() - t_ep, 1),
            **val,
        }
        jl.log(rec)
        log.info(
            "epoch %d/%d loss=%.3f top1=%.3f top5=%.3f auroc=%.3f (%.1fs)",
            epoch,
            args.epochs,
            rec["loss"] or 0,
            val["top1"] or 0,
            val["top5"] or 0,
            val["open_auroc_top1"] or 0,
            rec["seconds"],
        )
        key = (val["top1"] or -1.0, val["open_auroc_top1"] or -1.0)
        if key > best_key:
            best_key = key
            best_epoch = epoch
            best_val = val
            bad = 0
            CKPT.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "backbone": backbone.state_dict(),
                    "head": head.state_dict(),
                    "identities": identities,
                    "epoch": epoch,
                    "val": val,
                    "seed": args.seed,
                    "dataset": "D2",
                },
                CKPT,
            )
        else:
            bad += 1
        if bad >= args.patience:
            log.info("early stop at epoch %d (best %d)", epoch, best_epoch)
            break
    total_sec = time.time() - t0
    # ---- val predictions + metrics with the best checkpoint (via the M3 loader for consistency)
    from spotcheck.pipeline import TimmEmbedder

    emb = TimmEmbedder("M3", checkpoint=CKPT, device=device)
    from PIL import Image

    def embed_rows(rows: pd.DataFrame) -> np.ndarray:
        imgs = []
        for _, r in rows.iterrows():
            with Image.open(D.crop_path(r, 256)) as im:
                imgs.append(im.convert("RGB").copy())
        out = []
        for i in range(0, len(imgs), 32):
            out.append(emb.embed_images(imgs[i : i + 32]))
        return np.concatenate(out, axis=0)

    ge = embed_rows(train_rows)
    qe = embed_rows(val_rows)
    preds = H.score_queries(
        qe,
        val_rows[["row_id", "image_id", "identity", "is_unknown", "viewpoint"]],
        ge,
        train_rows[["row_id", "image_id", "identity"]],
    )
    H.save_preds(preds, ROOT / "data/interim/preds/M3_M3D2_D2_val_seed42.parquet")
    closed = M.closed_set_metrics(preds)
    op = M.open_set_metrics(preds, "top1_sim")
    split_hash = S.split_hash(S.load_split("D2", args.split_seed))
    meta = build_metadata(
        "E13",
        "M3D2",
        "D2",
        "val",
        args.seed,
        ROOT / "configs/train/base.yaml",
        split_hash=split_hash,
        command=" ".join(sys.argv),
        extra={
            "contaminated": False,
            "label": "clean (trained on LeopardID102 HF train split only)",
            "dataset_source": "HuggingFace WildCAT-Datasets/LeopardID102",
            "epochs_run": epoch,
            "epochs_configured": args.epochs,
            "best_epoch": best_epoch,
        },
    )
    manifest = {
        "checkpoint": str(CKPT.relative_to(ROOT)),
        "checkpoint_sha256": _hash_file(CKPT),
        "epoch": best_epoch,
        "epochs_run": epoch,
        "val_best": best_val,
        "val_last": last,
        "seconds_total": round(total_sec, 1),
        "n_train_rows": int(len(train_rows)),
        "n_train_ids": int(len(identities)),
        "dataset": "D2 LeopardID102 (HF WildCAT-Datasets/LeopardID102)",
        "commit": git_commit(),
        "seed": args.seed,
    }
    write_result(
        ROOT / f"results/metrics/m3d2_seed{args.seed}_best.json", {"meta": meta, "metrics": manifest}
    )
    write_result(
        ROOT / "results/metrics/M3_M3D2_D2_val.json",
        {
            "meta": meta,
            "metrics": {"closed": closed, "open": {"top1_sim": op}},
            "meta_details": {
                "n_train_rows": int(len(train_rows)),
                "n_train_ids": int(len(identities)),
                "n_val": int(len(val_rows)),
            },
        },
    )
    log.info(
        "M3D2 best epoch %d: val top1=%.3f top5=%.3f auroc=%.3f | seconds=%.0f",
        best_epoch,
        closed["top1"] or 0,
        closed["top5"] or 0,
        op["auroc"] or 0,
        total_sec,
    )


if __name__ == "__main__":
    main()
