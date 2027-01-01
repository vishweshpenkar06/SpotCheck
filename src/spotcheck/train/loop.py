"""M3 fine-tuning loop: MegaDescriptor-T backbone + ArcFace head, OOM-safe, laptop-friendly."""

from __future__ import annotations

import hashlib
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from ..data import dataset as D
from ..data import splits as S
from ..eval import harness as H
from ..eval import metrics as M
from ..models.base import l2_normalize
from ..utils.config import config_hash, load_yaml
from ..utils.logging import JsonlLogger, get_logger
from ..utils.results import write_result
from ..utils.runmeta import build_metadata, git_commit
from ..utils.seed import set_seed
from .augment import make_augment
from .losses import ArcFaceHead
from .sampler import PKSampler

log = get_logger("spotcheck.train")

ROOT = Path(__file__).resolve().parents[3]
CKPT_DIR = ROOT / "checkpoints"
LOG_DIR = ROOT / "results/logs"
MET_DIR = ROOT / "results/metrics"


def _hash_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _build_model(backbone_name: str, num_classes: int, margin: float, scale: float, device: str):
    import timm

    backbone = timm.create_model(backbone_name, pretrained=True, num_classes=0)
    with torch.no_grad():
        dim = int(backbone(torch.zeros(1, 3, 224, 224)).shape[1])
    head = ArcFaceHead(dim, num_classes, margin=margin, scale=scale)
    model = nn.ModuleDict({"backbone": backbone, "head": head}).to(device)
    return model, dim


@torch.no_grad()
def embed_model(model: nn.Module, rows: pd.DataFrame, device: str, batch_size: int = 64) -> np.ndarray:
    """Embed rows with the training model backbone (eval transform: resize 224, norm 0.5)."""
    model.eval()
    from torchvision import transforms as T

    tf = T.Compose([T.Resize((224, 224)), T.ToTensor(), T.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])
    paths = [D.crop_path(r, 256) for _, r in rows.iterrows()]
    embs = []
    for i in range(0, len(paths), batch_size):
        imgs = []
        from PIL import Image

        for p in paths[i : i + batch_size]:
            with Image.open(p) as im:
                imgs.append(tf(im.convert("RGB")))
        x = torch.stack(imgs).to(device)
        with torch.autocast(
            device_type=device.split(":")[0], enabled=device.startswith("cuda"), dtype=torch.float16
        ):
            f = model["backbone"](x)
        embs.append(f.float().cpu().numpy())
    return l2_normalize(np.concatenate(embs, axis=0)) if embs else np.zeros((0, 1), dtype=np.float32)


def _evaluate(model: nn.Module, gallery: pd.DataFrame, val: pd.DataFrame, device: str) -> dict[str, Any]:
    ge = embed_model(model, gallery, device)
    qe = embed_model(model, val, device)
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
    }


def train(
    config_path: str | Path,
    epochs_override: int | None = None,
    seed_override: int | None = None,
    max_minutes: float | None = None,
) -> dict[str, Any]:
    cfg = load_yaml(config_path)
    aug_kind = cfg.get("augmentation", "degrade_aug")
    seed = int(seed_override if seed_override is not None else cfg.get("seed", 42))
    split_seed = int(cfg.get("split_seed", 42))
    epochs = int(epochs_override if epochs_override is not None else cfg.get("epochs", 30))
    patience = int(cfg.get("patience", 6))
    P, K = int(cfg.get("batch_P", 8)), int(cfg.get("batch_K", 3))
    grad_accum = int(cfg.get("grad_accum", 2))
    int(cfg.get("image_size", 224))
    amp = bool(cfg.get("amp", True))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    set_seed(seed)
    torch.backends.cudnn.benchmark = True

    sdf = D.load_dataset("D1", split_seed)
    train_rows = sdf[sdf["split"] == "train"].reset_index(drop=True)
    val_rows = sdf[sdf["split"] == "val_known"].reset_index(drop=True)
    gallery_rows = train_rows
    assert (train_rows["split"] == "train").all(), "split guard: training rows must be train partition only"
    identities = sorted(train_rows["identity"].astype(str).unique())
    id_to_idx = {k: i for i, k in enumerate(identities)}
    labels = [id_to_idx[x] for x in train_rows["identity"].astype(str)]
    sampler = PKSampler(labels, P=P, K=K, seed=seed)

    loss_cfg = cfg.get("loss", {})
    model, dim = _build_model(
        cfg.get("backbone", "hf-hub:BVRA/MegaDescriptor-T-224"),
        len(identities),
        float(loss_cfg.get("margin", 0.3)),
        float(loss_cfg.get("scale", 30.0)),
        device,
    )
    opt_cfg = cfg.get("optimizer", {})
    backbone_params = list(model["backbone"].parameters())
    head_params = list(model["head"].parameters())
    opt = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": float(opt_cfg.get("lr_backbone", 1e-5))},
            {"params": head_params, "lr": float(opt_cfg.get("lr_head", 1e-3))},
        ],
        weight_decay=float(opt_cfg.get("weight_decay", 0.05)),
    )
    base_lrs = [g["lr"] for g in opt.param_groups]
    scaler = torch.amp.GradScaler("cuda", enabled=amp and device == "cuda")
    base_augment = make_augment("no_aug", seed=seed)

    def _load_batch(indices: list[int]):
        from PIL import Image

        xs = []
        for ix in indices:
            p = D.crop_path(train_rows.iloc[ix], 256)
            with Image.open(p) as im:
                im = im.convert("RGB")
                if aug_kind == "degrade_aug":
                    im = _degrade_augment(im)
                xs.append(base_augment(im))
        return torch.stack(xs)

    # shared degradation RNG closure
    _rng = np.random.default_rng(seed + 777)

    def _degrade_augment(im):
        from ..degrade import apply_degrade
        from .augment import DEGRADE_TRAIN_TRANSFORMS

        if _rng.random() < 0.7:
            n = int(_rng.integers(1, 3))
            for t in _rng.choice(DEGRADE_TRAIN_TRANSFORMS, size=n, replace=False):
                im = apply_degrade(
                    im, str(t), int(_rng.integers(1, 5)), seed=int(_rng.integers(0, 2**31 - 1))
                )
        return im

    run_tag = f"{aug_kind}_seed{seed}"
    jl = JsonlLogger(LOG_DIR / f"m3_{run_tag}.jsonl")
    oom_log = LOG_DIR / "oom_events.log"
    ckpt_path = CKPT_DIR / f"m3_{run_tag}.pt"
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    best_metric = -1.0
    best_epoch = 0
    best_val: dict[str, Any] = {}
    bad_epochs = 0
    peak_vram_mb = 0.0
    t_start = time.time()
    log.info(
        "train %s: %d rows, %d identities, epochs=%d, P=%d K=%d accum=%d, dim=%d, device=%s",
        run_tag,
        len(train_rows),
        len(identities),
        epochs,
        P,
        K,
        grad_accum,
        dim,
        device,
    )

    for epoch in range(1, epochs + 1):
        t_ep = time.time()
        model.train()
        sampler.P, sampler.K = P, K
        opt.zero_grad(set_to_none=True)
        ep_losses = []
        n_batches = 0
        for step, batch in enumerate(sampler):
            try:
                x = _load_batch(batch).to(device, non_blocking=True)
                y = torch.tensor([labels[i] for i in batch], dtype=torch.long, device=device)
                with torch.autocast(
                    device_type=device.split(":")[0], enabled=amp and device == "cuda", dtype=torch.float16
                ):
                    f = model["backbone"](x)
                    loss = model["head"].loss(f, y) / grad_accum
                scaler.scale(loss).backward()
                ep_losses.append(float(loss.detach().cpu()) * grad_accum)
                n_batches += 1
                if (step + 1) % grad_accum == 0:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(list(model.parameters()), 1.0)
                    scaler.step(opt)
                    scaler.update()
                    opt.zero_grad(set_to_none=True)
                    # cosine with linear warmup per step
                    warmup = int(cfg.get("scheduler", {}).get("warmup_epochs", 2)) * len(sampler)
                    gstep = (epoch - 1) * len(sampler) + step + 1
                    total = epochs * len(sampler)
                    if gstep <= warmup and warmup > 0:
                        mul = gstep / warmup
                    else:
                        prog = min(1.0, max(0.0, (gstep - warmup) / max(1, total - warmup)))
                        mul = 0.5 * (1.0 + math.cos(math.pi * prog))
                    for g, base in zip(opt.param_groups, base_lrs, strict=False):
                        g["lr"] = base * mul
                if device == "cuda":
                    peak_vram_mb = max(peak_vram_mb, torch.cuda.max_memory_allocated() / 1e6)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                P = max(2, P // 2) if K <= 2 else P
                K = max(1, K - 1) if K > 1 else K
                with open(oom_log, "a") as f:
                    f.write(f"{run_tag} epoch{epoch} step{step}: OOM -> P={P} K={K}\n")
                opt.zero_grad(set_to_none=True)
                continue
        val = _evaluate(model, gallery_rows, val_rows, device)
        ep_sec = time.time() - t_ep
        rec = {
            "epoch": epoch,
            "loss": float(np.mean(ep_losses)) if ep_losses else None,
            "lr_backbone": opt.param_groups[0]["lr"],
            "lr_head": opt.param_groups[1]["lr"],
            "seconds": round(ep_sec, 1),
            "peak_vram_mb": round(peak_vram_mb, 1),
            "P": P,
            "K": K,
            **val,
        }
        jl.log(rec)
        log.info(
            "epoch %d/%d loss=%.4f top1=%.3f auroc=%.3f (%.1fs)",
            epoch,
            epochs,
            rec["loss"] or 0,
            val["top1"] or 0,
            val["open_auroc_top1"] or 0,
            ep_sec,
        )
        if val["top1"] is not None and val["top1"] > best_metric:
            best_metric = val["top1"]
            best_epoch = epoch
            best_val = val
            bad_epochs = 0
            torch.save(
                {
                    "backbone": model["backbone"].state_dict(),
                    "head": model["head"].state_dict(),
                    "config": cfg,
                    "identities": identities,
                    "epoch": epoch,
                    "val": val,
                    "seed": seed,
                    "augmentation": aug_kind,
                },
                ckpt_path,
            )
        else:
            bad_epochs += 1
        if max_minutes is not None and (time.time() - t_start) / 60.0 >= max_minutes:
            log.info("time budget reached (%.1f min) — stopping at epoch %d", max_minutes, epoch)
            break
        if bad_epochs >= patience:
            log.info("early stopping at epoch %d (best epoch %d)", epoch, best_epoch)
            break

    total_sec = time.time() - t_start
    meta = build_metadata(
        "M3",
        "M3",
        "D1",
        "val",
        seed,
        config_path,
        split_hash=S.split_hash(S.load_split("D1", split_seed)),
        command=f"python scripts/train.py --config {config_path}",
        extra={
            "contaminated": True,
            "augmentation": aug_kind,
            "epochs_run": epoch,
            "epochs_configured": epochs,
            "split_seed": split_seed,
            "val_rows": int(len(val_rows)),
        },
    )
    manifest = {
        "checkpoint": str(ckpt_path.relative_to(ROOT)),
        "checkpoint_sha256": _hash_file(ckpt_path) if ckpt_path.exists() else None,
        "epoch": best_epoch,
        "val_best": best_val,
        "val_last": val,
        "epochs_run": epoch,
        "seconds_total": round(total_sec, 1),
        "peak_vram_mb": round(peak_vram_mb, 1),
        "n_train_rows": int(len(train_rows)),
        "n_train_ids": int(len(identities)),
        "config_hash": config_hash(config_path),
        "commit": git_commit(),
        "augmentation": aug_kind,
        "seed": seed,
    }
    write_result(MET_DIR / f"m3_{run_tag}_best.json", {"meta": meta, "metrics": manifest})
    return manifest
