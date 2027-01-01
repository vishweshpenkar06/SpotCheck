#!/usr/bin/env python3
"""E10 (validation) — GT-crop vs detector-crop vs full-frame comparisons + deployed D2 detector-crop calibration."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from spotcheck.data import dataset as D  # noqa: E402
from spotcheck.data import splits as S  # noqa: E402
from spotcheck.detect.infer import Detector  # noqa: E402
from spotcheck.eval import calibration as cal  # noqa: E402
from spotcheck.eval import harness as H  # noqa: E402
from spotcheck.eval import metrics as M  # noqa: E402
from spotcheck.models.base import load_embeddings  # noqa: E402
from spotcheck.models.frozen import FrozenEmbedder  # noqa: E402
from spotcheck.utils.config import load_yaml  # noqa: E402
from spotcheck.utils.logging import get_logger, now_iso  # noqa: E402
from spotcheck.utils.results import write_result  # noqa: E402
from spotcheck.utils.runmeta import build_metadata  # noqa: E402

log = get_logger("spotcheck.e10")
EMB = ROOT / "data/interim/embeddings"
PRED = ROOT / "data/interim/preds"
MET = ROOT / "results/metrics"
CROP = {"M1": 256, "M2": 512, "M3": 256}


def crop_with_margin(img: Image.Image, bbox_xywh: list[float], margin: float = 0.10) -> Image.Image:
    x, y, w, h = [float(v) for v in bbox_xywh]
    W, H = img.size
    x0 = max(0, int(x - margin * w))
    y0 = max(0, int(y - margin * h))
    x1 = min(W, int(x + w + margin * w))
    y1 = min(H, int(y + h + margin * h))
    if x1 <= x0 or y1 <= y0:
        return img
    return img.crop((x0, y0, x1, y1))


def embedder_for(model: str):
    if model in ("M1", "M2"):
        return FrozenEmbedder(model)
    if model == "M3":
        import glob

        cks = sorted(glob.glob(str(ROOT / "checkpoints/m3_degrade_aug_seed42.pt")))
        if not cks:
            return None
        from spotcheck.pipeline import TimmEmbedder

        return TimmEmbedder("M3", checkpoint=cks[0])
    return None


def gallery_embs(model: str, dataset: str):
    size = CROP[model]
    if model in ("M1", "M2"):
        row_ids, embs = load_embeddings(EMB / f"{model}_{dataset}_crops{size}.parquet")
    else:
        import glob

        cks = sorted(glob.glob(str(EMB / f"M3_*_{dataset}_crops256.parquet")))
        if not cks:
            return None, None
        row_ids, embs = load_embeddings(cks[0])
    return {r: i for i, r in enumerate(row_ids)}, embs


def embed_chunks(emb_model, imgs, bs: int = 32) -> np.ndarray:
    out = []
    for i in range(0, len(imgs), bs):
        out.append(emb_model.embed_images(imgs[i : i + bs]))
    return np.concatenate(out, axis=0)


def metrics_summary(preds: pd.DataFrame) -> dict:
    c = M.closed_set_metrics(preds)
    o = M.open_set_metrics(preds, "top1_sim")
    return {
        "top1": c["top1"],
        "top5": c["top5"],
        "balanced_top1": c["balanced_top1"],
        "auroc_top1": o["auroc"],
        "fpr95": o["fpr_at_95tpr"],
        "n_queries": int(len(preds)),
        "n_known": int((~preds["is_unknown"]).sum()),
        "n_unknown": int(preds["is_unknown"].sum()),
    }


def run_condition(
    model: str, dataset: str, condition: str, det: Detector, seed: int = 42
) -> tuple[pd.DataFrame | None, dict]:
    """condition: gt_crop | detector_crop | full_frame"""
    emb_model = embedder_for(model)
    if emb_model is None:
        return None, {"error": "embedder unavailable"}
    order, embs = gallery_embs(model, dataset)
    if order is None:
        return None, {"error": "gallery embeddings unavailable"}
    sdf = D.load_dataset(dataset, seed)
    g = sdf[sdf["split"] == "train"].reset_index(drop=True)
    q = sdf[sdf["split"].isin(D.VAL_SPLITS)].reset_index(drop=True)
    ge = embs[[order[r] for r in g["row_id"]]]
    size = CROP[model]
    imgs = []
    keep_idx = []
    n_miss = 0
    for i, r in q.iterrows():
        if condition == "gt_crop":
            with Image.open(D.crop_path(r, 256)) as im:
                imgs.append(im.convert("RGB").resize((size, size), Image.Resampling.BICUBIC))
            keep_idx.append(i)
        elif condition == "full_frame":
            with Image.open(ROOT / r["path"]) as im:
                imgs.append(im.convert("RGB").resize((size, size), Image.Resampling.BICUBIC))
            keep_idx.append(i)
        else:
            with Image.open(ROOT / r["path"]) as im:
                pil = im.convert("RGB")
            dets = det.detect(np.asarray(pil))
            if not dets:
                n_miss += 1
                continue
            best = max(dets, key=lambda d: d["conf"])
            crop = crop_with_margin(pil, best["bbox"]).resize((size, size), Image.Resampling.BICUBIC)
            imgs.append(crop)
            keep_idx.append(i)
    if not imgs:
        return None, {"error": "no queries", "detector_misses": n_miss, "n_queries": int(len(q))}
    e = embed_chunks(emb_model, imgs, 32)
    qq = q.loc[keep_idx].reset_index(drop=True)
    preds = H.score_queries(
        e,
        qq[["row_id", "image_id", "identity", "is_unknown", "viewpoint"]],
        ge,
        g[["row_id", "image_id", "identity"]],
    )
    s = metrics_summary(preds)
    s["detector_misses"] = int(n_miss)
    s["detector_rate"] = float((len(q) - n_miss) / max(1, len(q)))
    s["n_val_queries_all"] = int(len(q))
    if n_miss:
        known_total = int((~q["is_unknown"]).sum())
        hits = (s["top1"] or 0.0) * int((~preds["is_unknown"]).sum())
        s["top1_penalised_all_queries"] = float(hits / max(1, known_total))
    return preds, s


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["M1", "M2"])
    ap.add_argument("--datasets", nargs="+", default=["D1", "D2"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--deploy-model", default="M1")
    ap.add_argument("--weights", default=None)
    ap.add_argument("--write-deploy-calibration", action="store_true")
    args = ap.parse_args()
    cfg = load_yaml(ROOT / "configs/eval.yaml")
    w = args.weights or "checkpoints/detector_best.pt"
    det = Detector(weights=w, conf=0.25)
    out: dict = {"generated_at": now_iso(), "detector": w, "conditions": {}}
    t0 = time.time()

    for model in args.models:
        for ds in args.datasets:
            conds = ["detector_crop"] if ds == "D2" else ["detector_crop", "full_frame"]
            for cond in conds:
                p_saved = PRED / f"E10_{model}_{ds}_{cond}_val_seed{args.seed}.parquet"
                if p_saved.exists():
                    preds = pd.read_parquet(p_saved)
                    s = metrics_summary(preds)
                    q_all = len(D.load_dataset(ds, args.seed).query("split in ['val_known','u_val']"))
                    s["detector_misses"] = int(max(0, q_all - len(preds)))
                    s["detector_rate"] = float(len(preds) / max(1, q_all))
                    s["n_val_queries_all"] = int(q_all)
                    out["conditions"][f"{model}_{ds}_{cond}"] = s
                    log.info(
                        "E10 %s %s %s (resumed from saved preds) -> %s",
                        model,
                        ds,
                        cond,
                        {
                            k: (round(v, 3) if isinstance(v, float) else v)
                            for k, v in s.items()
                            if k in ("top1", "auroc_top1", "detector_rate")
                        },
                    )
                    continue
                log.info("E10 %s %s %s", model, ds, cond)
                preds, s = run_condition(model, ds, cond, det, args.seed)
                out["conditions"][f"{model}_{ds}_{cond}"] = s
                if preds is not None:
                    H.save_preds(preds, p_saved)
                log.info(
                    "  -> %s",
                    {
                        k: (round(v, 3) if isinstance(v, float) else v)
                        for k, v in s.items()
                        if k in ("top1", "auroc_top1", "detector_rate", "n_queries")
                    },
                )
            # add GT-crop (existing E2/M3 preds) summary for D1 reference
            if ds == "D1":
                p_gt = PRED / f"E2_{model}_{ds}_val_seed{args.seed}.parquet"
                if not p_gt.exists():
                    p_gt = PRED / f"M3_{model}_{ds}_val_seed{args.seed}.parquet"
                if p_gt.exists():
                    out["conditions"][f"{model}_{ds}_gt_crop"] = metrics_summary(pd.read_parquet(p_gt))
    # reference existing full-frame preds for D2
    for model in args.models:
        p = PRED / f"E2_{model}_D2_val_seed{args.seed}.parquet"
        if p.exists():
            out["conditions"][f"{model}_D2_full_frame"] = metrics_summary(pd.read_parquet(p))
    meta = build_metadata(
        "E10",
        "ALL",
        "D1+D2",
        "val",
        args.seed,
        ROOT / "configs/eval.yaml",
        split_hash=S.split_hash(S.load_split("D1", args.seed)),
        command=" ".join(sys.argv),
    )
    write_result(MET / "E10_crop_comparison_val.json", {"meta": meta, "summary": out})

    # deploy calibration on D2 detector-crop predictions for chosen embedder
    if args.write_deploy_calibration:
        if args.deploy_model == "auto":
            ranked = []
            for m in args.models:
                t1 = out["conditions"].get(f"{m}_D2_detector_crop", {}).get("top1")
                if t1 is not None:
                    ranked.append((float(t1), m))
            if not ranked:
                raise SystemExit("no D2 detector-crop conditions available for auto deploy selection")
            ranked.sort(reverse=True)
            args.deploy_model = ranked[0][1]
            out["deploy_selection"] = {
                "rule": "highest D2 val detector-crop closed top-1 (clean)",
                "ranking": [{"model": m, "top1": t} for t, m in ranked],
                "chosen": args.deploy_model,
            }
        preds_path = PRED / f"E10_{args.deploy_model}_D2_detector_crop_val_seed{args.seed}.parquet"
        if preds_path.exists():
            preds = pd.read_parquet(preds_path)
            cand_scores = [list(x) for x in preds["cand_scores"]]
            is_unknown = preds["is_unknown"].astype(bool).to_numpy()
            y_known = (~is_unknown).astype(float)
            correct = (
                (~is_unknown)
                & (preds["top1"].astype(str).to_numpy() == preds["identity"].astype(str).to_numpy())
            ).astype(float)
            tk = cal.fit_temperature_known(cand_scores, y_known)
            tidx = np.array(
                [
                    list(c).index(str(i)) if str(i) in list(c) else -1
                    for c, i in zip(
                        preds.loc[~is_unknown, "cand_ids"], preds.loc[~is_unknown, "identity"], strict=False
                    )
                ]
            )
            tc = cal.fit_temperature_correct([cand_scores[i] for i in np.where(~is_unknown)[0]], tidx)
            conf = cal.apply_temperature_known(cand_scores, tk["T"])
            thr = M.threshold_for_target_precision(
                conf, correct, is_unknown, float(cfg.get("threshold_rule", {}).get("value", 0.90))
            )
            dep = {
                "model": args.deploy_model,
                "dataset": "D2",
                "condition": "detector_crop",
                "signal": "top1_sim",
                "method": "temperature",
                "T_known": tk["T"],
                "T_correct": tc["T"],
                "isotonic_known": None,
                "isotonic_correct": None,
                "tau": thr["tau"],
                "target_precision": float(cfg.get("threshold_rule", {}).get("value", 0.90)),
                "threshold_rule": thr,
                "disclaimer": "Research prototype. Assists expert review. Not for enforcement decisions.",
            }
            (ROOT / "configs/calibration.json").write_text(json.dumps(dep, indent=2))
            cands_path = ROOT / "configs/calibration_candidates.json"
            cands = json.loads(cands_path.read_text())
            cands["candidates"][f"{args.deploy_model}_D2det"] = dep
            cands_path.write_text(json.dumps(cands, indent=2))
            import re

            pipe = ROOT / "configs/pipeline.yaml"
            if pipe.exists():
                txt = pipe.read_text()
                txt = re.sub(r"^embedder:.*$", f"embedder: {args.deploy_model}", txt, flags=re.M)
                ck = "checkpoints/m3_degrade_aug_seed42.pt" if args.deploy_model == "M3" else "null"
                txt = re.sub(r"^checkpoint:.*$", f"checkpoint: {ck}", txt, flags=re.M)
                pipe.write_text(txt)
            out["deploy_calibration"] = dep
            write_result(MET / "E10_crop_comparison_val.json", {"meta": meta, "summary": out})
            log.info(
                "deploy calibration written for %s D2 detector-crop: tau=%s target_met=%s precision=%s coverage=%s",
                args.deploy_model,
                thr["tau"],
                thr.get("target_met"),
                thr.get("precision"),
                thr.get("coverage"),
            )
    print(json.dumps(out["conditions"], indent=1, default=str)[:4000])
    print(f"E10 done in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
