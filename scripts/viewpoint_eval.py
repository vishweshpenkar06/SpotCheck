#!/usr/bin/env python3
"""Viewpoint handling evaluations (D1 val, validation only).

(a) oracle gallery restriction: for left/right val queries restrict gallery to same-flank images; other -> unrestricted.
(b) small 3-class classifier (left/right/other) trained on D1 train crops — only if --train-classifier.
(c) predicted-viewpoint policy (restrict when confident) using (b); report all.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from spotcheck.data import dataset as D  # noqa: E402
from spotcheck.data import splits as S  # noqa: E402
from spotcheck.eval import harness as H  # noqa: E402
from spotcheck.eval import metrics as M  # noqa: E402
from spotcheck.models.base import load_embeddings  # noqa: E402
from spotcheck.utils.results import write_result  # noqa: E402
from spotcheck.utils.runmeta import build_metadata  # noqa: E402

MET = ROOT / "results/metrics"
EMB = ROOT / "data/interim/embeddings"


def flank(v) -> str:
    return v if v in ("left", "right") else "other"


def restricted_metrics(model: str, seed: int = 42, restrict_col: str | None = None) -> dict:
    """If restrict_col is None → oracle GT viewpoint; else use predicted column (already in preds df)."""
    row_ids, embs = load_embeddings(EMB / f"{model}_D1_crops{256 if model == 'M1' else 512}.parquet")
    order = {r: i for i, r in enumerate(row_ids)}
    sdf = D.load_dataset("D1", seed)
    g = sdf[sdf["split"] == "train"].reset_index(drop=True)
    q = sdf[sdf["split"].isin(D.VAL_SPLITS)].reset_index(drop=True)
    ge = embs[[order[r] for r in g["row_id"]]]
    qe = embs[[order[r] for r in q["row_id"]]]
    from spotcheck.models.base import l2_normalize

    Q = l2_normalize(qe)
    G = l2_normalize(ge)
    g_ids = g["identity"].astype(str).to_numpy()
    g_flank = g["viewpoint"].map(flank).to_numpy()
    uniq = np.array(sorted(set(g_ids.tolist())), dtype=object)
    col = {k: i for i, k in enumerate(uniq)}
    gcols = np.array([col[x] for x in g_ids])
    sim = Q @ G.T
    # mask rows not allowed by restriction
    if restrict_col is None:
        q_flank = q["viewpoint"].map(flank).to_numpy()
    else:
        q_flank = q[restrict_col].astype(str).to_numpy()
    rows = []
    for i in range(len(q)):
        allowed = np.ones(len(g), dtype=bool)
        if q_flank[i] in ("left", "right"):
            allowed = g_flank == q_flank[i]
        s = sim[i].copy()
        s[~allowed] = -np.inf
        row = s[g["image_id"].to_numpy() != q["image_id"].iloc[i]]
        cols = gcols[g["image_id"].to_numpy() != q["image_id"].iloc[i]]
        agg = np.full(len(uniq), -np.inf)
        np.maximum.at(agg, cols, row)
        if np.all(np.isneginf(agg)):
            agg = np.full(len(uniq), -1.0)  # no allowed gallery: fallback
        order_idx = sorted(range(len(uniq)), key=lambda k: (-agg[k], uniq[k]))
        cand_ids = [str(uniq[k]) for k in order_idx]
        cand_scores = [float(agg[k]) for k in order_idx]
        rows.append(
            {
                "row_id": q["row_id"].iloc[i],
                "image_id": q["image_id"].iloc[i],
                "identity": str(q["identity"].iloc[i]),
                "is_unknown": bool(q["is_unknown"].iloc[i]),
                "viewpoint": q["viewpoint"].iloc[i],
                "top1": cand_ids[0],
                "top1_sim": cand_scores[0],
                "top2": cand_ids[1],
                "top2_sim": cand_scores[1],
                "margin": cand_scores[0] - cand_scores[1],
                "top5": cand_ids[:5],
                "cand_ids": cand_ids,
                "cand_scores": cand_scores,
                "softmax_1": float(H.cal.max_softmax(cand_scores, 1.0)),
            }
        )
    preds = pd.DataFrame(rows)
    return preds


def summarize(preds: pd.DataFrame, name: str) -> dict:
    c = M.closed_set_metrics(preds)
    o = M.open_set_metrics(preds, "top1_sim")
    vp = M.per_viewpoint_metrics(preds[~preds["is_unknown"]])
    return {
        "name": name,
        "top1": c["top1"],
        "top5": c["top5"],
        "balanced_top1": c["balanced_top1"],
        "auroc": o["auroc"],
        "per_viewpoint": vp,
    }


def train_classifier(seed: int = 42, epochs: int = 6) -> dict:
    """Small 3-class viewpoint classifier (left/right/other) on D1 train crops (timm mobilenetv3, 224)."""
    import timm
    import torch
    import torch.nn as nn
    from PIL import Image
    from torchvision import transforms as T

    device = "cuda" if torch.cuda.is_available() else "cpu"
    sdf = D.load_dataset("D1", seed)
    tr = sdf[sdf["split"] == "train"].reset_index(drop=True)
    va = sdf[sdf["split"] == "val_known"].reset_index(drop=True)

    def lab(v):
        return {"left": 0, "right": 1}.get(v, 2)

    tf_tr = T.Compose(
        [
            T.RandomResizedCrop(224, scale=(0.8, 1.0)),
            T.ColorJitter(0.2, 0.2, 0.2),
            T.RandomRotation(7),
            T.ToTensor(),
            T.Normalize((0.5,) * 3, (0.5,) * 3),
        ]
    )
    tf_ev = T.Compose([T.Resize((224, 224)), T.ToTensor(), T.Normalize((0.5,) * 3, (0.5,) * 3)])
    model = timm.create_model("hf-hub:timm/mobilenetv3_large_100", pretrained=True, num_classes=3).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    lossf = nn.CrossEntropyLoss()
    rng = np.random.default_rng(seed)
    for _ep in range(epochs):
        model.train()
        idx = rng.permutation(len(tr))
        for i in range(0, len(idx), 32):
            batch = tr.iloc[idx[i : i + 32]]
            xs, ys = [], []
            for _, r in batch.iterrows():
                with Image.open(D.crop_path(r, 256)) as im:
                    xs.append(tf_tr(im.convert("RGB")))
                ys.append(lab(r["viewpoint"]))
            x = torch.stack(xs).to(device)
            y = torch.tensor(ys, dtype=torch.long, device=device)
            with torch.autocast(device_type="cuda", enabled=device == "cuda", dtype=torch.float16):
                out = model(x)
                loss = lossf(out, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
    # eval
    model.eval()
    correct, total = 0, 0
    cm = np.zeros((3, 3), dtype=int)
    preds_all = []
    with torch.no_grad():
        for i in range(0, len(va), 64):
            batch = va.iloc[i : i + 64]
            xs = []
            for _, r in batch.iterrows():
                with Image.open(D.crop_path(r, 256)) as im:
                    xs.append(tf_ev(im.convert("RGB")))
            out = model(torch.stack(xs).to(device))
            probs = torch.softmax(out.float(), dim=1).cpu().numpy()
            p = probs.argmax(1)
            y = np.array([lab(v) for v in batch["viewpoint"]])
            for yy, pp in zip(y, p, strict=False):
                cm[yy, pp] += 1
            correct += int((p == y).sum())
            total += len(y)
            preds_all.extend(probs.tolist())
    torch.save(
        {"state_dict": model.state_dict(), "classes": ["left", "right", "other"]},
        ROOT / "checkpoints/viewpoint_classifier.pt",
    )
    return {
        "val_accuracy": correct / max(1, total),
        "n_val": total,
        "classes": ["left", "right", "other"],
        "confusion_matrix": cm.tolist(),
        "val_probs": preds_all,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["M1", "M2"])
    ap.add_argument("--train-classifier", action="store_true")
    ap.add_argument("--epochs", type=int, default=6)
    args = ap.parse_args()
    out: dict = {"unrestricted": {}, "oracle_restricted": {}, "classifier": {}, "predicted_policy": {}}
    meta = build_metadata(
        "viewpoint",
        "ALL",
        "D1",
        "val",
        42,
        ROOT / "configs/eval.yaml",
        split_hash=S.split_hash(S.load_split("D1", 42)),
        command="python scripts/viewpoint_eval.py",
    )
    for model in args.models:
        # unrestricted baseline from existing preds
        p = ROOT / f"data/interim/preds/E2_{model}_D1_val_seed42.parquet"
        if p.exists():
            out["unrestricted"][model] = summarize(pd.read_parquet(p), "unrestricted")
        preds_r = restricted_metrics(model, 42, None)
        out["oracle_restricted"][model] = summarize(preds_r, "oracle same-flank restriction")
        if args.train_classifier:
            time.sleep(1)
    if args.train_classifier:
        clf = train_classifier(42, args.epochs)
        out["classifier"] = {k: v for k, v in clf.items() if k != "val_probs"}
        # predicted policy: restrict gallery when classifier confident (>= 0.8) and predicted flank in {left,right}
        # reuse per-query probabilities aligned with val order (u_val queries have no viewpoint -> use predicted too)
        va_probs = np.array(clf["val_probs"])
        # note: classifier was evaluated on val_known only; for u_val queries use 'other' (unrestricted)
        for model in args.models:
            # build predicted-flank vector: va_probs covers val_known (len n_val); unknown queries -> other
            # restricted_metrics uses q rows (val_known then u_val order from load_dataset split order)
            sdf = D.load_dataset("D1", 42)
            q = sdf[sdf["split"].isin(D.VAL_SPLITS)].reset_index(drop=True)
            pred_flank = ["other"] * len(q)
            j = 0
            for i, r in q.iterrows():
                if r["split"] == "val_known":
                    if j < len(va_probs):
                        pmax = va_probs[j].max()
                        pred = int(va_probs[j].argmax())
                        if pmax >= 0.8 and pred in (0, 1):
                            pred_flank[i] = "left" if pred == 0 else "right"
                    j += 1
            qq = q.copy()
            qq["pred_flank"] = pred_flank
            # compute restricted predictions using predicted flank
            preds_p = restricted_with_columns(model, qq)
            out["predicted_policy"][model] = summarize(preds_p, "predicted viewpoint (conf>=0.8) restriction")
    write_result(MET / "viewpoint_val.json", {"meta": meta, "summary": out})
    print(json.dumps(out, indent=2, default=str)[:3000])


def restricted_with_columns(model: str, q: pd.DataFrame) -> pd.DataFrame:
    """Like restricted_metrics but uses the 'pred_flank' column from q."""
    from spotcheck.models.base import l2_normalize

    row_ids, embs = load_embeddings(EMB / f"{model}_D1_crops{256 if model == 'M1' else 512}.parquet")
    order = {r: i for i, r in enumerate(row_ids)}
    sdf = D.load_dataset("D1", 42)
    g = sdf[sdf["split"] == "train"].reset_index(drop=True)
    ge = embs[[order[r] for r in g["row_id"]]]
    qe = embs[[order[r] for r in q["row_id"]]]
    Q, G = l2_normalize(qe), l2_normalize(ge)
    g_ids = g["identity"].astype(str).to_numpy()
    g_flank = g["viewpoint"].map(flank).to_numpy()
    uniq = np.array(sorted(set(g_ids.tolist())), dtype=object)
    col = {k: i for i, k in enumerate(uniq)}
    gcols = np.array([col[x] for x in g_ids])
    sim = Q @ G.T
    rows = []
    for i in range(len(q)):
        allowed = np.ones(len(g), dtype=bool)
        if q["pred_flank"].iloc[i] in ("left", "right"):
            allowed = g_flank == q["pred_flank"].iloc[i]
        s = sim[i].copy()
        s[~allowed] = -np.inf
        row = s[g["image_id"].to_numpy() != q["image_id"].iloc[i]]
        cols = gcols[g["image_id"].to_numpy() != q["image_id"].iloc[i]]
        agg = np.full(len(uniq), -np.inf)
        np.maximum.at(agg, cols, row)
        if np.all(np.isneginf(agg)):
            agg = np.full(len(uniq), -1.0)
        order_idx = sorted(range(len(uniq)), key=lambda k: (-agg[k], uniq[k]))
        cand_ids = [str(uniq[k]) for k in order_idx]
        cand_scores = [float(agg[k]) for k in order_idx]
        rows.append(
            {
                "row_id": q["row_id"].iloc[i],
                "image_id": q["image_id"].iloc[i],
                "identity": str(q["identity"].iloc[i]),
                "is_unknown": bool(q["is_unknown"].iloc[i]),
                "viewpoint": q["viewpoint"].iloc[i],
                "top1": cand_ids[0],
                "top1_sim": cand_scores[0],
                "top2": cand_ids[1],
                "top2_sim": cand_scores[1],
                "margin": cand_scores[0] - cand_scores[1],
                "top5": cand_ids[:5],
                "cand_ids": cand_ids,
                "cand_scores": cand_scores,
                "softmax_1": float(H.cal.max_softmax(cand_scores, 1.0)),
            }
        )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    main()
