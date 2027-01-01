#!/usr/bin/env python3
"""E9 — M4 local-feature re-ranking (SIFT+RANSAC inliers, kornia LightGlue/LoFTR if available) on validation.

Re-ranks the top-K embedder candidates per query using local feature matches over the top-N gallery crops per
candidate; tunes alpha on validation; reports recall@K ceiling. Validation only.
"""

from __future__ import annotations

import argparse
import glob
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
from spotcheck.eval import harness as H  # noqa: E402
from spotcheck.eval import metrics as M  # noqa: E402
from spotcheck.models.base import load_embeddings  # noqa: E402
from spotcheck.models.sift import SiftMatcher  # noqa: E402
from spotcheck.utils.logging import get_logger  # noqa: E402
from spotcheck.utils.results import write_result  # noqa: E402
from spotcheck.utils.runmeta import build_metadata  # noqa: E402

log = get_logger("spotcheck.rerank")
PRED = ROOT / "data/interim/preds"
EMB = ROOT / "data/interim/embeddings"
MET = ROOT / "results/metrics"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="M3")
    ap.add_argument("--aug", default="degrade_aug")
    ap.add_argument("--dataset", default="D2")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--topk", type=int, default=10)
    ap.add_argument("--topimgs", type=int, default=2)
    ap.add_argument("--nfeatures", type=int, default=1000)
    ap.add_argument("--max-dim", type=int, default=256)
    ap.add_argument("--max-queries", type=int, default=0)
    args = ap.parse_args()
    t0 = time.time()
    # predictions from the best embedder on this dataset val
    cand_paths = [
        PRED / f"M3_{args.model}_{args.dataset}_val_seed{args.seed}.parquet",
        PRED / f"E2_{args.model}_{args.dataset}_val_seed{args.seed}.parquet",
    ]
    cand_paths += [
        p
        for p in [
            Path(x)
            for x in glob.glob(
                str(PRED / f"E10_{args.model}_{args.dataset}_detector_crop_val_seed{args.seed}.parquet")
            )
        ]
    ]
    preds_path = next((p for p in cand_paths if p.exists()), None)
    if preds_path is None:
        raise SystemExit("no validation predictions found for rerank")
    preds = pd.read_parquet(preds_path).reset_index(drop=True)
    if args.max_queries:
        preds = preds.iloc[: args.max_queries].reset_index(drop=True)
    emb_cache = None
    if args.model == "M3":
        cks = sorted(glob.glob(str(EMB / f"M3_{args.aug}_seed{args.seed}_{args.dataset}_crops256.parquet")))
        if not cks:
            cks = sorted(glob.glob(str(EMB / f"M3_*_{args.dataset}_crops256.parquet")))
        emb_cache = cks[0] if cks else None
    else:
        size = 256 if args.model == "M1" else 512
        emb_cache = str(EMB / f"{args.model}_{args.dataset}_crops{size}.parquet")
    if not emb_cache or not Path(emb_cache).exists():
        raise SystemExit("embedding cache missing for rerank")
    row_ids, embs = load_embeddings(emb_cache)
    order = {r: i for i, r in enumerate(row_ids)}
    sdf = D.load_dataset(args.dataset, args.seed)
    g = sdf[sdf["split"] == "train"].reset_index(drop=True)
    g_by_id: dict[str, list[str]] = {}
    for _, r in g.iterrows():
        g_by_id.setdefault(str(r["identity"]), []).append(r["row_id"])
    matcher = SiftMatcher(nfeatures=args.nfeatures, ratio=0.75, ransac_reproj=4.0, max_dim=args.max_dim)
    feat_cache: dict[str, tuple] = {}

    def feat(row_id: str):
        if row_id in feat_cache:
            return feat_cache[row_id]

        row = sdf.loc[sdf["row_id"] == row_id].iloc[0]
        with Image.open(D.crop_path(row, 256)) as im:
            arr = np.asarray(im.convert("RGB"))
        f = matcher.features(arr)
        feat_cache[row_id] = f
        return f

    # recall@K ceiling
    topk = args.topk
    known = preds[~preds["is_unknown"]]
    recall_k = (
        float(np.mean([str(r.identity) in list(r.cand_ids[:topk]) for r in known.itertuples()]))
        if len(known)
        else None
    )
    n = len(preds)
    local_scores = np.zeros((n, topk), dtype=np.float32)
    cand_ids_list = []
    cand_emb_list = []
    for qi, r in enumerate(preds.itertuples()):
        ids = list(r.cand_ids[:topk])
        es = list(r.cand_scores[:topk])
        cand_ids_list.append(ids)
        cand_emb_list.append(es)
        if qi % 25 == 0:
            log.info("rerank query %d/%d (elapsed %.0fs)", qi, n, time.time() - t0)
        if not ids:
            continue
        fq = feat(r.row_id)
        for ci, ident in enumerate(ids):
            gal_ids = g_by_id.get(ident, [])
            if not gal_ids:
                continue
            if ident in set(r.cand_ids[:1]):
                # choose top-N gallery rows by embedding similarity for the top-1 only to save time; others first N
                pass
            qe = embs[order[r.row_id]] if r.row_id in order else None
            chosen = gal_ids[: args.topimgs]
            if qe is not None and len(gal_ids) > 1:
                sims = np.array([float(embs[order[gid]] @ qe) for gid in gal_ids if gid in order])
                gl = [gid for gid in gal_ids if gid in order]
                if len(gl):
                    chosen = [gl[k] for k in np.argsort(-sims)[: args.topimgs]]
            best = 0.0
            for gid in chosen:
                s = matcher.score(fq, feat(gid))
                best = max(best, s)
            local_scores[qi, ci] = best
    alphas = [0.0, 0.25, 0.5, 0.75, 1.0]
    all_ids_full = []
    for q in preds.itertuples():
        all_ids_full.append(list(q.cand_ids))
    results_by_alpha = {}
    for alpha in alphas:
        rows = []
        for qi, r in enumerate(preds.itertuples()):
            ids = cand_ids_list[qi]
            es = cand_emb_list[qi]
            ls = local_scores[qi]
            new_scores_k = [
                alpha * float(e) + (1 - alpha) * float(loc) for e, loc in zip(es, ls, strict=False)
            ]
            # combine top-K reranked + remaining candidates with original emb scores
            combined = {ident: float(sc) for ident, sc in zip(ids, new_scores_k, strict=False)}
            for ident, sc in zip(r.cand_ids[topk:], r.cand_scores[topk:], strict=False):
                combined[ident] = float(sc)
            ordered = sorted(combined.items(), key=lambda kv: (-kv[1], kv[0]))
            cids = [k for k, _ in ordered]
            cs = [float(v) for _, v in ordered]
            rows.append(
                {
                    "row_id": r.row_id,
                    "image_id": r.image_id,
                    "identity": r.identity,
                    "is_unknown": bool(r.is_unknown),
                    "viewpoint": r.viewpoint,
                    "top1": cids[0],
                    "top1_sim": cs[0],
                    "top2": cids[1] if len(cids) > 1 else "",
                    "top2_sim": cs[1] if len(cs) > 1 else cs[0],
                    "margin": cs[0] - (cs[1] if len(cs) > 1 else cs[0]),
                    "top5": cids[:5],
                    "cand_ids": cids,
                    "cand_scores": cs,
                    "softmax_1": float(H.cal.max_softmax(cs, 1.0)),
                }
            )
        rr = pd.DataFrame(rows)
        c = M.closed_set_metrics(rr)
        o = M.open_set_metrics(rr, "top1_sim")
        results_by_alpha[str(alpha)] = {
            "alpha": alpha,
            "top1": c["top1"],
            "top5": c["top5"],
            "balanced_top1": c["balanced_top1"],
            "auroc_top1": o["auroc"],
            "fpr95": o["fpr_at_95tpr"],
        }
        if alpha == 0.5:
            H.save_preds(rr, PRED / f"RERANK_{args.model}_{args.dataset}_val_seed{args.seed}.parquet")
    base = {
        "top1": M.closed_set_metrics(preds)["top1"],
        "top5": M.closed_set_metrics(preds)["top5"],
        "balanced_top1": M.closed_set_metrics(preds)["balanced_top1"],
        "auroc_top1": M.open_set_metrics(preds, "top1_sim")["auroc"],
        "recall_at_10": recall_k,
        "n_queries": int(n),
        "source_preds": preds_path.name,
    }
    meta = build_metadata(
        "E9",
        f"{args.model}+M4",
        args.dataset,
        "val",
        args.seed,
        ROOT / "configs/eval.yaml",
        split_hash=S.split_hash(S.load_split(args.dataset, args.seed)),
        command=" ".join(sys.argv),
    )
    write_result(
        MET / "E9_rerank_val.json",
        {
            "meta": meta,
            "summary": {
                "algorithm": "SIFT+RANSAC inliers (kornia LightGlue/LoFTR optional; SIFT used — no GPU matcher needed)",
                "matcher": {
                    "nfeatures": args.nfeatures,
                    "max_dim": args.max_dim,
                    "topk": topk,
                    "topimgs": args.topimgs,
                },
                "baseline_embedder": base,
                "by_alpha": results_by_alpha,
                "note": f"validation ({args.dataset}); reranked predictions for alpha=0.5 saved as RERANK_*.parquet",
            },
        },
    )
    log.info(
        "E9 done in %.0fs: baseline top1=%.3f auroc=%.3f | alpha0.5 top1=%.3f | recall@%d=%.3f",
        time.time() - t0,
        base["top1"] or 0,
        base["auroc_top1"] or 0,
        results_by_alpha["0.5"]["top1"] or 0,
        topk,
        recall_k or 0,
    )


if __name__ == "__main__":
    main()
