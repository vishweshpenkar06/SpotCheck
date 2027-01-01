#!/usr/bin/env python3
"""Render 20+ match-view examples (D2 val queries): query crop ↔ matched gallery crop with SIFT match lines + caption."""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from spotcheck.data import dataset as D  # noqa: E402
from spotcheck.explain.match_view import CAPTION, make_match_view  # noqa: E402
from spotcheck.models.base import load_embeddings  # noqa: E402
from spotcheck.models.rerank import LocalMatcher  # noqa: E402

PRED = ROOT / "data/interim/preds"
EMB = ROOT / "data/interim/embeddings"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="M3")
    ap.add_argument("--dataset", default="D2")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    out_dir = ROOT / "results/figures/match_examples"
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.png"):
        old.unlink()
    cands = (
        list(PRED.glob(f"E10_{args.model}_{args.dataset}_detector_crop_val_seed42.parquet"))
        + list(PRED.glob(f"M3_{args.model}_{args.dataset}_val_seed42.parquet"))
        + list(PRED.glob(f"E2_{args.model}_{args.dataset}_val_seed42.parquet"))
    )
    pred_path = next((p for p in cands if p.exists()), None)
    if pred_path is None:
        raise SystemExit("no val predictions for match examples")
    preds = pd.read_parquet(pred_path).reset_index(drop=True)
    sdf = D.load_dataset(args.dataset, 42)
    g = sdf[sdf["split"] == "train"].reset_index(drop=True)
    by_id = {k: grp for k, grp in g.groupby("identity")}
    # embedding cache for best gallery crop per candidate identity
    emb_cache = None
    if args.model == "M3":
        cks = sorted(glob.glob(str(EMB / f"M3_{args.model}_{args.dataset}_crops256.parquet"))) or sorted(
            glob.glob(str(EMB / f"M3_*_{args.dataset}_crops256.parquet"))
        )
        emb_cache = cks[0] if cks else None
    else:
        emb_cache = str(
            EMB / f"{args.model}_{args.dataset}_crops{256 if args.model == 'M1' else 512}.parquet"
        )
    embs = order = None
    if emb_cache and Path(emb_cache).exists():
        rids, embs = load_embeddings(emb_cache)
        order = {r: i for i, r in enumerate(rids)}
    rng = np.random.default_rng(args.seed)
    known = preds[~preds["is_unknown"] & (preds["top1"].astype(str) == preds["identity"].astype(str))]
    pool = known if len(known) >= args.n else preds[~preds["is_unknown"]]
    idx = rng.choice(pool.index.to_numpy(), size=min(args.n, len(pool)), replace=False)
    matcher = LocalMatcher(backend="sift")
    saved = []
    for k, i in enumerate(idx):
        r = preds.loc[i]
        ident = str(r["top1"])
        if ident not in by_id:
            continue
        gal_rows = by_id[ident]
        grow = gal_rows.iloc[0]
        if embs is not None and r["row_id"] in order and len(gal_rows) > 1:
            qe = embs[order[r["row_id"]]]
            sims = [(float(embs[order[gid]] @ qe), gid) for gid in gal_rows["row_id"] if gid in order]
            if sims:
                best_gid = max(sims)[1]
                grow = gal_rows[gal_rows["row_id"] == best_gid].iloc[0]
        with Image.open(ROOT / f"data/interim/crops512/{args.dataset}/{r['row_id']}.jpg") as imq:
            q = imq.convert("RGB").resize((512, 512))
        with Image.open(ROOT / f"data/interim/crops512/{args.dataset}/{grow['row_id']}.jpg") as img:
            gi = img.convert("RGB").resize((512, 512))
        res = matcher.match(np.asarray(q), np.asarray(gi))
        view = make_match_view(
            q,
            gi,
            res["matches"],
            label_query=f"Query ({args.dataset} val)",
            label_gallery=f"Gallery: {ident[:16]} (sim {float(r['top1_sim']):.2f}) — {CAPTION}",
        )
        name = f"{k + 1:02d}_{r['row_id']}.png"
        view.save(out_dir / name)
        saved.append(
            {
                "file": name,
                "row_id": r["row_id"],
                "top1": ident,
                "correct": bool(ident == str(r["identity"])),
                "matches": len(res["matches"]),
                "score": res["score"],
                "source_preds": pred_path.name,
            }
        )
    (out_dir / "index.json").write_text(
        json.dumps({"caption": CAPTION, "n": len(saved), "examples": saved}, indent=2)
    )
    print(f"saved {len(saved)} match examples to {out_dir.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
