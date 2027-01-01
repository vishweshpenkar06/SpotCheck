#!/usr/bin/env python3
"""Run baseline experiments E1 (M0 SIFT+RANSAC reduced protocol) and E2 (M1/M2 frozen) on validation.

Usage: python scripts/run_baselines.py --config configs/eval.yaml --models M1 M2 --datasets D1 D2
"""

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
from spotcheck.models.base import load_embeddings, save_embeddings  # noqa: E402
from spotcheck.models.frozen import FrozenEmbedder  # noqa: E402
from spotcheck.utils.config import load_yaml  # noqa: E402
from spotcheck.utils.logging import get_logger  # noqa: E402
from spotcheck.utils.results import write_result  # noqa: E402
from spotcheck.utils.runmeta import build_metadata  # noqa: E402

log = get_logger("spotcheck.baselines")
EMB_DIR = ROOT / "data/interim/embeddings"
PRED_DIR = ROOT / "data/interim/preds"
CROP_SIZE = {"M1": 256, "M2": 512}


def split_hash_for(dataset: str, seed: int) -> str:
    return S.split_hash(S.load_split(dataset, seed))


def get_embeddings(model_key: str, dataset: str, force: bool = False) -> tuple[pd.DataFrame, np.ndarray]:
    """Embed all rows of a dataset with a frozen model, cached to parquet."""
    size = CROP_SIZE[model_key]
    cache = EMB_DIR / f"{model_key}_{dataset}_crops{size}.parquet"
    df = pd.read_parquet(ROOT / "data/interim/leopards.parquet")
    df = df[df["source_dataset"] == dataset].reset_index(drop=True)
    if cache.exists() and not force:
        row_ids, embs = load_embeddings(cache)
        if set(row_ids) == set(df["row_id"]):
            order = {rid: i for i, rid in enumerate(row_ids)}
            embs = embs[[order[r] for r in df["row_id"]]]
            return df, embs
    embedder = FrozenEmbedder(model_key)
    log.info(
        "embedding %s %s: %d rows (dim=%s, %s)",
        model_key,
        dataset,
        len(df),
        embedder.dim,
        embedder.input_size_note,
    )
    images = D.load_crops(df, size=size)
    embs = embedder.embed_images(images)
    save_embeddings(cache, df["row_id"].tolist(), embs)
    return df, embs


def run_frozen(
    model_key: str, dataset: str, cfg: dict, seed: int = 42, n_boot: int = 1000, force_embed: bool = False
) -> dict:
    experiment = "E2"
    df, embs = get_embeddings(model_key, dataset, force=force_embed)
    pd.DataFrame({"row_id": df["row_id"], "_idx": np.arange(len(df))})
    sdf = D.load_dataset(dataset, seed)
    g = sdf[sdf["split"] == "train"].reset_index(drop=True)
    q = sdf[sdf["split"].isin(D.VAL_SPLITS)].reset_index(drop=True)
    order = {rid: i for i, rid in enumerate(df["row_id"])}
    g_embs = embs[[order[r] for r in g["row_id"]]]
    q_embs = embs[[order[r] for r in q["row_id"]]]
    preds = H.score_queries(
        q_embs,
        q[["row_id", "image_id", "identity", "is_unknown", "viewpoint"]],
        g_embs,
        g[["row_id", "image_id", "identity"]],
    )
    H.save_preds(preds, PRED_DIR / f"{experiment}_{model_key}_{dataset}_val_seed{seed}.parquet")
    metrics = H.compute_metrics(preds)
    boot = H.bootstrap_summary(preds, "top1_sim", n_boot=n_boot)
    contaminated = model_key in ("M1", "M3") and dataset == "D1"
    meta = build_metadata(
        experiment,
        model_key,
        dataset,
        "val",
        seed,
        ROOT / "configs/eval.yaml",
        split_hash=split_hash_for(dataset, seed),
        command=" ".join(sys.argv),
        extra={
            "contaminated": contaminated,
            "gallery_n": int(len(g)),
            "query_n": int(len(q)),
            "crop_size": CROP_SIZE[model_key],
            "label": "in-domain (pretraining-contaminated)" if contaminated else "clean",
        },
    )
    payload = {
        "meta": meta,
        "metrics": metrics,
        "bootstrap": boot,
        "meta_details": {
            "n_gallery": int(len(g)),
            "n_queries": int(len(q)),
            "n_unknown": int(q["is_unknown"].sum()),
            "n_known": int((~q["is_unknown"]).sum()),
            "contaminated": contaminated,
        },
    }
    out = ROOT / f"results/metrics/{experiment}_{model_key}_{dataset}_val.json"
    write_result(out, payload)
    log.info(
        "wrote %s | top1=%.3f auroc=%.3f (contaminated=%s)",
        out.relative_to(ROOT),
        metrics["closed"]["top1"] or 0,
        metrics["open"]["top1_sim"]["auroc"] or 0,
        contaminated,
    )
    return payload


def _sample_queries(
    q: pd.DataFrame, rng: np.random.Generator, max_known: int, max_unknown: int
) -> pd.DataFrame:
    known = q[~q["is_unknown"]]
    unknown = q[q["is_unknown"]]
    picks = []
    if len(known) > max_known:
        # round-robin across identities for diversity
        groups = {k: list(v) for k, v in known.groupby("identity").groups.items()}
        keys = sorted(groups)
        rng.shuffle(keys)
        for k in keys:
            rng.shuffle(groups[k])
        while len(picks) < max_known and any(groups[k] for k in keys):
            for k in keys:
                if groups[k] and len(picks) < max_known:
                    picks.append(groups[k].pop())
    else:
        picks = known.index.tolist()
    if len(unknown) > max_unknown:
        picks += rng.choice(unknown.index.to_numpy(), size=max_unknown, replace=False).tolist()
    else:
        picks += unknown.index.tolist()
    return q.loc[picks].reset_index(drop=True)


def run_m0(
    dataset: str,
    cfg: dict,
    seed: int = 42,
    n_boot: int = 1000,
    max_known: int | None = None,
    max_unknown: int | None = None,
) -> dict:
    """E1: M0 SIFT+RANSAC on pre-registered reduced protocol (medoid gallery + sampled queries)."""
    from spotcheck.models.sift import SiftMatcher

    m0 = cfg.get("m0", {})
    rng = np.random.default_rng(m0.get("query_seed", 42) + seed)
    sdf = D.load_dataset(dataset, seed)
    g = sdf[sdf["split"] == "train"].reset_index(drop=True)
    q_all = sdf[sdf["split"].isin(D.VAL_SPLITS)].reset_index(drop=True)
    matcher = SiftMatcher(
        nfeatures=int(m0.get("nfeatures", 2000)),
        ratio=float(m0.get("ratio", 0.75)),
        ransac_reproj=float(m0.get("ransac_reproj", 4.0)),
        max_dim=int(m0.get("max_dim", 512)),
    )
    # gallery medoids by pHash centrality (deterministic, no learned model)
    cfg_s = S.SplitConfig(seeds=[seed])
    ph = S.compute_phashes(g, cfg_s)
    medoids = []
    for _ident, grp in g.groupby("identity"):
        rows = grp.to_dict("records")
        if len(rows) == 1:
            medoids.append(rows[0])
            continue
        bits = [ph.get(r["row_id"]) for r in rows]
        costs = []
        for a in range(len(rows)):
            c = 0
            for b in range(len(rows)):
                if a == b:
                    continue
                if bits[a] is None or bits[b] is None:
                    c += 999
                else:
                    c += S._hamming(bits[a], bits[b])
            costs.append(c)
        medoids.append(rows[int(np.argmin(costs))])
    gmed = pd.DataFrame(medoids).reset_index(drop=True)
    log.info("M0 %s: gallery medoids=%d", dataset, len(gmed))

    # SIFT features for medoids
    def feat_rows(rows: pd.DataFrame, size: int = 512):
        out = []
        for _, r in rows.iterrows():
            img = np.asarray(D.load_crop(r, size=size))
            out.append(matcher.features(img))
        return out

    gfeats = feat_rows(gmed)
    mq_known = max_known if max_known is not None else int(m0.get("max_query_known", 300))
    mq_unknown = max_unknown if max_unknown is not None else int(m0.get("max_query_unknown", 150))
    q = _sample_queries(q_all, rng, mq_known, mq_unknown)
    qfeats = feat_rows(q)
    ids = gmed["identity"].astype(str).tolist()
    rows_out = []
    for i, (_, r) in enumerate(q.iterrows()):
        fq = qfeats[i]
        scores = {ident: 0.0 for ident in ids}
        for j, ident in enumerate(ids):
            scores[ident] = max(scores[ident], matcher.score(fq, gfeats[j]))
        cand = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
        cand_ids = [k for k, _ in cand]
        cand_scores = [float(v) for _, v in cand]
        top1 = cand_ids[0] if cand_ids else ""
        top2 = cand_ids[1] if len(cand_ids) > 1 else ""
        t1 = cand_scores[0] if cand_scores else 0.0
        t2 = cand_scores[1] if len(cand_scores) > 1 else t1
        rows_out.append(
            {
                "row_id": r["row_id"],
                "image_id": r["image_id"],
                "identity": str(r["identity"]),
                "is_unknown": bool(r["is_unknown"]),
                "viewpoint": r.get("viewpoint"),
                "top1": top1,
                "top1_sim": t1,
                "top2": top2,
                "top2_sim": t2,
                "margin": float(t1 - t2),
                "top5": cand_ids[:5],
                "cand_ids": cand_ids,
                "cand_scores": cand_scores,
                "softmax_1": float(H.cal.max_softmax(cand_scores, 1.0)),
            }
        )
    preds = pd.DataFrame(rows_out)
    H.save_preds(preds, PRED_DIR / f"E1_M0_{dataset}_val_seed{seed}.parquet")
    metrics = H.compute_metrics(preds)
    boot = H.bootstrap_summary(preds, "top1_sim", n_boot=n_boot)
    meta = build_metadata(
        "E1",
        "M0",
        dataset,
        "val",
        seed,
        ROOT / "configs/eval.yaml",
        split_hash=split_hash_for(dataset, seed),
        command=" ".join(sys.argv),
        extra={
            "contaminated": False,
            "gallery_n": int(len(gmed)),
            "query_n": int(len(q)),
            "protocol": "M0 reduced: pHash-medoid gallery per known id + stratified query sample; no M1 pruning",
        },
    )
    payload = {
        "meta": meta,
        "metrics": metrics,
        "bootstrap": boot,
        "meta_details": {
            "n_gallery_medoids": int(len(gmed)),
            "n_queries": int(len(q)),
            "n_unknown": int(q["is_unknown"].sum()),
            "n_known": int((~q["is_unknown"]).sum()),
            "contaminated": False,
            "protocol": "reduced: one pHash-medoid per known identity; query sample up to max_query_known/max_query_unknown",
        },
    }
    out = ROOT / f"results/metrics/E1_M0_{dataset}_val.json"
    write_result(out, payload)
    log.info(
        "wrote %s | top1=%.3f auroc=%.3f (n=%d)",
        out.relative_to(ROOT),
        metrics["closed"]["top1"] or 0,
        metrics["open"]["top1_sim"]["auroc"] or 0,
        len(q),
    )
    return payload


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/eval.yaml")
    ap.add_argument("--models", nargs="+", default=["M1", "M2"])
    ap.add_argument("--datasets", nargs="+", default=["D1", "D2"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--force-embed", action="store_true")
    ap.add_argument("--m0-max-known", type=int, default=None)
    ap.add_argument("--m0-max-unknown", type=int, default=None)
    args = ap.parse_args()
    cfg = load_yaml(ROOT / args.config)
    for model in args.models:
        for ds in args.datasets:
            if model in ("M1", "M2"):
                run_frozen(model, ds, cfg, seed=args.seed, n_boot=args.n_boot, force_embed=args.force_embed)
            elif model == "M0":
                run_m0(
                    ds,
                    cfg,
                    seed=args.seed,
                    n_boot=args.n_boot,
                    max_known=args.m0_max_known,
                    max_unknown=args.m0_max_unknown,
                )
            else:
                raise SystemExit(f"unsupported model {model} in baselines")


if __name__ == "__main__":
    main()
