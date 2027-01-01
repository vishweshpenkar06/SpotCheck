"""Retrieval scoring + metric computation from prediction tables.

Prediction table (one row per query):
row_id, image_id, identity, is_unknown, viewpoint, top1, top1_sim, top2, top2_sim, margin,
cand_ids (list), cand_scores (list), softmax_1.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import calibration as cal
from . import metrics as M


def l2_normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    n = np.linalg.norm(x, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return x / n


def score_queries(
    query_embs: np.ndarray,
    query_meta: pd.DataFrame,
    gallery_embs: np.ndarray,
    gallery_meta: pd.DataFrame,
    exclude_self_image: bool = True,
) -> pd.DataFrame:
    """Rank gallery individuals per query by max cosine similarity (self-image excluded)."""
    q = l2_normalize(query_embs)
    g = l2_normalize(gallery_embs)
    sim = q @ g.T
    g_ident = gallery_meta["identity"].astype(str).to_numpy()
    uniq = np.array(sorted(set(g_ident.tolist())), dtype=object)
    ident_to_col = {ident: k for k, ident in enumerate(uniq)}
    g_cols = np.array([ident_to_col[x] for x in g_ident], dtype=int)
    g_img = gallery_meta["image_id"].astype(str).to_numpy()
    q_img = query_meta["image_id"].astype(str).to_numpy()

    n_q = len(query_meta)
    n_id = len(uniq)
    out_rows = []
    for i in range(n_q):
        row = sim[i].astype(np.float64).copy()
        if exclude_self_image:
            row[g_img == q_img[i]] = -np.inf
        agg = np.full(n_id, -np.inf, dtype=np.float64)
        np.maximum.at(agg, g_cols, row)
        order = sorted(range(n_id), key=lambda k: (-agg[k], uniq[k]))
        cand_ids = [str(uniq[k]) for k in order]
        cand_scores = [float(agg[k]) for k in order]
        top1_sim = cand_scores[0] if cand_scores else float("nan")
        top2_sim = (
            cand_scores[1] if len(cand_scores) > 1 else (cand_scores[0] if cand_scores else float("nan"))
        )
        top5 = cand_ids[:5]
        sm = cal.softmax(cand_scores, 1.0) if cand_scores else np.array([])
        r = query_meta.iloc[i]
        out_rows.append(
            {
                "row_id": r["row_id"],
                "image_id": r["image_id"],
                "identity": str(r["identity"]),
                "is_unknown": bool(r.get("is_unknown", False)),
                "viewpoint": r.get("viewpoint", None),
                "top1": cand_ids[0] if cand_ids else "",
                "top1_sim": top1_sim,
                "top2": cand_ids[1] if len(cand_ids) > 1 else "",
                "top2_sim": top2_sim,
                "margin": float(top1_sim - top2_sim),
                "top5": top5,
                "cand_ids": cand_ids,
                "cand_scores": cand_scores,
                "softmax_1": float(sm.max()) if len(sm) else 0.0,
            }
        )
    return pd.DataFrame(out_rows)


def add_softmax_T(preds: pd.DataFrame, T: float) -> pd.DataFrame:
    p = preds.copy()
    p["softmax_T"] = [cal.max_softmax(s, T) for s in p["cand_scores"]]
    return p


def signal_columns(preds: pd.DataFrame) -> list[str]:
    cols = ["top1_sim", "margin", "softmax_1"]
    if "softmax_T" in preds.columns:
        cols.insert(2, "softmax_T")
    return [c for c in cols if c in preds.columns]


def compute_metrics(
    preds: pd.DataFrame,
    signal_col: str = "top1_sim",
    tau: float | None = None,
    tau_known: float | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    known = preds[~preds["is_unknown"]]
    out["closed"] = M.closed_set_metrics(known)
    out["closed_viewpoint"] = M.per_viewpoint_metrics(known)
    out["open"] = {}
    for c in signal_columns(preds):
        out["open"][c] = M.open_set_metrics(preds, c)
    if tau is not None:
        out["selective"] = M.selective_metrics(preds, signal_col, taus=[tau])
    if tau_known is not None and "calibrated" in preds.columns:
        sub = preds[~preds["is_unknown"]]
        conf = sub["calibrated"].astype(float).to_numpy()
        correct = sub["top1"].astype(str).to_numpy() == sub["identity"].astype(str).to_numpy()
        out["calibration_known"] = {
            "ece_15": cal.ece(conf, correct, 15)["ece"],
            "ece_15_details": cal.ece(conf, correct, 15),
            "ece_adaptive_10": cal.ece(conf, correct, 10, adaptive=True)["ece"],
            "brier": cal.brier(conf, correct),
            "nll": cal.nll(conf, correct),
            "n": int(len(sub)),
        }
    out["n_queries"] = int(len(preds))
    out["n_known"] = int((~preds["is_unknown"]).sum())
    out["n_unknown"] = int(preds["is_unknown"].sum())
    return out


def bootstrap_summary(
    preds: pd.DataFrame, signal_col: str = "top1_sim", n_boot: int = 1000, seed: int = 12345
) -> dict[str, Any]:
    """Identity-cluster bootstrap for top1, AUROC and AURC (cohort = all queries)."""
    p = preds.copy()
    p["_correct"] = ((~p["is_unknown"]) & (p["top1"].astype(str) == p["identity"].astype(str))).astype(float)

    def top1(df):
        k = df[~df["is_unknown"]]
        if k.empty:
            return None
        return float((k["top1"].astype(str) == k["identity"].astype(str)).mean())

    def auroc(df):
        k = df[~df["is_unknown"]][signal_col].to_numpy(float)
        u = df[df["is_unknown"]][signal_col].to_numpy(float)
        if len(k) == 0 or len(u) == 0:
            return None
        return M.auroc_unknown_positive(k, u)

    def aurc_fn(df):
        conf = df[signal_col].to_numpy(float)
        corr = df["_correct"].to_numpy(bool)
        return M.aurc(conf, corr)

    return {
        "top1": M.cluster_bootstrap(p, top1, n_boot=n_boot, seed=seed),
        "auroc": M.cluster_bootstrap(p, auroc, n_boot=n_boot, seed=seed),
        "aurc": M.cluster_bootstrap(p, aurc_fn, n_boot=n_boot, seed=seed),
    }


def save_preds(preds: pd.DataFrame, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    preds.to_parquet(path, index=False)


def load_preds(path: str | Path) -> pd.DataFrame:
    return pd.read_parquet(path)
