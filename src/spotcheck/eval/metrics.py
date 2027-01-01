"""Metric definitions for SpotCheck (frozen at G2).

Conventions
-----------
* Closed-set metrics use known-individual queries only (gallery = train identities).
* Open-set: "unknown" is the positive class; a higher confidence signal means "more likely known".
  AUROC is P(known_signal > unknown_signal) computed as ROC-AUC with score=-signal, label=1 for unknown.
  FPR@95TPR: threshold set so 95% of unknowns are flagged (>1 - rank); fraction of knowns above it.
* Selective prediction: accept queries in decreasing confidence; correct = accepted known query with
  top-1 == true identity; an accepted unknown query is always wrong; abstained queries are not accepted.
  risk = 1 - accuracy among accepted; coverage = accepted / total; AURC = trapezoid area under
  (coverage, risk) curve; accuracy@coverage = accuracy among top-ceil(c*N) by confidence.
* Calibration: ECE with equal-width bins on [0,1] confidence vs binary correctness (known queries).
"""

from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np
import pandas as pd


# ------------------------------------------------------------------ closed-set
def closed_set_metrics(preds: pd.DataFrame) -> dict[str, Any]:
    """preds: known queries with columns identity (or true_identity), top1, top5 (list/array)."""
    p = preds[~preds["is_unknown"]]
    if p.empty:
        return {"n_queries": 0, "top1": None, "top5": None, "balanced_top1": None}
    truth_col = "true_identity" if "true_identity" in p.columns else "identity"
    y = p[truth_col].astype(str).to_numpy()
    top1 = p["top1"].astype(str).to_numpy()
    t5 = [t if isinstance(t, (list, tuple, np.ndarray)) else [t] for t in p["top5"]]
    hit1 = (top1 == y).astype(float)
    hit5 = np.array([yy in [str(x) for x in t] for yy, t in zip(y, t5, strict=False)], dtype=float)
    df = pd.DataFrame({"id": y, "hit1": hit1})
    per_id = df.groupby("id")["hit1"].mean()
    return {
        "n_queries": int(len(p)),
        "n_identities": int(per_id.shape[0]),
        "top1": float(hit1.mean()),
        "top5": float(hit5.mean()),
        "balanced_top1": float(per_id.mean()),
        "worst_decile_recall": worst_identity_recall(per_id.to_dict()),
    }


def per_viewpoint_metrics(preds: pd.DataFrame, viewpoint_col: str = "viewpoint") -> dict[str, Any]:
    out: dict[str, Any] = {}
    p = preds[~preds["is_unknown"]].copy()
    if viewpoint_col not in p.columns or p.empty:
        return out
    vp = p[viewpoint_col].fillna("null").astype(str)
    mapped = vp.where(vp.isin(["left", "right"]), "other")
    for k in ["left", "right", "other"]:
        sub = p[mapped == k]
        if len(sub):
            m = closed_set_metrics(sub)
            out[k] = {"n": m["n_queries"], "top1": m["top1"], "balanced_top1": m["balanced_top1"]}
    return out


def worst_identity_recall(per_id_recall: dict[str, float], frac: float = 0.1) -> float | None:
    if not per_id_recall:
        return None
    vals = sorted(per_id_recall.values())
    k = max(1, int(math.ceil(frac * len(vals))))
    return float(np.mean(vals[:k]))


# ------------------------------------------------------------------ open-set
def auroc_unknown_positive(known_signals: np.ndarray, unknown_signals: np.ndarray) -> float | None:
    """AUROC with unknown = positive class; higher signal = more likely known.

    Equivalent to P(signal_known > signal_unknown) with ties counted as 0.5.
    """
    k = np.asarray(known_signals, dtype=float)
    u = np.asarray(unknown_signals, dtype=float)
    if len(k) == 0 or len(u) == 0:
        return None
    # rank-based AUC without sklearn: score = -signal
    scores = np.concatenate([-k, -u])
    labels = np.concatenate([np.zeros(len(k)), np.ones(len(u))])
    return roc_auc(labels, scores)


def roc_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    labels = np.asarray(labels).astype(int)
    scores = np.asarray(scores, dtype=float)
    n1 = labels.sum()
    n0 = len(labels) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=float)
    sorted_scores = scores[order]
    # average ranks for ties
    i = 0
    while i < len(scores):
        j = i
        while j + 1 < len(scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    return float((ranks[labels == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def roc_curve_unknown_positive(
    known_signals: np.ndarray, unknown_signals: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """ROC for unknown=positive with score=-signal. Returns fpr, tpr, thresholds (on -signal)."""
    k = np.asarray(known_signals, dtype=float)
    u = np.asarray(unknown_signals, dtype=float)
    scores = np.concatenate([-k, -u])
    labels = np.concatenate([np.zeros(len(k)), np.ones(len(u))])
    return _roc_curve(labels, scores)


def _roc_curve(labels: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    order = np.argsort(-scores, kind="mergesort")
    labels = labels[order]
    scores = scores[order]
    tps = np.cumsum(labels)
    fps = np.cumsum(1 - labels)
    tpr = tps / max(labels.sum(), 1)
    fpr = fps / max((1 - labels).sum(), 1)
    fpr = np.concatenate([[0.0], fpr])
    tpr = np.concatenate([[0.0], tpr])
    thr = np.concatenate([[np.inf], scores])
    return fpr, tpr, thr


def fpr_at_tpr(
    known_signals: np.ndarray, unknown_signals: np.ndarray, target_tpr: float = 0.95
) -> float | None:
    """FPR when TPR on unknowns >= target_tpr (threshold set on -signal)."""
    if len(known_signals) == 0 or len(unknown_signals) == 0:
        return None
    fpr, tpr, _ = roc_curve_unknown_positive(known_signals, unknown_signals)
    # first index where tpr >= target
    idx = np.where(tpr >= target_tpr - 1e-12)[0]
    if len(idx) == 0:
        return None
    return float(fpr[idx[0]])


def open_set_metrics(preds: pd.DataFrame, signal_col: str = "top1_sim") -> dict[str, Any]:
    known = preds[~preds["is_unknown"]][signal_col].astype(float).to_numpy()
    unknown = preds[preds["is_unknown"]][signal_col].astype(float).to_numpy()
    return {
        "n_known": int(len(known)),
        "n_unknown": int(len(unknown)),
        "auroc": auroc_unknown_positive(known, unknown),
        "fpr_at_95tpr": fpr_at_tpr(known, unknown, 0.95),
    }


# ------------------------------------------------------------------ selective prediction
def risk_coverage_curve(conf: np.ndarray, correct: np.ndarray) -> dict[str, np.ndarray]:
    conf = np.asarray(conf, dtype=float)
    correct = np.asarray(correct, dtype=bool)
    n = len(conf)
    if n == 0:
        return {"coverage": np.array([]), "risk": np.array([])}
    order = np.argsort(-conf, kind="mergesort")
    c_sorted = correct[order]
    cov = np.arange(1, n + 1) / n
    acc = np.cumsum(c_sorted) / np.arange(1, n + 1)
    risk = 1.0 - acc
    return {"coverage": np.concatenate([[0.0], cov]), "risk": np.concatenate([[0.0], risk])}


def aurc(conf: np.ndarray, correct: np.ndarray) -> float | None:
    rc = risk_coverage_curve(conf, correct)
    cov, risk = rc["coverage"], rc["risk"]
    if len(cov) < 2:
        return None
    return float(np.trapezoid(risk, cov))


def accuracy_at_coverage(conf: np.ndarray, correct: np.ndarray, coverage: float) -> float | None:
    conf = np.asarray(conf, dtype=float)
    correct = np.asarray(correct, dtype=bool)
    n = len(conf)
    if n == 0:
        return None
    k = max(1, min(n, int(math.ceil(coverage * n))))
    order = np.argsort(-conf, kind="mergesort")
    return float(correct[order[:k]].mean())


def selective_metrics(
    preds: pd.DataFrame, signal_col: str, taus: list[float] | None = None
) -> dict[str, Any]:
    """Cohort = all queries (known + unknown). correct: known & top1==truth; unknown always wrong."""
    conf = preds[signal_col].astype(float).to_numpy()
    is_unknown = preds["is_unknown"].astype(bool).to_numpy()
    top1 = preds["top1"].astype(str).to_numpy()
    truth = preds["identity"].astype(str).to_numpy()
    correct = (~is_unknown) & (top1 == truth)
    out: dict[str, Any] = {
        "n_queries": int(len(preds)),
        "aurc": aurc(conf, correct),
        "acc_at_cov_50": accuracy_at_coverage(conf, correct, 0.50),
        "acc_at_cov_70": accuracy_at_coverage(conf, correct, 0.70),
        "acc_at_cov_90": accuracy_at_coverage(conf, correct, 0.90),
    }
    for tau in taus or []:
        acc_mask = conf >= tau
        cov = float(acc_mask.mean()) if len(conf) else 0.0
        prec = float(correct[acc_mask].mean()) if acc_mask.any() else None
        out[f"tau_{tau:.4f}"] = {
            "tau": float(tau),
            "coverage": cov,
            "accepted_precision": prec,
            "n_accepted": int(acc_mask.sum()),
        }
    return out


def threshold_for_target_precision(
    conf: np.ndarray,
    correct: np.ndarray,
    is_unknown: np.ndarray,
    target_precision: float = 0.90,
) -> dict[str, Any]:
    """Smallest threshold maximizing coverage s.t. accepted precision >= target.

    Accepted precision counts accepted known-correct / accepted (accepted unknown = wrong).
    Returns the chosen tau, precision, coverage and unknown rejection rate.
    """
    conf = np.asarray(conf, dtype=float)
    correct = np.asarray(correct, dtype=bool)
    is_unknown = np.asarray(is_unknown, dtype=bool)
    n = len(conf)
    if n == 0:
        return {"tau": None, "precision": None, "coverage": 0.0, "unknown_rejection": None}
    uniq = np.unique(np.round(conf, 6))  # ascending: lowest tau = highest coverage
    best = None
    for tau in uniq:
        mask = conf >= tau
        k = int(mask.sum())
        if k == 0:
            continue
        prec = float(correct[mask].mean())
        cov = k / n
        if prec >= target_precision:
            best = {
                "tau": float(tau),
                "precision": prec,
                "coverage": float(cov),
                "n_accepted": k,
                "unknown_rejection": float((~mask & is_unknown).sum() / max(is_unknown.sum(), 1)),
            }
            break
    if best is None:
        # target infeasible: return the highest threshold (best achievable precision)
        best = None
        for tau in uniq[::-1]:
            mask = conf >= tau
            k = int(mask.sum())
            if k == 0:
                continue
            prec = float(correct[mask].mean())
            cov = k / n
            if best is None or prec > best["precision"]:
                best = {
                    "tau": float(tau),
                    "precision": prec,
                    "coverage": float(cov),
                    "n_accepted": k,
                    "unknown_rejection": float((~mask & is_unknown).sum() / max(is_unknown.sum(), 1)),
                }
        if best is None:
            return {
                "tau": float(uniq.max()),
                "precision": None,
                "coverage": 0.0,
                "n_accepted": 0,
                "unknown_rejection": 1.0,
                "target_met": False,
            }
        best["target_met"] = False
        return best
    best["target_met"] = True
    return best


# ------------------------------------------------------------------ bootstrap
def cluster_bootstrap(
    df: pd.DataFrame,
    metric_fn: Callable[[pd.DataFrame], float | None],
    cluster_col: str = "identity",
    n_boot: int = 1000,
    ci: float = 0.95,
    seed: int = 12345,
) -> dict[str, Any]:
    """Resample clusters (identities) with replacement; compute percentile CI."""
    point = metric_fn(df)
    rng = np.random.default_rng(seed)
    clusters = df[cluster_col].dropna().unique()
    groups = {c: df[df[cluster_col] == c] for c in clusters}
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(clusters, size=len(clusters), replace=True)
        sample = pd.concat([groups[c] for c in pick], ignore_index=True)
        v = metric_fn(sample)
        if v is not None and not (isinstance(v, float) and math.isnan(v)):
            vals.append(v)
    if not vals:
        return {"point": point, "ci_low": None, "ci_high": None, "n_boot": 0}
    lo = float(np.percentile(vals, (1 - ci) / 2 * 100))
    hi = float(np.percentile(vals, (1 + ci) / 2 * 100))
    return {"point": point, "ci_low": lo, "ci_high": hi, "n_boot": len(vals), "ci": ci}


def paired_bootstrap_diff(
    df: pd.DataFrame,
    metric_a: Callable[[pd.DataFrame], float | None],
    metric_b: Callable[[pd.DataFrame], float | None],
    cluster_col: str = "identity",
    n_boot: int = 1000,
    ci: float = 0.95,
    seed: int = 12345,
) -> dict[str, Any]:
    """Paired identity-cluster bootstrap for metric_a - metric_b."""
    a, b = metric_a(df), metric_b(df)
    diff_point = None if a is None or b is None else float(a - b)
    rng = np.random.default_rng(seed)
    clusters = df[cluster_col].dropna().unique()
    groups = {c: df[df[cluster_col] == c] for c in clusters}
    diffs = []
    for _ in range(n_boot):
        pick = rng.choice(clusters, size=len(clusters), replace=True)
        sample = pd.concat([groups[c] for c in pick], ignore_index=True)
        va, vb = metric_a(sample), metric_b(sample)
        if va is None or vb is None or math.isnan(va) or math.isnan(vb):
            continue
        diffs.append(va - vb)
    if not diffs:
        return {"diff": diff_point, "ci_low": None, "ci_high": None, "n_boot": 0}
    return {
        "diff": diff_point,
        "ci_low": float(np.percentile(diffs, (1 - ci) / 2 * 100)),
        "ci_high": float(np.percentile(diffs, (1 + ci) / 2 * 100)),
        "p_gt_0": float(np.mean(np.array(diffs) > 0)),
        "n_boot": len(diffs),
    }
