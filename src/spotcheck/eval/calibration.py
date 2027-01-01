"""Calibration metrics and fitting (temperature scaling over candidate scores; isotonic regression).

Two confidence targets are kept separate:
* `p_known`   — probability the query's animal is present in the gallery (drives abstention).
* `p_correct` — probability the top-1 identity is correct (closed-set calibration).
"""

from __future__ import annotations

from typing import Any

import numpy as np


# ------------------------------------------------------------------ basic metrics
def ece(conf: np.ndarray, correct: np.ndarray, n_bins: int = 15, adaptive: bool = False) -> dict[str, Any]:
    """Expected Calibration Error (equal-width bins by default; adaptive = equal-count bins)."""
    conf = np.asarray(conf, dtype=float)
    correct = np.asarray(correct, dtype=float)
    if len(conf) == 0:
        return {"ece": None, "bins": []}
    conf = np.clip(conf, 0.0, 1.0)
    if adaptive:
        qs = np.linspace(0, 1, n_bins + 1)
        edges = np.unique(np.quantile(conf, qs))
        if len(edges) < 2:
            edges = np.array([0.0, 1.0])
    else:
        edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins = []
    total = len(conf)
    ece_val = 0.0
    for i in range(len(edges) - 1):
        lo, hi = edges[i], edges[i + 1]
        if i == len(edges) - 2:
            mask = (conf >= lo) & (conf <= hi)
        else:
            mask = (conf >= lo) & (conf < hi)
        n = int(mask.sum())
        if n == 0:
            bins.append({"lo": float(lo), "hi": float(hi), "n": 0, "conf": None, "acc": None})
            continue
        c = float(conf[mask].mean())
        a = float(correct[mask].mean())
        ece_val += (n / total) * abs(a - c)
        bins.append({"lo": float(lo), "hi": float(hi), "n": n, "conf": c, "acc": a})
    return {
        "ece": float(ece_val),
        "bins": bins,
        "n_bins": len(edges) - 1,
        "adaptive": adaptive,
        "n": int(total),
    }


def brier(conf: np.ndarray, correct: np.ndarray) -> float | None:
    if len(conf) == 0:
        return None
    return float(np.mean((np.asarray(conf, float) - np.asarray(correct, float)) ** 2))


def nll(conf: np.ndarray, correct: np.ndarray, eps: float = 1e-6) -> float | None:
    if len(conf) == 0:
        return None
    p = np.clip(np.asarray(conf, float), eps, 1 - eps)
    y = np.asarray(correct, float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


# ------------------------------------------------------------------ softmax / temperature
def softmax(scores: np.ndarray | list[float], T: float = 1.0) -> np.ndarray:
    s = np.asarray(scores, dtype=float) / max(T, 1e-6)
    s = s - np.max(s)
    e = np.exp(s)
    return e / e.sum()


def max_softmax(scores: np.ndarray | list[float], T: float = 1.0) -> float:
    if scores is None or len(scores) == 0:
        return 0.0
    return float(softmax(scores, T).max())


def fit_temperature_known(
    cand_scores: list, y_known: np.ndarray, grid: np.ndarray | None = None
) -> dict[str, Any]:
    """Fit T for p_known = max softmax(candidate scores / T) minimizing val BCE."""
    grid = grid if grid is not None else np.geomspace(0.01, 2.0, 60)
    y = np.asarray(y_known, dtype=float)
    best_T, best_bce = 1.0, float("inf")
    for T in grid:
        p = np.clip([max_softmax(s, T) for s in cand_scores], 1e-6, 1 - 1e-6)
        bce = float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
        if bce < best_bce:
            best_T, best_bce = float(T), bce
    return {"T": best_T, "bce": best_bce}


def fit_temperature_correct(
    cand_scores: list, true_idx: np.ndarray, grid: np.ndarray | None = None
) -> dict[str, Any]:
    """Fit T for p_correct = softmax(candidate scores / T)[top1] minimizing NLL of true class.

    true_idx[i] is the index of the true identity in cand_scores[i] (or -1 if missing).
    """
    grid = grid if grid is not None else np.geomspace(0.01, 2.0, 60)
    ys = np.asarray(true_idx, dtype=int)
    valid = np.where(ys >= 0)[0]
    best_T, best_nll = 1.0, float("inf")
    for T in grid:
        losses = []
        for i in valid:
            p = softmax(cand_scores[i], T)
            losses.append(-np.log(max(p[ys[i]], 1e-12)))
        v = float(np.mean(losses)) if losses else float("inf")
        if v < best_nll:
            best_T, best_nll = float(T), v
    return {"T": best_T, "nll_true_class": best_nll, "n": int(len(valid))}


def apply_temperature_known(cand_scores: list, T: float) -> np.ndarray:
    return np.array([max_softmax(s, T) for s in cand_scores], dtype=float)


def apply_temperature_correct(cand_scores: list, T: float) -> np.ndarray:
    return np.array([max_softmax(s, T) for s in cand_scores], dtype=float)


# ------------------------------------------------------------------ isotonic
def fit_isotonic(scores: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    from sklearn.isotonic import IsotonicRegression

    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels, dtype=float)
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
    iso.fit(s, y)
    return {"x": iso.X_thresholds_.tolist(), "y": iso.y_thresholds_.tolist()}


def apply_isotonic(model: dict[str, Any], scores: np.ndarray) -> np.ndarray:
    x = np.asarray(model["x"], dtype=float)
    y = np.asarray(model["y"], dtype=float)
    return np.interp(np.asarray(scores, dtype=float), x, y)


def isotonic_cv_ece(
    scores: np.ndarray, labels: np.ndarray, n_bins: int = 15, k: int = 5, seed: int = 42
) -> float | None:
    """K-fold out-of-fold isotonic calibration ECE on validation (overfit check)."""
    from sklearn.isotonic import IsotonicRegression

    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels, dtype=float)
    n = len(s)
    if n < k * 2:
        return None
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    folds = np.array_split(idx, k)
    preds = np.zeros(n)
    for f in range(k):
        val = folds[f]
        tr = np.concatenate([folds[j] for j in range(k) if j != f])
        iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip")
        iso.fit(s[tr], y[tr])
        preds[val] = iso.predict(s[val])
    return float(ece(preds, y, n_bins=n_bins)["ece"])
