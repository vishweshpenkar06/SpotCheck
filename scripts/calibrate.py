#!/usr/bin/env python3
"""Sprint 4 — E6 (confidence signal), E7 (calibration), E8 (selective prediction), thresholds — validation only.

Writes:
  results/metrics/E6_confidence_signals_val.json
  results/metrics/E7_calibration_val.json
  results/metrics/E8_selective_val.json
  configs/calibration_candidates.json   (per model × dataset: calibrators + tau)
  configs/calibration.json              (deployed default = chosen embedder on D2)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from spotcheck.data import splits as S  # noqa: E402
from spotcheck.eval import calibration as cal  # noqa: E402
from spotcheck.eval import metrics as M  # noqa: E402
from spotcheck.utils.config import load_yaml  # noqa: E402
from spotcheck.utils.hashing import sha256_str  # noqa: E402
from spotcheck.utils.logging import now_iso  # noqa: E402
from spotcheck.utils.results import write_result  # noqa: E402
from spotcheck.utils.runmeta import build_metadata  # noqa: E402

PRED_DIR = ROOT / "data/interim/preds"
MET = ROOT / "results/metrics"
SIGNALS = ["top1_sim", "margin", "softmax_1"]


def find_preds(model: str, dataset: str, seed: int = 42) -> tuple[Path, pd.DataFrame] | None:
    pats = [
        f"E2_{model}_{dataset}_val_seed{seed}.parquet",
        f"M3_{model}_{dataset}_val_seed{seed}.parquet",
        f"FINAL_{model}_{dataset}_val_seed{seed}.parquet",
    ]
    for pat in pats:
        p = PRED_DIR / pat
        if p.exists():
            return p, pd.read_parquet(p)
    return None


def true_index(preds: pd.DataFrame) -> np.ndarray:
    out = []
    for row in preds.itertuples():
        try:
            out.append(list(row.cand_ids).index(str(row.identity)))
        except Exception:
            out.append(-1)
    return np.array(out, dtype=int)


def eval_signal(preds: pd.DataFrame, sig: str) -> dict:
    return M.open_set_metrics(preds, sig)


def calibrate_model_dataset(preds: pd.DataFrame, sig: str) -> dict:
    cand_scores = [list(x) for x in preds["cand_scores"]]
    is_unknown = preds["is_unknown"].astype(bool).to_numpy()
    y_known = (~is_unknown).astype(float)
    correct = (
        (~is_unknown) & (preds["top1"].astype(str).to_numpy() == preds["identity"].astype(str).to_numpy())
    ).astype(float)
    # temperature scaling
    tk = cal.fit_temperature_known(cand_scores, y_known)
    tidx = true_index(preds[~is_unknown])
    cand_known = [cand_scores[i] for i in np.where(~is_unknown)[0]]
    tc = cal.fit_temperature_correct(cand_known, tidx)
    p_known_T = cal.apply_temperature_known(cand_scores, tk["T"])
    p_correct_T_all = cal.apply_temperature_correct(cand_scores, tc["T"])
    conf_known_T = p_correct_T_all[~is_unknown]
    corr_known = correct[~is_unknown]
    ece_before = cal.ece(preds[~is_unknown]["softmax_1"].to_numpy(float), corr_known, 15)["ece"]
    ece_after_T = cal.ece(conf_known_T, corr_known, 15)["ece"]
    # isotonic (signal → p_known on all; signal → p_correct on known)
    raw_sig = preds[sig].astype(float).to_numpy()
    iso_known = cal.fit_isotonic(raw_sig, y_known)
    iso_correct = cal.fit_isotonic(raw_sig[~is_unknown], corr_known)
    p_known_iso = cal.apply_isotonic(iso_known, raw_sig)
    p_correct_iso = cal.apply_isotonic(iso_correct, raw_sig[~is_unknown])
    ece_after_iso = cal.ece(p_correct_iso, corr_known, 15)["ece"]
    iso_cv = cal.isotonic_cv_ece(raw_sig[~is_unknown], corr_known, 15, k=5, seed=42)
    temp = {
        "T_known": tk["T"],
        "T_correct": tc["T"],
        "ece_p_correct_before": float(ece_before),
        "ece_p_correct_after": float(ece_after_T),
        "ece_p_known_after": cal.ece(p_known_T, y_known, 15)["ece"],
        "brier_p_correct_after": cal.brier(conf_known_T, corr_known),
        "nll_p_correct_after": cal.nll(conf_known_T, corr_known),
        "ece15_details": cal.ece(conf_known_T, corr_known, 15),
        "ece_adaptive": cal.ece(conf_known_T, corr_known, 10, adaptive=True)["ece"],
    }
    iso = {
        "ece_p_correct_after": float(ece_after_iso),
        "ece_p_correct_cv": iso_cv,
        "ece_p_known_after": cal.ece(p_known_iso, y_known, 15)["ece"],
        "brier_p_correct_after": cal.brier(p_correct_iso, corr_known),
        "nll_p_correct_after": cal.nll(p_correct_iso, corr_known),
        "isotonic_known": iso_known,
        "isotonic_correct": iso_correct,
    }
    return {"signal": sig, "temperature": temp, "isotonic": iso}


def selective_block(preds: pd.DataFrame, conf: np.ndarray, tau: float | None = None) -> dict:
    is_unknown = preds["is_unknown"].astype(bool).to_numpy()
    correct = (~is_unknown) & (
        preds["top1"].astype(str).to_numpy() == preds["identity"].astype(str).to_numpy()
    )
    rc = M.risk_coverage_curve(conf, correct)
    out = {
        "n": int(len(preds)),
        "aurc": M.aurc(conf, correct),
        "accuracy_at_cov_50": M.accuracy_at_coverage(conf, correct, 0.50),
        "accuracy_at_cov_70": M.accuracy_at_coverage(conf, correct, 0.70),
        "accuracy_at_cov_90": M.accuracy_at_coverage(conf, correct, 0.90),
        "curve_coverage": rc["coverage"][:: max(1, len(rc["coverage"]) // 50)].tolist(),
        "curve_risk": rc["risk"][:: max(1, len(rc["risk"]) // 50)].tolist(),
    }
    if tau is not None:
        sel = M.selective_metrics(preds.assign(_conf=conf), "_conf", taus=[tau])
        out["at_tau"] = sel[f"tau_{tau:.4f}"]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/eval.yaml")
    ap.add_argument("--models", nargs="+", default=["M1", "M2"])
    ap.add_argument("--datasets", nargs="+", default=["D1", "D2"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--deploy-model", default=None)
    ap.add_argument("--deploy-dataset", default="D2")
    ap.add_argument("--no-write-deploy", action="store_true")
    args = ap.parse_args()
    cfg = load_yaml(ROOT / args.config)
    target_prec = float(cfg.get("threshold_rule", {}).get("value", 0.90))

    # ---------------- E6: signals on val
    e6: dict = {}
    ranks = {s: [] for s in SIGNALS}
    for model in args.models:
        for ds in args.datasets:
            found = find_preds(model, ds, args.seed)
            if found is None:
                e6[f"{model}_{ds}"] = None
                continue
            _, preds = found
            row = {s: eval_signal(preds, s) for s in SIGNALS}
            e6[f"{model}_{ds}"] = row
    # mean AUROC rank per signal across available model×dataset rows
    for s in SIGNALS:
        vals = []
        for _key, row in e6.items():
            if row and row[s]["auroc"] is not None:
                vals.append(row[s]["auroc"])
        ranks[s] = vals
    mean_auroc = {s: (float(np.mean(v)) if v else None) for s, v in ranks.items()}
    chosen_signal = max(SIGNALS, key=lambda s: mean_auroc[s] if mean_auroc[s] is not None else -1)
    # tie-break by D2 mean if within 0.001
    top = mean_auroc[chosen_signal]
    tied = [
        s
        for s in SIGNALS
        if mean_auroc[s] is not None and top is not None and abs(mean_auroc[s] - top) <= 0.001
    ]
    if len(tied) > 1:
        d2 = {
            s: np.mean(
                [
                    e6[k][s]["auroc"]
                    for k in e6
                    if k.endswith("_D2") and e6[k] and e6[k][s]["auroc"] is not None
                ]
            )
            for s in tied
        }
        chosen_signal = max(tied, key=lambda s: d2.get(s, -1))
    split_hash_all = "sha256:" + sha256_str(
        S.split_hash(S.load_split("D1", args.seed)) + S.split_hash(S.load_split("D2", args.seed))
    )
    meta = build_metadata(
        "E6",
        "ALL",
        "D1+D2",
        "val",
        args.seed,
        ROOT / args.config,
        split_hash=split_hash_all,
        command=" ".join(sys.argv),
    )
    write_result(
        MET / "E6_confidence_signals_val.json",
        {
            "meta": meta,
            "tables": {"per_model_dataset": e6, "mean_auroc": mean_auroc, "chosen_signal": chosen_signal},
        },
    )

    # ---------------- E7 + thresholds + E8 per model×dataset
    e7: dict = {}
    e8: dict = {}
    candidates: dict = {}
    for model in args.models:
        for ds in args.datasets:
            found = find_preds(model, ds, args.seed)
            if found is None:
                continue
            _, preds = found
            cb = calibrate_model_dataset(preds, chosen_signal)
            e7[f"{model}_{ds}"] = cb
            # Method choice (frozen rule): temperature scaling for both targets.
            # Rationale: isotonic reaches ECE 0.0 on its own fitting split but its 5-fold out-of-fold ECE is 0.06-0.11
            # (not clearly better than temperature 0.09-0.17 here) and it produces step/tie artifacts at the abstention
            # threshold (e.g. many val queries tied at p_known=1.0). Isotonic results are kept in E7 for comparison.
            method = "temperature"
            conf = cal.apply_temperature_known(
                [list(x) for x in preds["cand_scores"]], cb["temperature"]["T_known"]
            )
            is_unknown = preds["is_unknown"].astype(bool).to_numpy()
            correct = (~is_unknown) & (
                preds["top1"].astype(str).to_numpy() == preds["identity"].astype(str).to_numpy()
            )
            thr = M.threshold_for_target_precision(conf, correct, is_unknown, target_prec)
            tau = thr["tau"]
            blk = selective_block(preds, conf, tau)
            blk["threshold"] = thr
            blk["method"] = method
            e8[f"{model}_{ds}"] = blk
            candidates[f"{model}_{ds}"] = {
                "model": model,
                "dataset": ds,
                "signal": chosen_signal,
                "method": method,
                "T_known": cb["temperature"]["T_known"],
                "T_correct": cb["temperature"]["T_correct"],
                "isotonic_known": cb["isotonic"]["isotonic_known"] if method == "isotonic" else None,
                "isotonic_correct": cb["isotonic"]["isotonic_correct"] if method == "isotonic" else None,
                "tau": tau,
                "target_precision": target_prec,
                "threshold_rule": thr,
            }
    meta7 = build_metadata(
        "E7",
        "ALL",
        "D1+D2",
        "val",
        args.seed,
        ROOT / args.config,
        split_hash=split_hash_all,
        command=" ".join(sys.argv),
    )
    write_result(
        MET / "E7_calibration_val.json", {"meta": meta7, "tables": e7, "chosen_signal": chosen_signal}
    )
    meta8 = build_metadata(
        "E8",
        "ALL",
        "D1+D2",
        "val",
        args.seed,
        ROOT / args.config,
        split_hash=split_hash_all,
        command=" ".join(sys.argv),
    )
    write_result(MET / "E8_selective_val.json", {"meta": meta8, "tables": e8, "chosen_signal": chosen_signal})
    cand_path = ROOT / "configs/calibration_candidates.json"
    existing_cands = {}
    if cand_path.exists():
        try:
            existing_cands = json.loads(cand_path.read_text()).get("candidates", {})
        except Exception:
            existing_cands = {}
    merged_cands = {**existing_cands, **candidates}
    cand_path.write_text(
        json.dumps(
            {"chosen_signal": chosen_signal, "created": now_iso(), "candidates": merged_cands}, indent=2
        )
    )

    # deployed default calibration (chosen embedder on D2); fallback to first candidate
    deploy_model = args.deploy_model or args.models[0]
    key = f"{deploy_model}_{args.deploy_dataset}"
    if key not in candidates:
        key = sorted(candidates)[0]
    deployed = dict(candidates[key])
    deployed["disclaimer"] = "Research prototype. Assists expert review. Not for enforcement decisions."
    if not args.no_write_deploy:
        (ROOT / "configs/calibration.json").write_text(json.dumps(deployed, indent=2))
    print("chosen_signal:", chosen_signal, "mean AUROC:", mean_auroc)
    for k, v in candidates.items():
        print(
            k,
            "method",
            v["method"],
            "T_known",
            round(v["T_known"], 4),
            "T_correct",
            round(v["T_correct"], 4),
            "tau",
            v["tau"],
            "target_met",
            v["threshold_rule"].get("target_met"),
        )
    print("deployed calibration:", key)


if __name__ == "__main__":
    main()
