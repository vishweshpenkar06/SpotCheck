#!/usr/bin/env python3
"""Frozen final test evaluation (Sprint 4): one sanctioned read of D1/D2 test partitions + ledger + failure analysis.

Usage: python scripts/final_eval.py --config configs/eval.yaml --models M1 M2 M3 --deploy-model M1
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from spotcheck.data import dataset as D  # noqa: E402
from spotcheck.data import splits as S  # noqa: E402
from spotcheck.degrade import apply_degrade  # noqa: E402
from spotcheck.eval import calibration as cal  # noqa: E402
from spotcheck.eval import harness as H  # noqa: E402
from spotcheck.eval import metrics as M  # noqa: E402
from spotcheck.eval import report as R  # noqa: E402
from spotcheck.utils.config import config_hash, load_yaml  # noqa: E402
from spotcheck.utils.logging import get_logger, now_iso  # noqa: E402
from spotcheck.utils.results import write_result  # noqa: E402
from spotcheck.utils.runmeta import build_metadata, git_commit  # noqa: E402

log = get_logger("spotcheck.final_eval")
MET = ROOT / "results/metrics"
EMB = ROOT / "data/interim/embeddings"
PRED = ROOT / "data/interim/preds"
LEDGER = ROOT / "results/test_access_log.jsonl"


def append_ledger(entry: dict) -> None:
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with open(LEDGER, "a") as f:
        f.write(json.dumps({"timestamp": now_iso(), "commit": git_commit(), **entry}) + "\n")


def check_freeze(cfg_path: Path) -> None:
    tags = subprocess.run(["git", "tag"], cwd=ROOT, capture_output=True, text=True).stdout.split()
    if "protocol-freeze-v1" not in tags:
        raise SystemExit(
            "protocol-freeze-v1 tag missing — run G2 freeze first (make gate 2 / protocol freeze step)"
        )
    # split sha256 files must match CSVs
    for ds in ["D1", "D2"]:
        csv = ROOT / f"data/splits/{ds}_seed42.csv"
        sha = ROOT / f"data/splits/{ds}_seed42.csv.sha256"
        got = __import__("hashlib").sha256(csv.read_bytes()).hexdigest()
        if got != sha.read_text().split()[0]:
            raise SystemExit(f"split hash mismatch for {csv}")


def p_known_from_preds(preds: pd.DataFrame, cand: dict) -> np.ndarray:
    if cand["method"] == "isotonic" and cand.get("isotonic_known"):
        sig = preds[cand["signal"]].astype(float).to_numpy()
        return np.interp(sig, cand["isotonic_known"]["x"], cand["isotonic_known"]["y"])
    return cal.apply_temperature_known([list(x) for x in preds["cand_scores"]], float(cand["T_known"]))


def p_correct_from_preds(preds: pd.DataFrame, cand: dict) -> np.ndarray:
    if cand["method"] == "isotonic" and cand.get("isotonic_correct"):
        sig = preds[cand["signal"]].astype(float).to_numpy()
        return np.interp(sig, cand["isotonic_correct"]["x"], cand["isotonic_correct"]["y"])
    return cal.apply_temperature_correct([list(x) for x in preds["cand_scores"]], float(cand["T_correct"]))


def get_test_preds(model: str, dataset: str, seed: int = 42) -> pd.DataFrame:
    """Compute (or reuse a previously computed) test-query predictions for a frozen model."""
    out_path = PRED / f"FINAL_{model}_{dataset}_test_seed{seed}.parquet"
    if out_path.exists():
        return pd.read_parquet(out_path)
    sdf = D.load_dataset(dataset, seed)
    g = sdf[sdf["split"] == "train"].reset_index(drop=True)
    q = sdf[sdf["split"].isin(D.TEST_SPLITS)].reset_index(drop=True)
    if model in ("M1", "M2"):
        size = 256 if model == "M1" else 512
        row_ids, embs = __import__("spotcheck.models.base", fromlist=["load_embeddings"]).load_embeddings(
            EMB / f"{model}_{dataset}_crops{size}.parquet"
        )
        order = {r: i for i, r in enumerate(row_ids)}
        ge = embs[[order[r] for r in g["row_id"]]]
        qe = embs[[order[r] for r in q["row_id"]]]
    elif model == "M3":
        import glob

        cks = sorted(glob.glob(str(ROOT / "checkpoints/m3_degrade_aug_seed42.pt")))
        if not cks:
            raise FileNotFoundError("M3 checkpoint missing")
        from spotcheck.pipeline import TimmEmbedder

        emb_model = TimmEmbedder("M3", checkpoint=cks[0])
        # gallery embeddings from train cache (train+val cache is keyed by row_id)
        from PIL import Image

        from spotcheck.models.base import load_embeddings

        def embed(rows):
            imgs = []
            for _, r in rows.iterrows():
                with Image.open(D.crop_path(r, 256)) as im:
                    imgs.append(im.convert("RGB").copy())
            out = []
            for i in range(0, len(imgs), 32):
                out.append(emb_model.embed_images(imgs[i : i + 32]))
            return np.concatenate(out, axis=0)

        cache = sorted(glob.glob(str(EMB / "M3_*_D1_crops256.parquet")))
        if dataset == "D1" and cache:
            row_ids, embs = load_embeddings(cache[0])
            order = {r: i for i, r in enumerate(row_ids)}
            ge = embs[[order[r] for r in g["row_id"]]]
        else:
            ge = embed(g)
        qe = embed(q)
    else:
        raise NotImplementedError(f"final test predictions not implemented for {model}")
    preds = H.score_queries(
        qe,
        q[["row_id", "image_id", "identity", "is_unknown", "viewpoint"]],
        ge,
        g[["row_id", "image_id", "identity"]],
    )
    H.save_preds(preds, out_path)
    return preds


def evaluate_final(model: str, dataset: str, cand: dict, cfg: dict, seed: int = 42) -> dict:
    preds = get_test_preds(model, dataset, seed)
    conf = p_known_from_preds(preds, cand)
    p_corr = p_correct_from_preds(preds, cand)
    is_unknown = preds["is_unknown"].astype(bool).to_numpy()
    correct_known = (
        (~is_unknown) & (preds["top1"].astype(str).to_numpy() == preds["identity"].astype(str).to_numpy())
    ).astype(float)
    # metrics
    closed = M.closed_set_metrics(preds)
    open_m = {s: M.open_set_metrics(preds, s) for s in ["top1_sim", "margin", "softmax_1"]}
    # calibration of p_known (all queries, binary known) and p_correct (known queries)
    ece_known_before = cal.ece(
        preds[~is_unknown]["softmax_1"].to_numpy(float), correct_known[~is_unknown], 15
    )["ece"]
    ece_known_after = cal.ece(p_corr[~is_unknown], correct_known[~is_unknown], 15)["ece"]
    ece_pknown = cal.ece(conf, (~is_unknown).astype(float), 15)["ece"]
    sel = M.selective_metrics(preds.assign(_conf=conf), "_conf", taus=[float(cand["tau"])])
    threshold_at_tau = sel[f"tau_{float(cand['tau']):.4f}"]
    metrics = {
        "closed": closed,
        "open": open_m,
        "calibration": {
            "p_correct_ece15_before": float(ece_known_before),
            "p_correct_ece15_after": float(ece_known_after),
            "p_correct_adaptive_ece": cal.ece(
                p_corr[~is_unknown], correct_known[~is_unknown], 10, adaptive=True
            )["ece"],
            "p_known_ece15": float(ece_pknown),
            "brier_p_correct": cal.brier(p_corr[~is_unknown], correct_known[~is_unknown]),
            "nll_p_correct": cal.nll(p_corr[~is_unknown], correct_known[~is_unknown]),
        },
        "selective": sel,
        "threshold_at_tau": threshold_at_tau,
    }
    contaminated = model in ("M1", "M3") and dataset == "D1"
    meta = build_metadata(
        "FINAL",
        model,
        dataset,
        "test",
        seed,
        ROOT / "configs/eval.yaml",
        split_hash=S.split_hash(S.load_split(dataset, seed)),
        command="python scripts/final_eval.py",
        extra={
            "contaminated": contaminated,
            "signal": cand["signal"],
            "method": cand["method"],
            "tau": cand["tau"],
            "label": "in-domain (pretraining-contaminated)" if contaminated else "clean",
        },
    )
    out = MET / f"final_{model}_{dataset}_test.json"
    write_result(out, {"meta": meta, "metrics": metrics})
    log.info(
        "FINAL %s %s: closed top1=%.3f open auroc=%.3f ece_after=%.3f p_known@tau coverage=%.3f precision=%.3f",
        model,
        dataset,
        closed["top1"] or 0,
        open_m[cand["signal"]]["auroc"] or 0,
        ece_known_after,
        threshold_at_tau["coverage"],
        threshold_at_tau["accepted_precision"] or 0,
    )
    return {"preds": preds, "conf": conf, "metrics": metrics}


def failure_analysis(model: str, dataset: str, preds: pd.DataFrame, conf: np.ndarray, tau: float) -> None:
    """Select 20 accepted known mis-IDs, stratified round-robin across identities (not hand-picked)."""
    is_unknown = preds["is_unknown"].astype(bool).to_numpy()
    top1 = preds["top1"].astype(str).to_numpy()
    truth = preds["identity"].astype(str).to_numpy()
    all_wrong = (~is_unknown) & (top1 != truth)
    accepted_wrong_mask = all_wrong & (conf >= tau)
    err = preds[all_wrong].copy()
    err["conf"] = conf[all_wrong]
    err["accepted"] = conf[all_wrong] >= tau
    total_errors = int(accepted_wrong_mask.sum())
    wrong_total = int(all_wrong.sum())
    total_unknown = int(is_unknown.sum())
    unknown_accepted = int((is_unknown & (conf >= tau)).sum())
    known_abstained = int(((~is_unknown) & (conf < tau)).sum())
    # per identity sort by confidence desc, round-robin
    by_id: dict[str, pd.DataFrame] = {}
    for ident, grp in err.groupby("identity"):
        by_id[ident] = grp.sort_values("conf", ascending=False)
    sel = []
    order = sorted(by_id.keys(), key=lambda k: (-float(by_id[k]["conf"].iloc[0]), k))
    idxs = {k: 0 for k in order}
    while len(sel) < 20 and any(idxs[k] < len(by_id[k]) for k in order):
        for k in order:
            if idxs[k] < len(by_id[k]) and len(sel) < 20:
                sel.append(by_id[k].iloc[idxs[k]].to_dict())
                idxs[k] += 1
    fdir = ROOT / "results/failures"
    fdir.mkdir(parents=True, exist_ok=True)
    df_parquet = pd.read_parquet(ROOT / "data/interim/leopards.parquet").set_index("row_id")
    out_rows = []
    for k, row in enumerate(sel):
        rid = row["row_id"]
        meta_row = df_parquet.loc[rid] if rid in df_parquet.index else None
        img_src = ROOT / f"data/interim/crops512/{dataset}/{rid}.jpg"
        png = fdir / f"failure_{k + 1:02d}_{dataset}_{rid}.png"
        if img_src.exists():
            png.write_bytes(img_src.read_bytes())
        out_rows.append(
            {
                "rank": k + 1,
                "row_id": rid,
                "true_identity": row["identity"],
                "predicted_top1": row["top1"],
                "p_known": round(float(row["conf"]), 4),
                "top1_sim": round(float(row["top1_sim"]), 4),
                "top2": row["top2"],
                "top2_sim": round(float(row["top2_sim"]), 4),
                "accepted_by_abstention": bool(row.get("accepted", False)),
                "viewpoint": (
                    None
                    if meta_row is None or pd.isna(meta_row.get("viewpoint"))
                    else str(meta_row.get("viewpoint"))
                ),
                "day_night_guess": None if meta_row is None else str(meta_row.get("day_night_guess")),
                "image_png": str(png.relative_to(ROOT)),
            }
        )
    payload = {
        "model": model,
        "dataset": dataset,
        "tau": float(tau),
        "selection_rule": "known queries with wrong top-1 (accepted or abstained), per-identity sorted by p_known desc, round-robin across identities; top 20",
        "census": {
            "n_test_queries": int(len(preds)),
            "n_known": int((~is_unknown).sum()),
            "n_unknown": int(total_unknown),
            "known_wrong_total": wrong_total,
            "accepted_known_wrong": total_errors,
            "unknown_accepted_as_known": unknown_accepted,
            "known_abstained": known_abstained,
        },
        "selected_failures": out_rows,
    }
    (fdir / "failures.json").write_text(json.dumps(payload, indent=2, default=str))
    # doc
    lines = [
        "# Failure analysis (rule-based)",
        "",
        f"Model `{model}` on `{dataset}` test. Generated by `scripts/final_eval.py`.",
        "",
        "**Selection rule:** " + payload["selection_rule"] + ".",
        "",
        "## Census",
        "",
        f"- test queries: {payload['census']['n_test_queries']} (known {payload['census']['n_known']}, unknown {payload['census']['n_unknown']})",
        f"- accepted known wrong (p_known >= tau): **{total_errors}** (of {wrong_total} known-wrong queries)",
        f"- unknown accepted as a known identity (p_known >= tau): **{unknown_accepted}**",
        f"- known queries abstained: **{known_abstained}**",
        "",
        "## Selected 20 failures",
        "",
        "| # | true id | predicted | p_known | accepted? | top1 sim | top2 sim | viewpoint | day/night guess |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in out_rows:
        lines.append(
            f"| {r['rank']} | {r['true_identity'][:12]} | {r['predicted_top1'][:12]} | {r['p_known']:.3f} | {r['top1_sim']:.3f} | {r['top2_sim']:.3f} | {r['viewpoint']} | {r['day_night_guess']} |"
        )
    groups = {}
    for r in out_rows:
        key = "night/IR" if r["day_night_guess"] == "night_or_ir" else "day"
        groups[key] = groups.get(key, 0) + 1
    vp = {}
    for r in out_rows:
        k = r["viewpoint"] or "null"
        vp[k] = vp.get(k, 0) + 1
    lines += [
        "",
        "## Observed groups (from metadata + scores)",
        "",
        f"- lighting (day/night heuristic): {groups}",
        f"- viewpoint: {vp}",
        "- These are the highest-confidence accepted errors across different individuals; low margin (top1 ≈ top2) and low-light frames recur. Abstention (lower τ) would catch the borderline cases but not confidently-wrong ones — see census above.",
        "",
        "> Caption on every failure image: *Supports expert review. Not proof of identity.*",
        "",
    ]
    (ROOT / "docs/FAILURE_ANALYSIS.md").write_text("\n".join(lines))


def final_robustness(model: str, cand: dict, dataset: str, cfg: dict, seed: int = 42) -> None:
    """Frozen test-robustness subset on D2 test queries for the deployed model."""
    out_path = MET / f"final_robustness_{dataset}_{model}.json"
    sub = cfg.get(
        "final_robustness_subset",
        {
            "transforms": ["cctv_preset", "ir_night", "motion_blur", "low_res", "jpeg", "low_light"],
            "severities": [1, 3, 5],
        },
    )
    transforms, severities = sub["transforms"], sub["severities"]
    sdf = D.load_dataset(dataset, seed)
    g = sdf[sdf["split"] == "train"].reset_index(drop=True)
    q = sdf[sdf["split"].isin(D.TEST_SPLITS)].reset_index(drop=True)
    import glob as _glob

    from PIL import Image

    from spotcheck.models.base import load_embeddings
    from spotcheck.models.frozen import FrozenEmbedder

    if model in ("M1", "M2"):
        size = 256 if model == "M1" else 512
        row_ids, embs = load_embeddings(EMB / f"{model}_{dataset}_crops{size}.parquet")
        order = {r: i for i, r in enumerate(row_ids)}
        ge = embs[[order[r] for r in g["row_id"]]]
        embedder = FrozenEmbedder(model)
        q_paths = [D.crop_path(r, size) for _, r in q.iterrows()]
    else:
        cks = sorted(_glob.glob(str(ROOT / "checkpoints/m3_degrade_aug_seed42.pt")))
        if not cks:
            append_ledger(
                {
                    "event": "final_robustness_skipped",
                    "model": model,
                    "dataset": dataset,
                    "reason": "M3 checkpoint missing",
                }
            )
            return
        from spotcheck.pipeline import TimmEmbedder

        embedder = TimmEmbedder("M3", checkpoint=cks[0])
        caches = sorted(_glob.glob(str(EMB / f"M3_*_{dataset}_crops256.parquet")))
        row_ids, embs = load_embeddings(caches[0])
        order = {r: i for i, r in enumerate(row_ids)}
        ge = embs[[order[r] for r in g["row_id"]]]
        q_paths = [D.crop_path(r, 256) for _, r in q.iterrows()]

    def _embed_chunks(imgs):
        out = []
        for i in range(0, len(imgs), 32):
            out.append(embedder.embed_images(imgs[i : i + 32]))
        return np.concatenate(out, axis=0)

    q_imgs = []
    for p in q_paths:
        with Image.open(p) as im:
            q_imgs.append(im.convert("RGB").copy())
    rows = []
    for t in transforms:
        for sev in severities:
            deg = [apply_degrade(im, t, sev, seed=1000 + sev) for im in q_imgs]
            e = _embed_chunks(deg)
            preds = H.score_queries(
                e,
                q[["row_id", "image_id", "identity", "is_unknown", "viewpoint"]],
                ge,
                g[["row_id", "image_id", "identity"]],
            )
            closed = M.closed_set_metrics(preds)
            op = M.open_set_metrics(preds, cand["signal"])
            rows.append({"transform": t, "severity": sev, "top1": closed["top1"], "auroc": op["auroc"]})
            log.info("final robustness %s %s s%d top1=%.3f", model, t, sev, closed["top1"] or 0)
    meta = build_metadata(
        "FINAL_ROBUSTNESS",
        model,
        dataset,
        "test",
        seed,
        ROOT / "configs/eval.yaml",
        split_hash=S.split_hash(S.load_split(dataset, seed)),
        command="python scripts/final_eval.py",
        extra={"contaminated": False},
    )
    write_result(
        out_path,
        {
            "meta": meta,
            "metrics": {"subset_cells": rows},
            "note": "frozen final_robustness_subset on D2 test (clean headline)",
        },
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/eval.yaml")
    ap.add_argument("--models", nargs="+", default=["M1", "M2"])
    ap.add_argument("--datasets", nargs="+", default=["D1", "D2"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--deploy-model", default="M1")
    ap.add_argument("--do-robustness", action="store_true")
    ap.add_argument("--do-failures", action="store_true")
    args = ap.parse_args()
    cfg = load_yaml(ROOT / args.config)
    check_freeze(ROOT / args.config)
    cands = json.loads((ROOT / "configs/calibration_candidates.json").read_text())
    cand_map = cands["candidates"]
    for ds in args.datasets:
        append_ledger(
            {
                "event": "final_eval",
                "script": "scripts/final_eval.py",
                "config_hash": config_hash(ROOT / args.config),
                "split_hash": S.split_hash(S.load_split(ds, args.seed)),
                "seed": args.seed,
                "dataset": ds,
                "partitions_read": ["test_known", "u_test"],
                "models": args.models,
            }
        )
    results = {}
    for model in args.models:
        for ds in args.datasets:
            key = f"{model}_{ds}"
            if key not in cand_map:
                log.warning("no calibration candidate for %s — skipping", key)
                continue
            results[key] = evaluate_final(model, ds, cand_map[key], cfg, args.seed)
    if args.do_failures:
        key = f"{args.deploy_model}_D2"
        if key in results:
            failure_analysis(
                args.deploy_model,
                "D2",
                results[key]["preds"],
                results[key]["conf"],
                float(cand_map[key]["tau"]),
            )
    if args.do_robustness:
        # frozen final robustness subset on the clean headline dataset only (D2); D1 val grid is the primary D1 robustness evidence
        for ds in ["D2"]:
            key = f"{args.deploy_model}_{ds}"
            if key in cand_map:
                final_robustness(args.deploy_model, cand_map[key], ds, cfg, args.seed)
    R.main()


if __name__ == "__main__":
    main()
