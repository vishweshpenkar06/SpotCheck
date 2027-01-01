#!/usr/bin/env python3
"""Frozen final test evaluation for M3D2 (trained on HF LeopardID102 train split) on D2 test — ledgered, once."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from final_eval import append_ledger, check_freeze, p_correct_from_preds, p_known_from_preds  # noqa: E402

from spotcheck.data import dataset as D  # noqa: E402
from spotcheck.data import splits as S  # noqa: E402
from spotcheck.eval import calibration as cal  # noqa: E402
from spotcheck.eval import harness as H  # noqa: E402
from spotcheck.eval import metrics as M  # noqa: E402
from spotcheck.eval import report as R  # noqa: E402
from spotcheck.utils.config import config_hash  # noqa: E402
from spotcheck.utils.results import write_result  # noqa: E402
from spotcheck.utils.runmeta import build_metadata  # noqa: E402

MET = ROOT / "results/metrics"
CKPT = ROOT / "checkpoints/m3d2_seed42.pt"


def embed_rows(emb, rows):
    from PIL import Image

    imgs = []
    for _, r in rows.iterrows():
        with Image.open(D.crop_path(r, 256)) as im:
            imgs.append(im.convert("RGB").copy())
    out = []
    for i in range(0, len(imgs), 32):
        out.append(emb.embed_images(imgs[i : i + 32]))
    return np.concatenate(out, axis=0)


def main() -> None:
    check_freeze(ROOT / "configs/eval.yaml")
    cands = json.loads((ROOT / "configs/calibration_candidates.json").read_text())["candidates"]
    cand = cands["M3D2_D2"]
    split_hash = S.split_hash(S.load_split("D2", 42))
    append_ledger(
        {
            "event": "final_eval",
            "script": "scripts/final_eval_d2trained.py",
            "config_hash": config_hash(ROOT / "configs/eval.yaml"),
            "split_hash": split_hash,
            "seed": 42,
            "dataset": "D2",
            "partitions_read": ["test_known", "u_test"],
            "models": ["M3D2"],
        }
    )
    from spotcheck.pipeline import TimmEmbedder

    emb = TimmEmbedder("M3", checkpoint=CKPT)
    sdf = D.load_dataset("D2", 42)
    g = sdf[sdf["split"] == "train"].reset_index(drop=True)
    q = sdf[sdf["split"].isin(D.TEST_SPLITS)].reset_index(drop=True)
    ge = embed_rows(emb, g)
    qe = embed_rows(emb, q)
    preds = H.score_queries(
        qe,
        q[["row_id", "image_id", "identity", "is_unknown", "viewpoint"]],
        ge,
        g[["row_id", "image_id", "identity"]],
    )
    H.save_preds(preds, ROOT / "data/interim/preds/FINAL_M3D2_D2_test_seed42.parquet")
    conf = p_known_from_preds(preds, cand)
    p_corr = p_correct_from_preds(preds, cand)
    is_unknown = preds["is_unknown"].astype(bool).to_numpy()
    correct_known = (
        (~is_unknown) & (preds["top1"].astype(str).to_numpy() == preds["identity"].astype(str).to_numpy())
    ).astype(float)
    closed = M.closed_set_metrics(preds)
    open_m = {s: M.open_set_metrics(preds, s) for s in ["top1_sim", "margin", "softmax_1"]}
    ece_before = cal.ece(preds[~is_unknown]["softmax_1"].to_numpy(float), correct_known[~is_unknown], 15)[
        "ece"
    ]
    ece_after = cal.ece(p_corr[~is_unknown], correct_known[~is_unknown], 15)["ece"]
    ece_pk = cal.ece(conf, (~is_unknown).astype(float), 15)["ece"]
    sel = M.selective_metrics(preds.assign(_conf=conf), "_conf", taus=[float(cand["tau"])])
    metrics = {
        "closed": closed,
        "open": open_m,
        "calibration": {
            "p_correct_ece15_before": float(ece_before),
            "p_correct_ece15_after": float(ece_after),
            "p_correct_adaptive_ece": cal.ece(
                p_corr[~is_unknown], correct_known[~is_unknown], 10, adaptive=True
            )["ece"],
            "p_known_ece15": float(ece_pk),
            "brier_p_correct": cal.brier(p_corr[~is_unknown], correct_known[~is_unknown]),
            "nll_p_correct": cal.nll(p_corr[~is_unknown], correct_known[~is_unknown]),
        },
        "selective": sel,
        "threshold_at_tau": sel[f"tau_{float(cand['tau']):.4f}"],
    }
    meta = build_metadata(
        "FINAL",
        "M3D2",
        "D2",
        "test",
        42,
        ROOT / "configs/eval.yaml",
        split_hash=split_hash,
        command="python scripts/final_eval_d2trained.py",
        extra={
            "contaminated": False,
            "signal": cand["signal"],
            "method": cand["method"],
            "tau": cand["tau"],
            "label": "clean (trained on HF LeopardID102 train split only, 50 ids / 265 rows)",
        },
    )
    write_result(MET / "final_M3D2_D2_test.json", {"meta": meta, "metrics": metrics})
    tt = metrics["threshold_at_tau"]
    print(
        f"FINAL M3D2 D2 (trained on HF LeopardID102 train): closed top1={closed['top1']:.3f} top5={closed['top5']:.3f} balanced={closed['balanced_top1']:.3f} | AUROC={open_m[cand['signal']]['auroc']:.3f} | ECE {ece_before:.3f}->{ece_after:.3f} | AURC={sel['aurc']:.3f} | cov@tau={tt['coverage']:.3f} prec@tau={tt['accepted_precision'] or 0:.3f}"
    )
    R.main()


if __name__ == "__main__":
    main()
