#!/usr/bin/env python3
"""E3 robustness grid (validation): M1/M2 frozen on 9 transforms × severities 1–5 (+ M0 reduced subset optional)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from spotcheck.data import dataset as D  # noqa: E402
from spotcheck.data import splits as S  # noqa: E402
from spotcheck.degrade import apply_degrade  # noqa: E402
from spotcheck.eval import harness as H  # noqa: E402
from spotcheck.models.base import load_embeddings  # noqa: E402
from spotcheck.models.frozen import FrozenEmbedder  # noqa: E402
from spotcheck.utils.config import config_hash, load_yaml  # noqa: E402
from spotcheck.utils.logging import get_logger, now_iso  # noqa: E402

log = get_logger("spotcheck.robustness")
CELL_DIR = ROOT / "results/metrics/E3_cells"
EMB = ROOT / "data/interim/embeddings"
CROP = {"M1": 256, "M2": 512}


def _load_emb(model: str, dataset: str):
    row_ids, embs = load_embeddings(EMB / f"{model}_{dataset}_crops{CROP[model]}.parquet")
    return {r: i for i, r in enumerate(row_ids)}, embs


def run_cells(
    model: str,
    dataset: str,
    cfg: dict,
    seed: int = 42,
    transforms: list[str] | None = None,
    severities: list[int] | None = None,
    force: bool = False,
) -> list[dict]:
    CELL_DIR.mkdir(parents=True, exist_ok=True)
    transforms = transforms or cfg["robustness"]["transforms"]
    severities = severities or cfg["robustness"]["severities"]
    embedder = FrozenEmbedder(model)
    order, embs = _load_emb(model, dataset)
    sdf = D.load_dataset(dataset, seed)
    g = sdf[sdf["split"] == "train"].reset_index(drop=True)
    q = sdf[sdf["split"].isin(D.VAL_SPLITS)].reset_index(drop=True)
    g_embs = embs[[order[r] for r in g["row_id"]]]
    g_meta = g[["row_id", "image_id", "identity"]]
    q_meta = q[["row_id", "image_id", "identity", "is_unknown", "viewpoint"]]
    crop_size = CROP[model]
    q_imgs = [D.load_crop(r, size=crop_size) for _, r in q.iterrows()]
    done = []
    for t in transforms:
        for sev in severities:
            cell_path = CELL_DIR / f"{dataset}_{model}_{t}_s{sev}.json"
            if cell_path.exists() and not force:
                try:
                    done.append(json.loads(cell_path.read_text()))
                    continue
                except Exception:
                    pass
            deg = [apply_degrade(im, t, sev, seed=1000 + sev) for im in q_imgs]
            e = embedder.embed_images(deg)
            preds = H.score_queries(e, q_meta, g_embs, g_meta)
            m = H.compute_metrics(preds)
            cell = {
                "dataset": dataset,
                "model": model,
                "transform": t,
                "severity": sev,
                "split": "val",
                "seed": seed,
                "metrics": m,
                "n_queries": int(len(q)),
            }
            cell_path.write_text(json.dumps(cell, default=str))
            done.append(cell)
            log.info(
                "%s %s %s s%d: top1=%.3f auroc=%.3f",
                dataset,
                model,
                t,
                sev,
                m["closed"]["top1"] or 0,
                m["open"]["top1_sim"]["auroc"] or 0,
            )
    return done


def aggregate(cells: list[dict], datasets: list[str], models: list[str]) -> dict:
    rows = []
    for ds in datasets:
        for model in models:
            for t in sorted({c["transform"] for c in cells if c["dataset"] == ds and c["model"] == model}):
                sub = {
                    c["severity"]: c
                    for c in cells
                    if c["dataset"] == ds and c["model"] == model and c["transform"] == t
                }

                def g(sev, key, default=None, _sub=sub):
                    c = _sub.get(sev)
                    if not c:
                        return default
                    if key == "top1":
                        return c["metrics"]["closed"]["top1"]
                    return c["metrics"]["open"]["top1_sim"]["auroc"]

                rows.append(
                    {
                        "dataset": ds,
                        "model": model,
                        "transform": t,
                        "top1_s1": g(1, "top1"),
                        "top1_s3": g(3, "top1"),
                        "top1_s5": g(5, "top1"),
                        "auroc_s1": g(1, "auroc"),
                        "auroc_s3": g(3, "auroc"),
                        "auroc_s5": g(5, "auroc"),
                        "cells": len(sub),
                    }
                )
    return {"generated_at": now_iso(), "summary_rows": rows, "n_cells": len(cells)}


def plot_curves(cells: list[dict], datasets: list[str], models: list[str]) -> None:
    fig_dir = ROOT / "results/figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    transforms = sorted({c["transform"] for c in cells})
    for ds in datasets:
        for model in models:
            fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
            for t in transforms:
                sub = sorted(
                    [c for c in cells if c["dataset"] == ds and c["model"] == model and c["transform"] == t],
                    key=lambda c: c["severity"],
                )
                if not sub:
                    continue
                sev = [c["severity"] for c in sub]
                axes[0].plot(sev, [c["metrics"]["closed"]["top1"] for c in sub], marker="o", label=t)
                axes[1].plot(
                    sev, [c["metrics"]["open"]["top1_sim"]["auroc"] for c in sub], marker="o", label=t
                )
            axes[0].set_title(f"{ds} {model}: closed top-1 vs severity (val)")
            axes[1].set_title(f"{ds} {model}: open-set AUROC (top1) vs severity (val)")
            for ax in axes:
                ax.set_xlabel("severity")
                ax.grid(alpha=0.3)
            axes[1].legend(fontsize=7, ncol=2)
            fig.tight_layout()
            fig.savefig(fig_dir / f"robustness_{ds}_{model}_val.png", dpi=110)
            plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/eval.yaml")
    ap.add_argument("--models", nargs="+", default=["M1", "M2"])
    ap.add_argument("--datasets", nargs="+", default=["D1", "D2"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--transforms", nargs="+", default=None)
    ap.add_argument("--severities", nargs="+", type=int, default=None)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    cfg = load_yaml(ROOT / args.config)
    all_cells = []
    for model in args.models:
        if model not in CROP:
            log.warning("skipping model %s (frozen M1/M2 only in this script)", model)
            continue
        for ds in args.datasets:
            all_cells += run_cells(
                model,
                ds,
                cfg,
                seed=args.seed,
                transforms=args.transforms,
                severities=args.severities,
                force=args.force,
            )
    # include existing cells from disk for aggregate (resumable across invocations)
    cells = []
    for p in sorted(CELL_DIR.glob("*.json")):
        try:
            cells.append(json.loads(p.read_text()))
        except Exception:
            pass
    summary = aggregate(cells, args.datasets, args.models)
    summary["config_hash"] = config_hash(ROOT / args.config)
    summary["split_hash"] = S.split_hash(S.load_split("D1", args.seed))
    (ROOT / "results/metrics/E3_robustness_summary.json").write_text(
        json.dumps(summary, indent=2, default=str)
    )
    plot_curves(cells, args.datasets, args.models)
    print(f"cells={len(cells)} rows={len(summary['summary_rows'])}")


if __name__ == "__main__":
    main()
