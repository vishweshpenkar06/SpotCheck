#!/usr/bin/env python3
"""Aggregate E4 (M3 vs baselines) and E5 (degrade_aug vs no_aug ablation) validation tables from result JSONs."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from spotcheck.data import splits as S  # noqa: E402
from spotcheck.utils.hashing import sha256_str  # noqa: E402
from spotcheck.utils.results import write_result  # noqa: E402
from spotcheck.utils.runmeta import build_metadata  # noqa: E402

MET = ROOT / "results/metrics"


def load(name: str):
    p = MET / name
    return json.loads(p.read_text()) if p.exists() else None


def row_from(d: dict) -> dict:
    if d is None:
        return None
    m = d["metrics"]
    c = m.get("closed", {})
    o = m.get("open", {})
    sig = o.get("top1_sim", o) if isinstance(o, dict) and "top1_sim" in o else o
    return {
        "top1": c.get("top1"),
        "top5": c.get("top5"),
        "balanced_top1": c.get("balanced_top1"),
        "auroc_top1": sig.get("auroc"),
        "n_queries": c.get("n_queries"),
        "contaminated": d.get("meta", {}).get("contaminated"),
    }


def main() -> None:
    split_hash = "sha256:" + sha256_str(
        S.split_hash(S.load_split("D1", 42)) + S.split_hash(S.load_split("D2", 42))
    )
    # ---------------- E4
    table: dict = {}
    for ds in ["D1", "D2"]:
        table[ds] = {
            "M1_megadesc_frozen": row_from(load(f"E2_M1_{ds}_val.json")),
            "M2_dinov2_frozen": row_from(load(f"E2_M2_{ds}_val.json")),
            "M3_no_aug_seed42": row_from(load(f"M3_no_aug_seed42_{ds}_val.json")),
            "M3_degrade_aug_seed42": row_from(load(f"M3_degrade_aug_seed42_{ds}_val.json")),
        }
    meta = build_metadata(
        "E4",
        "ALL",
        "D1+D2",
        "val",
        42,
        ROOT / "configs/eval.yaml",
        split_hash=split_hash,
        command="python scripts/make_e4e5.py",
    )
    write_result(
        MET / "E4_m3_vs_baselines_val.json",
        {
            "meta": meta,
            "summary": {
                "note": "D1 M1/M3 numbers are in-domain (pretraining-contaminated, D-002); D2 is clean (full-frame condition).",
                "seeds": 1,
                "table": table,
            },
        },
    )

    # ---------------- E5
    def diff_row(no_aug: dict | None, deg: dict | None) -> dict | None:
        if no_aug is None and deg is None:
            return None

        def g(r, k):
            return None if r is None else r.get(k)

        out = {"no_aug": no_aug, "degrade_aug": deg, "n_seeds": 1}
        for k in ["top1", "auroc_top1", "balanced_top1"]:
            a, b = g(no_aug, k), g(deg, k)
            out[f"delta_{k}"] = None if (a is None or b is None) else float(b - a)
        return out

    e5 = {
        "D1": diff_row(
            row_from(load("M3_no_aug_seed42_D1_val.json")),
            row_from(load("M3_degrade_aug_seed42_D1_val.json")),
        ),
        "D2": diff_row(
            row_from(load("M3_no_aug_seed42_D2_val.json")),
            row_from(load("M3_degrade_aug_seed42_D2_val.json")),
        ),
    }
    meta5 = build_metadata(
        "E5",
        "M3",
        "D1+D2",
        "val",
        42,
        ROOT / "configs/eval.yaml",
        split_hash=split_hash,
        command="python scripts/make_e4e5.py",
    )
    write_result(
        MET / "E5_ablation_val.json",
        {
            "meta": meta5,
            "summary": {
                "note": "n=1 training seed (seed 42) — no std reported; D1 is in-domain for M3 (contaminated via M1 init), D2 clean full-frame.",
                "ablation": e5,
            },
        },
    )
    print(json.dumps({"E4": table, "E5": e5}, indent=2, default=str))


if __name__ == "__main__":
    main()
