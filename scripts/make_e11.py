#!/usr/bin/env python3
"""E11 — cross-dataset generalization summary (train D1 → evaluate D2 test/val) assembled from final & E10 result files."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from spotcheck.data import splits as S  # noqa: E402
from spotcheck.utils.results import write_result  # noqa: E402
from spotcheck.utils.runmeta import build_metadata  # noqa: E402

MET = ROOT / "results/metrics"


def load(name: str):
    p = MET / name
    return json.loads(p.read_text()) if p.exists() else None


def main() -> None:
    table = {}
    for model in ["M1", "M2", "M3"]:
        row = {}
        d2 = load(f"final_{model}_D2_test.json")
        if d2:
            m = d2["metrics"]
            sig = d2["meta"].get("signal", "top1_sim")
            row["D2_test_full_frame"] = {
                "top1": m["closed"]["top1"],
                "top5": m["closed"]["top5"],
                "balanced_top1": m["closed"]["balanced_top1"],
                "auroc": m["open"][sig]["auroc"],
                "n": m["closed"]["n_queries"],
                "source": f"final_{model}_D2_test.json",
            }
        d1 = load(f"final_{model}_D1_test.json")
        if d1:
            m = d1["metrics"]
            sig = d1["meta"].get("signal", "top1_sim")
            row["D1_test_in_domain_contaminated"] = {
                "top1": m["closed"]["top1"],
                "auroc": m["open"][sig]["auroc"],
                "n": m["closed"]["n_queries"],
                "source": f"final_{model}_D1_test.json",
            }
        table[model] = row
    e10 = load("E10_crop_comparison_val.json")
    if e10:
        for key, v in e10.get("summary", {}).get("conditions", {}).items():
            if key.endswith("_D2_detector_crop"):
                model = key.split("_")[0]
                table.setdefault(model, {})["D2_val_detector_crop"] = {
                    **v,
                    "source": "E10_crop_comparison_val.json",
                }
    meta = build_metadata(
        "E11",
        "ALL",
        "D2",
        "test",
        42,
        ROOT / "configs/eval.yaml",
        split_hash=S.split_hash(S.load_split("D2", 42)),
        command="python scripts/make_e11.py",
    )
    write_result(
        MET / "E11_d1_to_d2_val.json",
        {
            "meta": meta,
            "summary": {
                "note": "Train D1 (leopard crops) → evaluate D2 (clean, full camera-trap frames) and D1 test (in-domain; contaminated for M1/M3). Reverse D2→D1 not run (D2 is tiny). D2 has no GT boxes: full-frame and detector-crop conditions are reported separately.",
                "table": table,
            },
        },
    )
    print(json.dumps(table, indent=2, default=str)[:2500])


if __name__ == "__main__":
    main()
