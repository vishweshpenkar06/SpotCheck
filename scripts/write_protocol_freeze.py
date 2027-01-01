#!/usr/bin/env python3
"""Write docs/PROTOCOL_FREEZE.md with hashes of the frozen protocol artifacts (G2)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    files = [
        "configs/eval.yaml",
        "configs/degrade.yaml",
        "configs/data.yaml",
        "results/metrics_definitions.md",
    ]
    for ds in ["D1", "D2"]:
        for seed in [42, 43, 44]:
            files += [f"data/splits/{ds}_seed{seed}.csv", f"data/splits/{ds}_seed{seed}.csv.sha256"]
    lines = [
        "# Protocol freeze v1 (tag `protocol-freeze-v1`) — created 2027-01-01",
        "",
        "Frozen at Gate G2. Any post-freeze change to splits, degradation parameters, metric definitions, confidence-signal",
        "selection rule, threshold rule or calibration method requires a numbered deviation + owner approval.",
        "",
        "Frozen rules (summary):",
        "- Splits: file-atomic; D1 64-bit pHash clusters threshold 10 (holdout after `<3` filter: 45 U_val / 45 U_test / 208 Known at seed 42); D2 holdout 11/11/50 + library time_split + carved val_known; seeds 42/43/44.",
        "- Degradation: 9 transforms × severities 1–5, parameters in `configs/degrade.yaml`; PSNR proxy for blur/noise/compression/low_res/ir_night/low_light; retained-area fraction for occlusion/partial_crop.",
        "- Metrics: definitions in `results/metrics_definitions.md` (dual targets p_known / p_correct; identity-cluster bootstrap n=1000; paired bootstrap; ECE-15 + adaptive + Brier/NLL).",
        "- M0 protocol: pre-registered reduced protocol (one pHash-medoid per Known identity + seeded stratified query sample; no M1 pruning).",
        "- Signal selection: best mean validation AUROC across D1+D2 (tie → D2). Calibration: temperature scaling for both targets (isotonic kept in E7 for comparison). Threshold: smallest τ on validation with accepted precision ≥ 0.90; fallback = best achievable precision if infeasible (target_met recorded).",
        "- Test policy: test partitions only via allowlisted final scripts (`scripts/final_eval.py`) with ledger `results/test_access_log.jsonl`.",
        "",
        "## Hashes (sha256)",
        "",
    ]
    for f in files:
        p = ROOT / f
        if p.exists():
            lines.append(f"- `{f}`: `sha256:{sha(p)}`")
        else:
            lines.append(f"- `{f}`: MISSING")
    cfg = ROOT / "configs/eval.yaml"
    if cfg.exists():
        import yaml

        y = yaml.safe_load(cfg.read_text())
        lines += [
            "",
            "## Frozen selections recorded in configs/eval.yaml",
            "",
            f"- confidence_signal: `{y.get('confidence_signal')}`",
            f"- calibration: `{y.get('calibration')}`",
            f"- threshold_rule: `{y.get('threshold_rule')}`",
            "",
        ]
    cands = ROOT / "configs/calibration_candidates.json"
    if cands.exists():
        lines += [
            "## Calibration candidates (val-fitted, per model × dataset)",
            "",
            "```json",
            json.dumps(json.loads(cands.read_text()).get("candidates", {}), indent=1)[:2500],
            "```",
            "",
        ]
    (ROOT / "docs/PROTOCOL_FREEZE.md").write_text("\n".join(lines) + "\n")
    print("wrote docs/PROTOCOL_FREEZE.md")


if __name__ == "__main__":
    main()
