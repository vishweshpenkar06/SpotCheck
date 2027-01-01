#!/usr/bin/env python3
"""Gate checker: `make gate GATE=0` → writes results/gates/gN.json, exits non-zero on failure."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from spotcheck.utils.logging import now_iso  # noqa: E402
from spotcheck.utils.runmeta import git_commit  # noqa: E402

Criterion = tuple[str, str, Callable[[], tuple[bool, str]]]


def exists(rel: str) -> tuple[bool, str]:
    p = ROOT / rel
    if p.exists() and (p.is_dir() or p.stat().st_size > 0):
        return True, rel
    return False, f"missing: {rel}"


def any_glob(pattern: str, n: int = 1) -> tuple[bool, str]:
    hits = sorted(ROOT.glob(pattern))
    if len(hits) >= n:
        return True, f"{pattern} ({len(hits)} matches)"
    return False, f"need {n} matches for {pattern}, found {len(hits)}"


def json_check(rel: str, fn: Callable[[dict], tuple[bool, str]]) -> tuple[bool, str]:
    p = ROOT / rel
    if not p.exists():
        return False, f"missing: {rel}"
    try:
        d = json.loads(p.read_text())
        ok, msg = fn(d)
        return ok, f"{rel}: {msg}"
    except Exception as e:
        return False, f"{rel}: {e}"


def run_tests() -> tuple[bool, str]:
    r = subprocess.run([str(ROOT / ".venv/bin/pytest"), "-q"], cwd=ROOT, capture_output=True, text=True)
    tail = (r.stdout or r.stderr).strip().splitlines()[-1] if (r.stdout or r.stderr).strip() else ""
    return r.returncode == 0, tail


# --------------------------------------------------------------------------- gate 0
def gate0() -> list[Criterion]:
    return [
        (
            "G0.1",
            "repo governance files exist",
            lambda: (
                all(
                    (ROOT / f).exists()
                    for f in [
                        "LICENSE",
                        "pyproject.toml",
                        "THIRD_PARTY_NOTICES.md",
                        "DATA_LICENSES.md",
                        "THIRD_PARTY_NOTICES.md",
                        ".gitignore",
                        "Makefile",
                    ]
                ),
                "files present",
            ),
        ),
        (
            "G0.2",
            "hardware + verify log docs exist",
            lambda: (
                exists("docs/HARDWARE.md")[0] and exists("docs/VERIFY_LOG.md")[0],
                "docs/HARDWARE.md & VERIFY_LOG.md",
            ),
        ),
        ("G0.3", "unified parquet exists", lambda: exists("data/interim/leopards.parquet")),
        (
            "G0.4",
            "D1 profile matches raw: 6795 images / 6825 rows / 430 ids / 19 unknown",
            lambda: json_check(
                "results/eda/data_counts.json",
                lambda d: (
                    d["datasets"]["D1"]["images_unique"] == 6795
                    and d["datasets"]["D1"]["rows"] == 6825
                    and d["datasets"]["D1"]["known_identities"] == 430
                    and d["datasets"]["D1"]["unknown_rows"] == 19,
                    f"D1 {d['datasets']['D1']['images_unique']} imgs/{d['datasets']['D1']['rows']} rows/{d['datasets']['D1']['known_identities']} ids",
                ),
            ),
        ),
        (
            "G0.5",
            "D2 profile matches: 865 imgs / 717 labeled / 148 unknown / 101 known ids",
            lambda: json_check(
                "results/eda/data_counts.json",
                lambda d: (
                    d["datasets"]["D2"]["images_unique"] == 865
                    and d["datasets"]["D2"]["labeled_rows"] == 717
                    and d["datasets"]["D2"]["unknown_rows"] == 148
                    and d["datasets"]["D2"]["known_identities"] == 101,
                    f"D2 {d['datasets']['D2']['rows']} rows",
                ),
            ),
        ),
        (
            "G0.6",
            "contamination audit recorded (MegaDescriptor saw 5373 D1 rows / 430 ids)",
            lambda: json_check(
                "results/eda/contamination_audit.json",
                lambda d: (
                    d.get("leopardid2022_rows_in_combined") == 5373
                    and d.get("leopardid102_rows_in_combined") == 0,
                    str(d.get("implication", ""))[:60],
                ),
            ),
        ),
        (
            "G0.7",
            "EDA figures + report exist",
            lambda: (
                all(
                    (ROOT / f).exists()
                    for f in [
                        "results/figures/sample_grid_d1.png",
                        "results/figures/sample_grid_d2.png",
                        "results/figures/images_per_individual_hist.png",
                        "results/figures/viewpoint_dist.png",
                        "results/eda/e0_report.md",
                    ]
                ),
                "figures + e0_report.md",
            ),
        ),
        (
            "G0.8",
            "crop caches built (256, 512)",
            lambda: (
                exists("data/interim/crops256/manifest.json")[0]
                and exists("data/interim/crops512/manifest.json")[0],
                "crops256 + crops512 manifests",
            ),
        ),
        (
            "G0.9",
            "manifest verify passes",
            lambda: _subprocess_ok(
                [str(ROOT / ".venv/bin/python"), str(ROOT / "scripts/data_verify.py"), "--verify"]
            ),
        ),
        ("G0.10", "test suite passes", run_tests),
    ]


def _subprocess_ok(cmd: list[str]) -> tuple[bool, str]:
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    tail = (
        ((r.stdout or "") + (r.stderr or "")).strip().splitlines()[-1]
        if ((r.stdout or "") + (r.stderr or "")).strip()
        else ""
    )
    return r.returncode == 0, tail[:200]


# --------------------------------------------------------------------------- gate 1
def gate1() -> list[Criterion]:
    def splits_exist():
        missing = []
        for ds in ["D1", "D2"]:
            for seed in [42, 43, 44]:
                for suf in [".csv", ".csv.sha256"]:
                    p = ROOT / f"data/splits/{ds}_seed{seed}{suf}"
                    if not p.exists():
                        missing.append(p.name)
        return (not missing, "all 12 split files present" if not missing else f"missing {missing}")

    return [
        ("G1.1", "splits D1+D2 × seeds 42/43/44 with sha256", splits_exist),
        (
            "G1.2",
            "split summary + stats exist",
            lambda: (
                exists("results/split_summary.md")[0] and exists("results/eda/split_stats.json")[0],
                "split_summary.md + split_stats.json",
            ),
        ),
        ("G1.3", "pHash threshold audit exists", lambda: exists("results/eda/phash_threshold_audit.md")),
        ("G1.4", "metrics definitions doc exists", lambda: exists("results/metrics_definitions.md")),
        (
            "G1.5",
            "degradation figure + audit exist",
            lambda: (
                exists("results/figures/degradation_examples.png")[0]
                and exists("results/degrade_audit.md")[0],
                "degradation_examples.png + degrade_audit.md",
            ),
        ),
        ("G1.6", "dummy harness result validates schema", lambda: any_glob("results/metrics/dummy_*.json")),
        ("G1.7", "tests pass (incl. leakage/metric/degrade)", run_tests),
    ]


# --------------------------------------------------------------------------- later gates (updated when built)
def generic_gate(gate: str) -> list[Criterion]:
    mapping: dict[str, list[tuple[str, str, tuple[str, int]]]] = {
        "2": [
            ("G2.1", "E1/E2 baseline JSONs", ("results/metrics/E2_M1_D1_val.json", 1)),
            ("G2.2", "E2b audit", ("results/metrics/E2b_audit.json", 1)),
            ("G2.3", "E3 robustness summary", ("results/metrics/E3_robustness_summary.json", 1)),
            ("G2.4", "protocol freeze doc", ("docs/PROTOCOL_FREEZE.md", 1)),
            ("G2.5", "RESULTS.md generated", ("docs/RESULTS.md", 1)),
            ("G2.6", "spike live artifact", ("results/demo/spike_live.mp4", 1)),
        ],
        "3": [
            ("G3.1", "M3 no_aug seed42 manifest", ("results/metrics/m3_no_aug_seed42_best.json", 1)),
            (
                "G3.2",
                "M3 degrade_aug seed42 manifest",
                ("results/metrics/m3_degrade_aug_seed42_best.json", 1),
            ),
            ("G3.3", "E4 table", ("results/metrics/E4_m3_vs_baselines_val.json", 1)),
            ("G3.4", "E5 ablation", ("results/metrics/E5_ablation_val.json", 1)),
        ],
        "4": [
            ("G4.1", "E6 signals", ("results/metrics/E6_confidence_signals_val.json", 1)),
            ("G4.2", "E7 calibration", ("results/metrics/E7_calibration_val.json", 1)),
            ("G4.3", "E8 selective", ("results/metrics/E8_selective_val.json", 1)),
            ("G4.4", "final eval JSONs", ("results/metrics/final_*.json", 2)),
            ("G4.5", "failure analysis", ("docs/FAILURE_ANALYSIS.md", 1)),
            ("G4.6", "failures json", ("results/failures/failures.json", 1)),
        ],
        "5a": [
            ("G5A.1", "detector metrics", ("results/metrics/detector_*.json", 1)),
            ("G5A.2", "pipeline module", ("src/spotcheck/pipeline.py", 1)),
            ("G5A.3", "E10 crop comparison", ("results/metrics/E10_crop_comparison_val.json", 1)),
            ("G5A.4", "live v1 artifact", ("results/demo/live_v1.png", 1)),
        ],
        "5b": [
            ("G5B.1", "E9 rerank", ("results/metrics/E9_rerank_val.json", 1)),
            ("G5B.2", "E11 cross-dataset", ("results/metrics/E11_d1_to_d2_val.json", 1)),
            ("G5B.3", "match examples >= 20", ("results/figures/match_examples/*.png", 20)),
        ],
        "6": [
            ("G6.1", "API tests exist", ("tests/test_api.py", 1)),
            ("G6.2", "live screen template", ("app/templates/live.html", 1)),
            ("G6.3", "latency json", ("results/metrics/latency.json", 1)),
            ("G6.4", "g6 evidence images", ("results/demo/g6/*.png", 5)),
            ("G6.5", "fresh clone doc", ("docs/FRESH_CLONE.md", 1)),
        ],
        "7": [
            ("G7.1", "HOW_IT_WORKS", ("docs/HOW_IT_WORKS.md", 1)),
            ("G7.2", "ETHICS", ("docs/ETHICS_AND_LIMITS.md", 1)),
            ("G7.3", "MODEL_CARD", ("docs/MODEL_CARD.md", 1)),
            ("G7.4", "README", ("README.md", 1)),
            ("G7.5", "verify report", ("results/verify_numbers_report.txt", 1)),
            ("G7.6", "launch pack", ("docs/LAUNCH_PACK.md", 1)),
            ("G7.7", "model card / experiment log", ("docs/EXPERIMENT_LOG.md", 1)),
        ],
    }
    crit: list[Criterion] = []
    for cid, desc, (pattern, n) in mapping.get(gate, []):
        crit.append((cid, desc, (lambda p=pattern, nn=n: any_glob(p, nn))))
    if gate in mapping:
        crit.append((f"G{gate.upper()}.tests", "test suite passes", run_tests))
    return crit


GATES: dict[str, Callable[[], list[Criterion]]] = {
    "0": gate0,
    "1": gate1,
    "2": lambda: generic_gate("2"),
    "3": lambda: generic_gate("3"),
    "4": lambda: generic_gate("4"),
    "5a": lambda: generic_gate("5a"),
    "5b": lambda: generic_gate("5b"),
    "6": lambda: generic_gate("6"),
    "7": lambda: generic_gate("7"),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate", required=True)
    args = ap.parse_args()
    gate = args.gate.lower()
    if gate not in GATES:
        print(f"unknown gate {gate}; choose from {list(GATES)}")
        sys.exit(2)
    criteria = []
    for cid, desc, fn in GATES[gate]():
        try:
            res = fn()
            if isinstance(res, bool):
                ok, ev = res, ""
            else:
                ok, ev = res
        except Exception as e:
            ok, ev = False, f"error: {e}"
        criteria.append({"id": cid, "desc": desc, "status": "PASS" if ok else "FAIL", "evidence": ev})
        print(f"[{'PASS' if ok else 'FAIL'}] {cid} {desc} — {ev}")
    passed = all(c["status"] == "PASS" for c in criteria) and len(criteria) > 0
    out = {
        "gate": gate,
        "passed": passed,
        "commit": git_commit(),
        "timestamp": now_iso(),
        "criteria": criteria,
    }
    p = ROOT / f"results/gates/g{gate}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2))
    print(f"\nGATE {gate}: {'PASS' if passed else 'FAIL'} -> {p.relative_to(ROOT)}")
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
