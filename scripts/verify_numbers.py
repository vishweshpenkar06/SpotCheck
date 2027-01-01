#!/usr/bin/env python3
"""Numeric traceability + repo hygiene check (G7). Writes results/verify_numbers_report.txt, exits 0/1."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from spotcheck.eval import report as R  # noqa: E402

DOCS = [
    "README.md",
    "DATA_LICENSES.md",
    "THIRD_PARTY_NOTICES.md",
    "LICENSE",
    "docs/HOW_IT_WORKS.md",
    "docs/ETHICS_AND_LIMITS.md",
    "docs/MODEL_CARD.md",
    "docs/FAILURE_ANALYSIS.md",
    "docs/DATA_SETUP.md",
    "docs/HARDWARE.md",
    "docs/DEVIATIONS.md",
    "docs/VERIFY_LOG.md",
    "docs/EXPERIMENT_LOG.md",
    "docs/RESULTS.md",
    "docs/FRESH_CLONE.md",
    "docs/LAUNCH_PACK.md",
    "docs/OWNER_MANUAL_CHECKS.md",
]
SCAN_DOCS = [
    "README.md",
    "docs/HOW_IT_WORKS.md",
    "docs/MODEL_CARD.md",
    "docs/ETHICS_AND_LIMITS.md",
    "docs/RESULTS.md",
]
SECRET_PATTERNS = [
    r"sk-[A-Za-z0-9]{20,}",
    r"ghp_[A-Za-z0-9]{20,}",
    r"hf_[A-Za-z0-9]{20,}",
    r"AKIA[0-9A-Z]{16}",
]


def check() -> tuple[bool, list[str], dict]:
    lines: list[str] = []
    ok = True
    info: dict = {}

    def rec(cond: bool, msg: str) -> None:
        nonlocal ok
        lines.append(("PASS " if cond else "FAIL ") + msg)
        if not cond:
            ok = False

    # 1. required docs
    for d in DOCS:
        rec((ROOT / d).exists() and (ROOT / d).stat().st_size > 100, f"doc exists: {d}")

    # 2. RESULTS.md identical to freshly generated report
    fresh = R.build_report()
    current = (ROOT / "docs/RESULTS.md").read_text() if (ROOT / "docs/RESULTS.md").exists() else ""
    rec(
        fresh.strip() == current.strip(),
        "docs/RESULTS.md matches freshly generated report (numbers trace to results/)",
    )

    # 3. referenced result files exist
    missing_refs = []
    for d in SCAN_DOCS:
        p = ROOT / d
        if not p.exists():
            continue
        text = p.read_text()
        for m in re.findall(r"`?(results/[A-Za-z0-9_./-]+\.(?:json|png|md))\b`?", text):
            if "*" in m:
                continue
            if not (ROOT / m).exists():
                missing_refs.append(f"{d} -> {m}")
    rec(not missing_refs, f"all results/ paths referenced in docs exist ({len(missing_refs)} missing)")
    if missing_refs:
        lines += ["    missing: " + x for x in missing_refs[:30]]

    # 4. placeholders
    bad_words = []
    for d in SCAN_DOCS:
        p = ROOT / d
        if not p.exists():
            continue
        for w in ["TODO", "TBD", "FIXME", "lorem ipsum", "PLACEHOLDER"]:
            if w.lower() in p.read_text().lower():
                bad_words.append(f"{d}:{w}")
    rec(not bad_words, f"no TODO/TBD/placeholder markers in key docs ({bad_words[:5]})")

    # 5. final results + ledger exist
    finals = list((ROOT / "results/metrics").glob("final_*.json"))
    rec(len(finals) >= 2, f"final test results exist ({len(finals)} files)")
    rec((ROOT / "results/test_access_log.jsonl").exists(), "test-access ledger exists")
    rec((ROOT / "results/failures/failures.json").exists(), "failure analysis JSON exists")
    rec((ROOT / "results/metrics/E6_confidence_signals_val.json").exists(), "E6 JSON exists")
    rec((ROOT / "results/metrics/E7_calibration_val.json").exists(), "E7 JSON exists")
    rec((ROOT / "results/metrics/E8_selective_val.json").exists(), "E8 JSON exists")

    # 6. git hygiene: no data/weights/secrets tracked
    try:
        tracked = subprocess.run(
            ["git", "ls-files"], cwd=ROOT, capture_output=True, text=True
        ).stdout.splitlines()
    except Exception:
        tracked = []
    forbidden = [
        f
        for f in tracked
        if f.startswith(("data/raw/", "data/interim/", "checkpoints/", ".venv/", "outputs/"))
        or f.endswith((".pt", ".pth", ".onnx", ".env"))
        or "/.env" in f
    ]
    rec(not forbidden, f"no data/weights/secrets tracked in git ({forbidden[:5]})")
    secrets = []
    for f in tracked:
        if not f.endswith(
            (".py", ".md", ".yaml", ".yml", ".json", ".txt", ".cfg", ".toml", ".html", ".js", ".css")
        ):
            continue
        try:
            txt = (ROOT / f).read_text(errors="ignore")
        except Exception:
            continue
        for pat in SECRET_PATTERNS:
            if re.search(pat, txt):
                secrets.append(f"{f}:{pat}")
    rec(not secrets, f"secret scan clean on tracked files ({secrets[:5]})")

    # 7. result JSON metadata validity
    bad_meta = []
    for p in sorted((ROOT / "results/metrics").glob("*.json")):
        try:
            d = json.loads(p.read_text())
        except Exception:
            bad_meta.append(f"{p.name}: unparsable")
            continue
        if isinstance(d, dict) and "meta" in d and "schema_version" in d:
            m = d["meta"]
            for k in [
                "run_id",
                "experiment",
                "model",
                "dataset",
                "split",
                "split_hash",
                "seed",
                "config_hash",
                "commit",
                "timestamp",
                "command",
            ]:
                if k not in m or m.get(k) in (None, ""):
                    bad_meta.append(f"{p.name}: missing meta.{k}")
                    break
    rec(not bad_meta, f"result JSON metadata valid ({bad_meta[:5]})")
    info["metrics_json_count"] = len(list((ROOT / "results/metrics").glob("*.json")))
    info["tracked_files"] = len(tracked)

    # 8. tests + lint commands exist in Makefile
    mk = (ROOT / "Makefile").read_text() if (ROOT / "Makefile").exists() else ""
    for t in ["test", "lint", "gate", "verify", "final-eval"]:
        rec(f"{t}:" in mk, f"Makefile target present: {t}")

    return ok, lines, info


def main() -> None:
    ok, lines, info = check()
    head = ["SpotCheck verify_numbers report", f"status: {'PASS' if ok else 'FAIL'}", f"info: {info}", ""]
    report = "\n".join(head + lines) + "\n"
    out = ROOT / "results/verify_numbers_report.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report)
    print(report)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
