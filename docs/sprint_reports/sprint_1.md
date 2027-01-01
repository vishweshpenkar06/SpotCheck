# Sprint 1 — Splits, metrics, degradation — Gate G1 report (2027-01-01)

**Gate verdict: PASS** (`results/gates/g1.json`).

## What was done
- Leak-proof split protocol (`src/spotcheck/data/splits.py`): file-atomic groups; D1 pHash clustering (64-bit pHash, threshold 10; `results/eda/phash_threshold_audit.md` + contact sheet); identity holdout after `<3` filter; multi-identity file rules; D2 holdout + library time-aware `time_split` with carved `val_known`.
- Split CSVs + sha256 for D1/D2 × seeds 42/43/44 in `data/splits/`; `results/split_summary.md`, `results/eda/split_stats.json`; library `OpenSetSplit` cross-check saved.
- Metrics library with dual confidence targets, identity-cluster bootstrap, paired bootstrap, ECE-15/adaptive/Brier/NLL, selective prediction (risk-coverage, AURC), threshold-for-target-precision; `results/metrics_definitions.md`; known-answer tests (`tests/test_metrics.py`).
- Degradation module (`src/spotcheck/degrade.py`) 9 transforms × severity 1–5 from `configs/degrade.yaml`; tests (shape/dtype, determinism, monotonic PSNR proxy); figure `results/figures/degradation_examples.png`; audit `results/degrade_audit.md` with mean PSNR table.
- Result schema validation (`src/spotcheck/utils/results.py`), dummy harness run `results/metrics/dummy_harness_val.json`.
- 64 tests pass; ruff + black clean.

## Split sizes (D1 seed 42, from `results/split_summary.md`)
- train 3,812 rows / 208 ids · val_known 267 rows / 203 ids · test_known 258 rows / 207 ids · u_val 756 rows (45 ids) · u_test 1,495 rows (45 ids) · unlabeled_excluded 19 · excluded_lt3 214 (132 ids) · excluded_multid 4 (2 images).
- D1 seed 43/44 and D2 seed 42/43/44 saved with sha256 (D2 seed 42: train 265/50 ids, val_known 73/34, test_known 107/44, u_val 121/11, u_test 106/11, unlabeled 148, excluded_lt3 45).
- pHash audit decision: 64-bit pHash, threshold 10 → cross-identity FP 0.000% on sample, merges closest near-duplicate frames (2.9% of same-id pairs; most same-identity pairs are different sightings).

## Deviations
- pHash hash size/threshold audited (8×8, threshold 10) instead of config default 16×16 (which produced ~random distances); documented in `results/eda/phash_threshold_audit.md`, `configs/data.yaml` updated.
- `hash_size` wiring fix in `splits.py` recorded during development.
- Validation-only E1–E3 policy (D-004).

## Gate G1 evidence
`results/gates/g1.json` — 7/7 PASS (12 split files, summary, pHash audit, metrics definitions, degradation figure+audit, dummy harness schema, tests).
