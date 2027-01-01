# Sprint 4 — Open-set, calibration, selective prediction (Mon Jan 11 → Sun Jan 17, 2027)
Master ref: §7.6, §7.7, §8 E6–E8. Gate G4. **Only sprint allowed to touch test, once, at the end.**

## Agent tasks
1. E6: three confidence signals (top1, margin, softmax-T) → val AUROC known-vs-unknown per model (M1,M2,M3-best). Pick signal on val, freeze in `configs/eval.yaml`.
2. Threshold rule: choose τ on val for target accepted-precision ≥0.90 (document rule+value); abstention → `UNKNOWN`.
3. E7 calibration: temperature scaling + isotonic on val; ECE before/after; reliability diagrams; pick method on val.
4. E8 selective prediction: risk-coverage curves + AURC per model; accuracy @ coverage 50/70/90%.
5. `make final-eval`: frozen best config **once** on test → `results/metrics/final_*.json`. Re-runs only for bugs, logged as deviations.
6. Failure analysis: 20 highest-confidence wrong test predictions by fixed rule (not hand-picked) → `results/failures/` + `docs/FAILURE_ANALYSIS.md` grouped by cause (viewpoint, low-light, partial, look-alike, label noise); note which abstention caught/missed.

## Acceptance (Gate G4)
Calibration+abstention evaluated on val, one final test eval saved, failure analysis written, RESULTS.md regenerated. After this sprint the narrative numbers are locked.
