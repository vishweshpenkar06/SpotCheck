# Sprint 4 — Open-set, calibration, selective prediction, final eval — Gate G4 report (2027-01-01)

**Gate verdict: PASS** (`results/gates/g4.json`).

## Done
- E6 signals on val (`E6_confidence_signals_val.json`): top1_sim mean AUROC 0.658 vs margin 0.557 / softmax_1 0.562 → **chosen signal top1_sim** (frozen in `configs/eval.yaml`).
- E7 calibration (`E7_calibration_val.json`): temperature scaling fitted per model×dataset for p_known & p_correct; isotonic fitted and reported (val ECE 0.0, OOF CV 0.06–0.11) but temperature chosen (D-013). ECE-15, adaptive ECE, Brier, NLL; reliability data stored.
- Threshold rule (target accepted precision ≥ 0.90 on val): met on D1 val (M3 τ=0.700 cov 4.0% prec 0.902; M1 τ=0.804 3.6% 0.919; M2 τ=0.870 4.2% 0.907); **infeasible on clean D2 val** → fallback recorded `target_met: false` (D-011).
- E8 selective prediction (`E8_selective_val.json`): AURC + accuracy@coverage 50/70/90; M3_D1 AURC 0.694, M3_D2 0.888.
- `make final-eval` ran once with frozen configs: ledger entries in `results/test_access_log.jsonl`; final test JSONs `final_{M1,M2,M3}_{D1,D2}_test.json`; D2 test robustness subset for deployed M3 `final_robustness_D2_M3.json`; results regenerated into `docs/RESULTS.md`.

## Final test numbers (one read)
| Dataset | Model | top1 | top5 | AUROC | ECE before→after | AURC | cov/prec at τ |
|---|---|---|---|---|---|---|---|
| D1 | M1 | 0.434 | 0.609 | 0.645 | 0.426→0.145 | 0.864 | 1.9% / 0.735 |
| D1 | M2 | 0.446 | 0.570 | 0.751 | 0.440→0.201 | 0.830 | 2.2% / 0.846 |
| D1 | M3 | 0.446 | 0.628 | 0.614 | 0.438→0.135 | 0.863 | 4.1% / 0.389 |
| D2 (clean) | M1 | 0.103 | 0.327 | 0.596 | 0.076→0.055 | 0.917 | 5.2% / 0.182 |
| D2 (clean) | M2 | 0.159 | 0.308 | 0.518 | 0.136→0.126 | 0.880 | 13.6% / 0.138 |
| D2 (clean) | M3 | 0.093 | 0.308 | 0.587 | 0.066→0.050 | 0.914 | 4.2% / 0.222 |

## Failure analysis
`results/failures/failures.json` + `docs/FAILURE_ANALYSIS.md`: census D2 test M3 = 107 known / 106 unknown; 97 known-wrong; 2 accepted known-wrong; 5 unknowns accepted as known; 103/107 known abstained. Selection rule (D-014): known-wrong ranked by p_known per identity, round-robin, 20 selected with `accepted_by_abstention` flag. Failure PNGs in `results/failures/`.

## Deviations
D-010 (embedding cache includes test rows; no test labels/metrics used before final eval), D-011 (threshold target infeasible on D2), D-012 (D2 robustness subset only for deployed M3; D1 test robustness subset skipped per clean-headline priority), D-013 (temperature chosen), D-014 (failure rule widened).

## Gate G4 evidence
`results/gates/g4.json` — E6/E7/E8 JSONs, final test JSONs, ledger, failures JSON, docs/FAILURE_ANALYSIS.md, RESULTS.md, tests.
