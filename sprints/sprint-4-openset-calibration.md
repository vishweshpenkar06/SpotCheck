# Sprint 4 — Open-set confidence, calibration, selective prediction, final test eval (indicative 6–8 days)
Master ref: §7.6, §7.7, §7.8, §8 (E6–E8, failure analysis). Gate: **G4**.
**Only sprint with sanctioned test reads** (`make final-eval` once per frozen config/dataset; every read → `results/test_access_log.jsonl`). Validation is the source of all choices. **Never transfer τ or T across D1↔D2** — fit per dataset on its own validation split. Headline clean dataset = D2; D1 reported separately with contamination label for M1/M3.

## Tasks
### 4.1 E6 — choose confidence signal (validation; both datasets)
- Signals per query: `top1` similarity, `margin` (top1−top2), `softmax_T` (max softmax over individual scores; T tuned on val). Models: M1, M2, M3-best.
- Metrics per dataset val (D1, D2): AUROC (unknown=positive) + FPR@95TPR → `results/metrics/E6_confidence_signals_val.json`.
- **Frozen selection rule:** choose the signal with best mean validation AUROC rank across D1 and D2 val (tie → D2 val); record in `configs/eval.yaml` (`confidence_signal`). No test use.

### 4.2 Threshold rule (abstention) — per-dataset validation only
- Rule in `eval.yaml`: `{type: target_precision, value: 0.90, on: val, per_dataset: true}` — for D1 and for D2 separately: scan candidate thresholds τ on `p_known`; accepted = `p_known ≥ τ`; **correct** = accepted known query with top-1 id == true id; accepted unknown query = wrong; choose smallest τ attaining accepted precision ≥ 0.90 (maximize coverage); report val τ, precision, achieved coverage, unknown rejection rate, CI. If 0.90 infeasible on a dataset's val → choose the highest coverage achieving the best achievable precision ≥ 0.85 and log deviation (no test peeking).
- Store `configs/eval.yaml` per-dataset thresholds; **deployed default τ = D2-fitted** (clean new-individual condition); D1 threshold kept for D1 reporting. Test rows never used to pick τ.

### 4.3 E7 — calibration (fit per dataset on val)
- Fit on val: temperature scaling over candidate scores → `p_known` and `p_correct`; isotonic regression on chosen signal → `p_correct` (with val k-fold CV check — isotonic overfits easily with ~45 unknown identities; temperature scaling is the default unless CV clearly favours isotonic).
- Metrics: ECE-15 (primary; bin edges + counts reported), adaptive-bin ECE, Brier, NLL; before vs after; reliability diagrams. Outputs `results/metrics/E7_calibration_val.json` + `results/figures/reliability_{dataset}_val_{before,after}.png`; chosen methods frozen in `configs/eval.yaml`.

### 4.4 E8 — selective prediction (validation)
- Risk-coverage curves + AURC + accuracy at coverage 50/70/90% + risk at achieved coverage for target precision; per model (M1, M2, M3-best; M0 reduced if available), per dataset; `results/metrics/E8_selective_val.json` + `results/figures/risk_coverage_{dataset}_val.png`.
- Report worst-identity recall tail (bottom 10% identities by recall) as a meta metric.

### 4.5 `make final-eval CONFIG=configs/eval.yaml` — ONE sanctioned run per dataset (D1, D2)
- Script preconditions: tag `protocol-freeze-v1` exists; split hashes + config hashes match `PROTOCOL_FREEZE`; append ledger entries `{timestamp, commit, config_hash, split_hash, seed, dataset, partitions_read:["test_known","u_test"]}` to `results/test_access_log.jsonl` (one per dataset read).
- Computes on **D1 test** and **D2 test** (per-dataset val-fitted signal/τ/calibration, never transferred): closed top1/top5/balanced; open AUROC/FPR@95TPR; calibrated ECE (both targets) before/after + reliability diagrams; risk-coverage/AURC; accuracy@coverage; worst-identity tail. Models: M1, M2, M3 (best config; M0 reduced on D1 if runtime allowed, else `NOT RUN` note).
- **Test robustness (frozen subset in `configs/eval.yaml`):** for M1, M2, M3 on D2 test (clean headline) — default full 9 transforms × 5 severities if budget allows; minimum frozen subset = {cctv_preset, ir_night, motion_blur, low_res, jpeg, low_light} × {1,3,5} (18 cells × 3 models, resumable). D1 test robustness optional; D1 val grid remains primary for D1.
- Outputs: `results/metrics/final_{D1,D2}_*.json`, figures `reliability_{dataset}_test_*.png`, `risk_coverage_{dataset}_test.png`, `robustness_{dataset}_test_*.png`; regenerate `docs/RESULTS.md` with contamination labels + test-ledger IDs.
- **Bug rule:** if a bug invalidates the run → fix validated on val → log deviation → re-run once → ledger second entry with reason → notify owner. No other test reads in this or later sprints outside allowlisted final scripts.

### 4.6 Failure analysis (required; rule-based, identity-stratified)
- Census of test errors first (all accepted + rejected known mis-IDs, unknown accepted as known, known abstained): counts, per-identity table.
- **Selection rule (fixed, not hand-picked):** among `test_known` accepted (p_known ≥ τ) queries with wrong top-1, sort each identity's errors by confidence desc, then round-robin across identities (worst identity first) to select **20** → save crops + meta to `results/failures/failures.json` + PNGs in `results/failures/`.
- `docs/FAILURE_ANALYSIS.md`: groups (viewpoint mismatch, low light/night, partial view/occlusion, look-alike individuals, label noise/ambiguous box, detector crop miss); count caught vs missed by abstention; note dataset (D1 vs D2) and contamination caveat; include worst-identity tail discussion.
- Optional contrast set: 20 accepted correct predictions by same rule (report only if used).

### 4.7 M3 robustness grid (val) + RESULTS tables
- If not finished in Sprint 3: M3 val robustness grid on D1 val + D2 val (full-frame; detector-crop variant noted separately) → E3 cells + figures; update `docs/RESULTS.md` (E4–E8 + robustness).

## Gate G4 acceptance (`docs/sprint_reports/sprint_4.md`, `results/gates/g4.json`)
| # | Criterion | Evidence |
|---|---|---|
| G4.1 | Signal chosen on val (rule applied) + per-dataset τ recorded | `configs/eval.yaml`, `results/metrics/E6_*.json` |
| G4.2 | Calibration per dataset (val), ECE before/after (both targets, ECE-15 + adaptive + Brier/NLL) + reliability diagrams | `E7_*.json`, `results/figures/reliability_*_val_*.png` |
| G4.3 | Selective prediction E8 + worst-identity tail | `E8_*.json`, `results/figures/risk_coverage_*_val.png` |
| G4.4 | `make final-eval` ran (D1+D2 test); ledger entries exist; final JSONs saved | `results/metrics/final_*.json`, `results/test_access_log.jsonl` |
| G4.5 | Failure analysis: 20 rule-selected identity-stratified failures + census + doc | `results/failures/failures.json`, `docs/FAILURE_ANALYSIS.md` |
| G4.6 | RESULTS.md regenerated (val + final test tables with contamination labels, numbers from files) | `docs/RESULTS.md` |
| G4.7 | `make gate 4` exits 0; tag `gate-g4` | `results/gates/g4.json` |

STOP: any need to change protocol after seeing test results → deviation + owner approval before continuing.
