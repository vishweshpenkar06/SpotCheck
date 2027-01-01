# Metric definitions (frozen at G2, protocol-freeze-v1)

Code of record: `src/spotcheck/eval/metrics.py`, `src/spotcheck/eval/calibration.py`, `src/spotcheck/eval/harness.py`.
All metrics are written to `results/metrics/*.json` with metadata (`run_id, experiment, model, dataset, split,
split_hash, seed, config_hash, commit, timestamp, command`).

## Retrieval / scoring
- Gallery = `train` partition rows of the split CSV; query = `val_known` ∪ `u_val` (val) or `test_known` ∪ `u_test` (test).
- Cosine similarity on L2-normalised embeddings. Self-match excluded: gallery rows with the same `image_id`
  (raw image file key) as the query are masked to −∞.
- Per-individual score = **max** cosine over that individual's gallery rows (top-2 mean also stored in prediction meta).
- Individuals ranked by score desc; ties broken by individual id ascending. Top-1 / top-5 / top-3 candidates from this ranking.
- Prediction artifacts: `data/interim/preds/{model}_{dataset}_{split}_seed{seed}.parquet`
  (`row_id, image_id, identity, is_unknown, viewpoint, top1, top1_sim, top2, top2_sim, margin, top5, cand_ids, cand_scores, softmax_1`).

## Closed-set (known-individual queries only)
- **top-1 accuracy** = fraction of known queries with `top1 == identity`.
- **top-5 accuracy** = fraction with true identity in top-5 candidates.
- **balanced top-1** = mean of per-identity top-1 recall over identities present in the known queries.
- **worst-decile recall** = mean recall of the bottom 10% identities (by recall), `ceil(0.1·N_ids)` identities.
- **viewpoint-stratified** = closed metrics in `left`, `right`, and `other` (back/front/down/null collapsed) for D1.

## Open-set (unknown = positive class)
- Confidence signals: `top1_sim`; `margin` = top1_sim − top2_sim; `softmax_1` / `softmax_T` = max softmax over
  individual scores at temperature 1 / tuned T.
- **AUROC** = P(signal_known > signal_unknown) with ties = 0.5 (implemented as rank ROC-AUC with label=1 for unknown, score=−signal).
- **FPR@95TPR** = false-positive rate (fraction of knowns flagged as unknown) at the threshold where TPR on unknowns ≥ 0.95.
- All three signals are reported for every run; the single chosen signal is fixed on validation in Sprint 4 (`configs/eval.yaml`).

## Confidence targets (never conflated)
- `p_known` = P(query animal is in the gallery | evidence) — drives abstention. Calibrated by temperature scaling
  `max softmax(candidate scores / T)` with T fitted on validation by BCE, or isotonic regression on the chosen signal.
- `p_correct` = P(top-1 identity correct | known query) — closed-set calibration. Temperature scaling fits T by NLL
  of the true class over candidate scores; isotonic regression fits correctness on known queries.
- Calibration is fitted **per dataset on its own validation split** (τ and T are never transferred D1↔D2).

## Selective prediction
- Cohort = all queries (known + unknown). Accept queries in decreasing confidence (`p_known` ≥ τ in deployment;
  curve uses the chosen confidence signal).
- Correct = accepted known query whose top-1 == true identity. An accepted unknown query is always wrong.
  Abstained queries are not accepted and do not count in accepted accuracy.
- coverage = accepted / total; risk = 1 − accuracy among accepted; AURC = trapezoid area under (coverage, risk)
  including origin (0,0); accuracy@coverage c = accuracy among the top `ceil(c·N)` queries by confidence.
- Threshold rule: smallest τ on validation with accepted precision ≥ 0.90 (maximises coverage); if infeasible, best achievable ≥ 0.85 with deviation.

## Calibration metrics
- ECE-15 equal-width bins on [0,1] over predictions vs binary outcome; bin edges, counts, mean confidence and mean accuracy stored.
- Adaptive ECE with 10 equal-count quantile bins; Brier score; NLL with ε = 1e-6.

## Uncertainty
- **Identity-cluster bootstrap** (default 1000 resamples, seed 12345, CI 95%, percentile): resample identities with
  replacement keeping all their queries (query-level bootstrap understates uncertainty).
- **Paired bootstrap** for model A − model B differences on the same resamples (`p(diff > 0)` reported).
- Across-seed mean ± std for trained models when >1 training seed exists; `n=1` reported explicitly otherwise.

## Robustness
- Each metric computed per transform × severity cell (9 transforms × severities 1–5), on validation (full grid) and
  on test via frozen allowlisted subset (`configs/eval.yaml: final_robustness_subset`). Includes open-set AUROC under degradation.

## Operational
- Median and p95 latency over 200 runs after warmup; peak VRAM (`torch.cuda.max_memory_allocated`).

## Thresholds / statuses
- Status logic: no box → `NO_LEOPARD`; tiny/low-quality box (short side < 32 px or area < 0.5% or Laplacian var < 1.0)
  → `LOW_QUALITY`; `p_known` < τ → `UNKNOWN`; else `OK` with top-3 candidates (score + calibrated confidence).
