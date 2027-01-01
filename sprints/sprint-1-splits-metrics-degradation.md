# Sprint 1 — Leak-proof splits, metrics, degradation (indicative 4–5 days)
Master ref: §7.2, §7.3, §7.7, §11. Gate: **G1**. No model results yet — this sprint makes every later number trustworthy.

## Tasks
### 1.1 Split protocol (`src/spotcheck/data/splits.py`) + tests
Implemented exactly as below; all thresholds in `configs/data.yaml`; frozen in `results/split_summary.md`.

**Inputs:** unified parquet (Sprint 0). **Unit:** one row per sighting; all rows of the same `image_id` are inseparable.

1. **Excluded, never in identity splits:** rows with `identity == "unknown"` (D1 `____`, D2 `No_ID`) → `is_unlabeled`, counted separately. Corrupt images already dropped. Identities with `< 3` labeled rows → `excluded_lt3`, counted per dataset.
2. **Open-set identity holdout (seeded):** among eligible labeled identities `N`: sample `round(0.15*N)` → `U_val`; sample `round(0.15*N)` from remainder → `U_test` (disjoint). Rest = `Known`. (Stratify by image-count quantiles if trivial; otherwise plain seeded sample — document.)
3. **Groups (leakage-safe units)** for `Known`:
   - Base: rows sharing `image_id` (multi-sighting frame).
   - Within identity: if timestamps have time-of-day → burst chains with gap ≤ `burst_minutes: 10`; else if `date` present → `(identity, date)`; else pHash near-duplicate union-find within identity (Hamming ≤ threshold in `configs/data.yaml`).
   - Union-merge any groups that share an `image_id` across identities; a multi-identity merged group is always assigned to `train` (never val/test) to avoid splitting a frame.
4. **Partition known identities per identity, group-atomic:**
   - Sort groups by earliest timestamp/date (else seeded shuffle).
   - `G ≥ 3`: first `G-2` groups → `train`, group `G-1` → `val_known`, group `G` → `test_known`.
   - `G = 2`: group 1 → `train`, group 2 → `test_known` (no val for this id).
   - `G = 1`: `train` only (not evaluable; reported).
   Every known identity has ≥1 `train` row. Multi-identity merged group → `train` as above.
5. **D2 (LeopardID102) variant:** use the library's `time_split` for known identities: `train` = `time_split=="train"`, `test_known` = `time_split=="test"`. Carve `val_known` from the train portion: latest date-group per known identity (same grouping rule); ids with a single train date → no val. `U_val`/`U_test` holdout as step 2 applied to D2 identities. Report exact counts.
6. **Partitions written:** `train` (gallery for val and test), `val_known`, `test_known`, `u_val`, `u_test` (+ excluded counts). Deployment-style gallery variant `train ∪ val_known` is computed for test only and reported separately (never used for tuning).
7. **Outputs:** `data/splits/{D1,D2}_seed{42,43,44}.csv` (`row_id,image_id,identity,source_dataset,split`) + `.sha256`; `results/split_summary.md` + `results/eda/split_stats.json` (counts per partition: images, rows, identities, unknown rows, day/night, viewpoint; D2 time_split). Cross-check with `splits.OpenSetSplit` / `TimeProportionOpenSetSplit` stats and include both.

**Required tests (`tests/test_splits.py`) — all must pass:**
- No row in two partitions; same `image_id` never in two partitions.
- No `U_val`/`U_test` identity appears in `train`, `val_known`, `test_known`; `U_val ∩ U_test = ∅`; known vs unknown id sets disjoint.
- Every known identity has ≥1 `train` row.
- No group (burst/date/pHash/same-image) crosses partitions.
- `is_unlabeled` rows appear in no identity partition.
- Same seed → byte-identical CSV (`sha256` equal); seeds 42 vs 43 differ in identity holdout; `D2` test rows are the library time-aware rows and dates are time-ordered per identity when dates exist.
- Excluded `<3` ids counted and absent from splits.
- Synthetic fixture test (tiny hand-built df) covering G=1,2,3 and multi-sighting image.

### 1.2 Metrics library (`src/spotcheck/eval/metrics.py, calibration.py, openset.py`) + known-answer tests
Definitions (documented once in `results/metrics_definitions.md` + docstrings):
- **Closed-set:** top-1/top-5 accuracy, balanced accuracy across individuals (known queries only, gallery = train identities).
- **Open-set (unknown = positive class):** confidence signal (top1/margin/softmax-T — all three computed; chosen later on val in Sprint 4); AUROC; FPR@95TPR (threshold where TPR on unknowns = 95%).
- **Selective prediction:** accept in decreasing confidence order; coverage = accepted/total; risk = 1 − accuracy among accepted; **correct** = accepted known query with top-1 == true identity; accepted unknown query (any identity predicted) is always wrong; abstention is not accepted. AURC = area under risk-coverage (trapezoid); accuracy at coverage 50/70/90%.
- **Calibration:** ECE with 15 equal-width bins on top-1 confidence over known queries (state bin edges in docstring); reliability diagram; temperature scaling & isotonic fit on validation only (in Sprint 4).
- **Operational:** latency median/p95 over 200 runs after warmup; peak VRAM.
- **Uncertainty:** bootstrap CI95 over queries, 1000 resamples, percentile, seeded.
- **Robustness:** any metric computed per transform × severity cell.
- **Known-answer tests (`tests/test_metrics.py`):** perfect ranker AUROC=1.0 / reversed 0.0; hand-computed top-k; FPR@95TPR tiny array; ECE of perfectly calibrated synthetic ≈0 and of overconfident case > 0 (hand value); AURC of oracle ranking lower than random ranking; accuracy@coverage hand case; bootstrap deterministic + CI contains point estimate.
- **Result JSON schema** (`tests/test_results_schema.py`): metadata fields from `01-agent-runbook.md` §6 required; `split_hash` non-empty; metrics numeric.

### 1.3 Degradation module (`src/spotcheck/degrade.py`) + tests + figure
- 9 transforms × severity 1–5 per master §7.3 table; seedable, applied to the **animal crop** for identity eval (D1 bbox crop +10% margin; D2 full frame), and optionally to full images for detector tests. Parameters frozen in `configs/degrade.yaml` (starting values from plan; change only before any reported experiment).
- Transforms: `ir_night` (grayscale, contrast 0.9→0.5, Gaussian noise σ 0.02→0.12, vignette 0.1→0.6), `motion_blur` (lengths 5,9,15,25,41 px, random angle), `defocus_blur` (σ 1,2,3,5,8), `low_res` (downscale 2,3,4,6,8 then bicubic up), `jpeg` (quality 60,40,25,15,8), `low_light` (gamma 1.5→3.5 + noise), `occlusion` (random rectangles covering 10–50%), `partial_crop` (keep 90,75,60,45,30% of flank, random side, resize to original), `cctv_preset` (ir_night + motion_blur + low_res + jpeg at matched severity).
- **Tests (`tests/test_degrade.py`):** output shape + dtype preserved; same seed → identical; different seed differs; quality proxy decreases monotonically with severity for each transform. Proxy per transform: mean PSNR vs original for blur/noise/compression/low_res/ir_night/low_light; **deterministic area-retained fraction** for occlusion/partial_crop (Laplacian/PSNR is not guaranteed monotonic for partial crops — log this exception in the module docstring and VERIFY_LOG).
- **Figure + audit:** `results/figures/degradation_examples.png` (2 images × 9 transforms × severity 1/3/5) and `results/degrade_audit.md` (proxy values per cell + agent's written visual check of realism; if any transform looks unrealistic, adjust params before freeze and log).

### 1.4 Evaluation harness + config/log utilities
- `src/spotcheck/eval/harness.py`: `evaluate_embedder(embed_fn, split_csv, dataset_meta, degrade=None, limit=None) -> metrics dict` writes JSON with full metadata; supports cell-level resume.
- `src/spotcheck/utils/{seed,config,hashing,logging,time}.py`: set_seed, config load + hash, git commit hash, run_id, JSON logger.
- `scripts/make_splits.py`, `scripts/degrade_fig.py`, `scripts/eval_dummy.py` (dummy embedder proves harness end-to-end on val split; output JSON validates schema, marked dummy).
- CI green; `make splits`, `make test`, `make lint`.

## Gate G1 acceptance (`docs/sprint_reports/sprint_1.md`, `results/gates/g1.json`)
| # | Criterion | Evidence |
|---|---|---|
| G1.1 | All split leakage tests pass; splits for D1+D2 × seeds 42/43/44 with sha256 | `tests/test_splits.py`, `data/splits/*.csv(.sha256)`, `results/split_summary.md` |
| G1.2 | Library split cross-check saved | `results/split_summary.md` |
| G1.3 | Metric known-answer tests pass | `tests/test_metrics.py`, `results/metrics_definitions.md` |
| G1.4 | Degradation tests pass + figure + audit | `tests/test_degrade.py`, `results/figures/degradation_examples.png`, `results/degrade_audit.md` |
| G1.5 | Harness runs end-to-end with dummy embedder and validates schema | `results/metrics/dummy_*.json`, `tests/test_results_schema.py` |
| G1.6 | `make gate 1` exits 0; tag `gate-g1` | `results/gates/g1.json` |

STOP if a leakage test cannot pass or a split rule is ambiguous in a way that changes results → deviation + owner question.
