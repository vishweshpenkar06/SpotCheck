# Sprint 1 — Splits, metrics, degradation (indicative 5–6 days)
Master ref: §7.2, §7.3, §7.7, §11. Gate: **G1**. No model results yet — this sprint makes every later number trustworthy. All rules below use verified data facts from `00-analysis-verified-facts.md`.

## Tasks
### 1.1 Split protocol (`src/spotcheck/data/splits.py`) + leakage tests
**Unit of atomicity:** the raw image file (`image_id` = relative path). D1: 6,795 files / 6,825 annotation rows (30 files have 2 rows). D2: one row per image.

**D1 — LeopardID2022** (no timestamps exist → pHash near-duplicate clustering is the group unit)
1. Drop unreadable images (list kept). Mark `is_unlabeled` rows (`identity=="unknown"`, 19 rows on known-annotated frames) → excluded from every identity partition.
2. Drop identities with `<3` labeled rows → 132 ids excluded (count + rows reported). Eligible: **298 ids**. (`configs/data.yaml: min_images_per_individual: 3`, applied **before** holdout.)
3. **Open-set holdout (seeded 42/43/44):** seeded shuffle of eligible ids → first `round(0.15*298)=45` → `U_val`; next 45 → `U_test`; remaining **208 → Known**.
4. **Groups for Known ids:** per identity compute perceptual hash on the image (pHash/dHash 64-bit); union-find rows with Hamming ≤ threshold. **Validate threshold visually on 50 near-threshold pairs** (`results/eda/phash_threshold_audit.md`: contact sheet + chosen threshold; adjust once before freeze). Do **not** use M1 embeddings for grouping (M1 is an evaluated model and contaminated on D1); M1-cosine clustering allowed only as a reported sensitivity check. Merge groups sharing an `image_id`.
5. **Multi-identity files (11 known–known):** if both identities are Known → file stays wholly in `train` (never val/test) for both; if any involved identity is in `U_val`/`U_test` → drop that file from all identity partitions (`excluded_multid`, count reported). Known+unknown files: unknown row dropped, known row follows its identity's split.
6. **Per known identity group assignment** (`G` = number of groups):
   - `G ≥ 3`: sort groups by size descending → largest `G-2` groups → `train`; the remaining 2 groups → one `val_known`, one `test_known` (seeded choice).
   - `G = 2`: larger group → `train`, the other → `test_known` (no val).
   - `G = 1`: `train` only (count of such ids reported; not evaluable).
   Every known identity has ≥1 `train` row. Report realized partition sizes, ids per partition, and single-group id counts.

**D2 — LeopardID102** (clean headline dataset; tiny)
1. Labeled rows only: 717 rows / 101 identity folders; exclude `"unknown"` (`No_ID`, 148 rows); drop ids `<3` images (29 ids) → **72 eligible ids**.
2. **Open-set holdout (seeded):** `round(0.15*72)=11` → `U_val`, next 11 → `U_test`, remaining **50 Known**.
3. **Known ids:** use library `time_split` (per-identity time-aware 80/20): `test_known` = rows with `time_split=="test"` (ids with zero test rows reported — expected 34/101 originally; recompute on the 50 known), `train` = `time_split=="train"`. Carve `val_known` from the train portion: per known id, group train rows by `date` (parse from filenames; 19 undated rows are all No_ID → excluded already); hold out the latest date group as `val_known` if the id has ≥2 train dates, else no val. `U_val`/`U_test` identities: all their rows (dates handled; missing dates stay in U partition).
4. Report exact numbers: known ids with val, with test, train-only; undated rows; class imbalance.

**Outputs**
- `data/splits/{D1,D2}_seed{42,43,44}.csv`: `row_id, image_id, identity, source_dataset, split` where split ∈ `train, val_known, test_known, u_val, u_test, unlabeled_excluded, excluded_lt3, excluded_multid`; + `.sha256`.
- `results/split_summary.md` + `results/eda/split_stats.json` (per dataset × seed: rows/images/ids per partition, day/night, viewpoint, phash cluster count, single-group ids, multi-id handling counts).
- Cross-check sanity stats vs library `splits.OpenSetSplit` / `TimeProportionOpenSetSplit` on the same eligible df (random split, for reference only — a different protocol; state that).

**Required tests (`tests/test_splits.py`)**
- Every raw `image_id` in exactly one partition; no shared file across partitions (all rows of same `image_id` same partition).
- No `U_val`/`U_test` identity in `train`/`val_known`/`test_known`; `U_val ∩ U_test = ∅`; known/U sets disjoint.
- Every Known identity has ≥1 `train` row; no known identity appears only in val/test.
- No pHash-cluster / group (same image_id or same-image merge) crosses partitions.
- `is_unlabeled`, `excluded_lt3`, `excluded_multid` appear in no identity partition; counts match EDA profile.
- Same seed → byte-identical CSV (sha256 equal); seeds 42/43/44 produce different holdouts; D2 test rows respect per-id time order where dates exist.
- Synthetic tiny fixture covering G=1,2,3, multi-id file, known+unknown file, missing dates.

### 1.2 Metrics library (`eval/{metrics,openset,calibration}.py`) + known-answer tests
Document exact definitions in `results/metrics_definitions.md` and docstrings (frozen at G2):
- **Gallery/query hygiene:** gallery = `train` partition; self-match excluded (same `image_id`); ties in score broken by identity id; closed-set metrics computed on `*_known` queries only; queries with no gallery identity excluded and counted.
- **Closed-set:** top-1, top-5, balanced accuracy across individuals; per-viewpoint stratified metrics (left/right/other) stored alongside.
- **Open-set (unknown = positive class):** three scores `top1` similarity, `margin` (top1−top2), `softmax_T` (temperature tuned on val); AUROC, FPR@95TPR. Report both "unknown as positive" definition and n.
- **Confidence — two targets, never conflated:** (a) `p_known` = probability the query's animal is in the gallery (drives abstention); (b) `p_correct` = probability top-1 identity is correct (closed-set calibration). Define and calibrate both; store both in results.
- **Selective prediction:** accept queries with `p_known ≥ τ` descending; cohort = all val queries (known + unknown); **correct** = accepted known query with top-1 == true id; accepted unknown query = wrong; abstention = not accepted (not counted in accepted accuracy). risk = 1 − accuracy among accepted; coverage = accepted/total; AURC (trapezoid); accuracy at coverage 50/70/90%; report achieved coverage and risk at target precision with CI.
- **Calibration:** ECE-15 equal-width (primary; report bin edges + counts), adaptive-bin ECE (secondary), Brier, NLL; reliability diagrams. Isotonic checked with val k-fold/CV; temperature scaling default.
- **Uncertainty:** **identity-cluster bootstrap** (resample identities with replacement, all their queries; 1000×, seeded, percentile CI95) — query-level bootstrap understates uncertainty due to clustering; **paired bootstrap** for model A vs B differences; across-split-seed std for trained models.
- **Robustness:** every metric per transform × severity cell (including open-set AUROC under degradation).
- **Operational:** latency median/p95 over 200 runs after warmup; peak VRAM.
- **Known-answer tests (`tests/test_metrics.py`):** perfect AUROC=1.0 / reversed 0.0; hand-computed top-k; FPR@95TPR tiny array; ECE perfectly calibrated ≈0 + overconfident hand >0; AURC oracle < random; accuracy@coverage hand case; cluster bootstrap deterministic & CI contains point; paired bootstrap sign behavior; adaptive-bin ECE sanity.
- **Result JSON schema test (`tests/test_results_schema.py`):** metadata from runbook §6 required (`split_hash`, `config_hash`, `commit`, `seed`, `command`, etc.); metrics numeric; missing metadata → fail.

### 1.3 Degradation module (`src/spotcheck/degrade.py`) + tests + figure + audit
- 9 transforms × severity 1–5 per master §7.3; seedable; applied to the **D1 crop** (bbox +10% margin, from 512 crop cache) or **D2 full frame** for identity eval; also full D1 images for detector degradation tests. Params frozen in `configs/degrade.yaml`.
- Transforms: `ir_night` (grayscale, contrast 0.9→0.5, Gaussian noise σ 0.02→0.12, vignette 0.1→0.6), `motion_blur` (5,9,15,25,41 px; random angle), `defocus_blur` (σ 1,2,3,5,8), `low_res` (downscale 2,3,4,6,8 then bicubic up), `jpeg` (quality 60,40,25,15,8), `low_light` (gamma 1.5→3.5 + noise), `occlusion` (rectangles covering 10–50%), `partial_crop` (keep 90,75,60,45,30% of flank, random side, resize to original), `cctv_preset` (ir_night + motion_blur + low_res + jpeg matched severity).
- Tests (`tests/test_degrade.py`): shape+dtype preserved; same seed identical; different seed differs; monotonic quality proxy per transform. Proxy: PSNR vs original for blur/noise/compression/low_res/ir_night/low_light; deterministic **retained-area fraction** for occlusion/partial_crop (PSNR/Laplacian is not monotonic for partial crops — documented exception). Verify monotonicity over a small image batch, not a single lucky image.
- Figure `results/figures/degradation_examples.png` (2 images × 9 transforms × sev 1/3/5) + `results/degrade_audit.md` (proxy table + written visual check; adjust params before G2 if unrealistic).

### 1.4 Evaluation harness + utils
- `eval/harness.py`: `evaluate(embed_fn | score_fn, split_csv, model_cfg, degrade=None, limit=None) -> metrics JSON`; supports resumable cells (`results/metrics/cells/…`), computes all metrics above, writes full metadata.
- `utils/{seed,config,hashing,logging,time}.py`: set_seed, config load+hash, git commit hash, run_id, per-epoch/JSONL logger.
- Scripts: `scripts/make_splits.py`, `scripts/degrade_fig.py`, `scripts/eval_dummy.py` (dummy embedder end-to-end on val, validates schema, marked dummy); `make splits`, `make degrade-fig`, `make test`, `make lint`; CI green.

## Gate G1 acceptance (`docs/sprint_reports/sprint_1.md`, `results/gates/g1.json`)
| # | Criterion | Evidence |
|---|---|---|
| G1.1 | All split leakage tests pass; splits D1+D2 × seeds 42/43/44 + sha256 | `tests/test_splits.py`, `data/splits/*.csv(.sha256)`, `results/split_summary.md` |
| G1.2 | pHash threshold audit + library split cross-check | `results/eda/phash_threshold_audit.md`, `results/split_summary.md` |
| G1.3 | Metric definitions + known-answer tests pass (incl. cluster/paired bootstrap, dual confidence targets) | `tests/test_metrics.py`, `results/metrics_definitions.md` |
| G1.4 | Degradation tests + figure + audit | `tests/test_degrade.py`, `results/figures/degradation_examples.png`, `results/degrade_audit.md` |
| G1.5 | Harness end-to-end dummy run validates result schema | `results/metrics/dummy_*.json`, `tests/test_results_schema.py` |
| G1.6 | `make gate 1` exits 0; tag `gate-g1` | `results/gates/g1.json` |

STOP if a leakage test cannot pass or D2 splits leave too few evaluable known ids to be meaningful (report counts + options before Sprint 2).
