# Sprint 5B — M4 re-ranking, match view, E9, E11 cross-dataset (indicative 4–5 days)
Master ref: §7.4 (M4), §7.10, §8 (E9, E11). Gate: **G5B**. Validation first; headline clean dataset = D2; test via allowlisted final script + ledger.

## Tasks
### 5B.1 M4 — local-feature re-ranking (`src/spotcheck/models/rerank.py`)
- Matcher: `kornia.feature.LightGlue` (preferred, Apache-2.0) or `LoFTR`; `[VERIFY]` weight URLs + GPU memory at crop size 512; fallback `pip install git+https://github.com/cvg/LightGlue.git` (Apache-2.0); final fallback SIFT-inlier rerank if both fail. Record choice in VERIFY_LOG/DEVIATIONS.
- Pipeline: embedder top-K candidates (K=10 individuals), top-3 gallery images per candidate (by embedding); match query crop vs gallery crop (512×512) → local match score (good matches / inliers); final score = `alpha * embed_sim + (1-alpha) * norm_match_score`, alpha tuned on val ∈ {0, 0.25, 0.5, 0.75, 1.0}; config `configs/models/m4_rerank.yaml`.
- **Report recall@10 of the embedder stage** (the ceiling M4 can reorder) per dataset/model — M4 cannot fix a top-10 miss.
- Cost control on RTX 3050: batch matches, cap gallery images; measure median/p95 per query → `results/metrics/rerank_latency.json`. No per-frame re-ID in live mode (freeze-only).

### 5B.2 E9 — does re-ranking help? (validation; both datasets)
- M-best vs M4 on D1 val (contaminated label if M1/M3-based) and **D2 val clean**: closed top1/top5/balanced, open AUROC/FPR@95TPR, selective metrics, face validity checks; `results/metrics/E9_rerank_val.json`. Choose final config on D2 val (clean; tie → D1 val); freeze. Report honest negative results.
- Final test numbers for M4 via allowlisted final script in Sprint 6 (ledger) or as part of `make final-eval` extension — must be logged.

### 5B.3 Match view (`src/spotcheck/explain/match_view.py`)
- Input: query crop + matched gallery image + matched keypoints (from M4 matcher or SIFT-inlier fallback). Output side-by-side PNG with match lines, labels `Query` / `Gallery: <identity> (score)`, and baked caption **"Supports expert review. Not proof of identity."**
- Wire into pipeline: `match_view_png_base64` for top candidate (None if matcher unavailable / LOW_QUALITY); latency logged. 20+ val examples → `results/figures/match_examples/<query_id>.png`; tests: PNG bytes, caption present, no-match graceful. UI uses same caption verbatim.

### 5B.4 E11 — cross-dataset generalization
- **D1 → D2 (headline clean)**: embedder (fine-tuned on D1 train) tested on D2 using D2 protocol (unknown holdout + library time split; D2 has no GT boxes): (i) full-frame embeddings, (ii) detector-crop embeddings (detector from 5A) → `results/metrics/E11_d1_to_d2_val.json` (+ final via ledger). Report domain gap honestly (D2 full frames small animal; D1 crops vs D2 full frame is not apples-to-apples — always report the D2 detector-crop condition separately).
- Reverse D2 → D1: only if budget (D2 tiny, 50 known ids); otherwise note skipped.
- Add 2–3 lines on cross-dataset limit to `docs/MODEL_CARD.md` draft.

### 5B.5 Regenerate RESULTS.md + EXPERIMENT_LOG
- `make report` includes E9/E10/E11 + match example list + M4 recall@10 ceiling.

## Gate G5B acceptance (`docs/sprint_reports/sprint_5b.md`, `results/gates/g5b.json`)
| # | Criterion | Evidence |
|---|---|---|
| G5B.1 | M4 implemented, matcher verified, recall@10 ceiling + latency recorded | `src/spotcheck/models/rerank.py`, `results/metrics/rerank_latency.json`, VERIFY_LOG |
| G5B.2 | E9 val D1 + D2 (clean); config chosen on D2 val | `results/metrics/E9_rerank_val.json` |
| G5B.3 | Match view + 20+ captioned PNG examples; pipeline field populated; tests pass | `results/figures/match_examples/`, `tests/test_match_view.py` |
| G5B.4 | E11 D1→D2 saved (val + final ledger) | `results/metrics/E11_*.json`, ledger |
| G5B.5 | RESULTS.md regenerated | `docs/RESULTS.md` |
| G5B.6 | `make gate 5b` exits 0; tag `gate-g5b` | `results/gates/g5b.json` |

Deferred (Q4 — do NOT start without owner): E12 CzechLynx (needs Kaggle), Telegram bot, priors M5.
