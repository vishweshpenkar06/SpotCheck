# Sprint 5B — M4 re-ranking, match view, E9, E11 — Gate G5B report (2027-01-01)

**Gate verdict: PASS** (`results/gates/g5b.json`).

## Done
- M4 local re-ranking (`src/spotcheck/models/rerank.py`, `scripts/run_rerank.py`): SIFT+RANSAC inliers over top-10 candidates × 2 gallery crops (kornia LightGlue/LoFTR path implemented but not used — SIFT fallback per plan; D-012). Recall@10 ceiling 0.425 on D2 val.
- E9 (`E9_rerank_val.json`): baseline (M3 D2 val) top1 0.178 / AUROC 0.585; blending local scores hurts: α=0.5 top1 0.014, α=0.75 0.082, α=1.0 = baseline. **Decision:** local matching is used only for the match-view explanation, not identification. Negative result reported.
- Match view (`src/spotcheck/explain/match_view.py`): side-by-side with matched keypoints + baked caption "Supports expert review. Not proof of identity."; 20 examples in `results/figures/match_examples/` (+ index.json); wired into pipeline `match_view_png_base64`.
- E11 (`E11_d1_to_d2_val.json`): D1→D2 clean test (full-frame): M1 top1 0.103 / AUROC 0.596; M2 0.159 / 0.518; M3 0.093 / 0.587; D2 detector-crop val conditions from E10. Reverse D2→D1 not run (D-012).

## Deviations
D-012 (SIFT fallback; D2 val only; reverse E11 skipped).

## Gate G5B evidence
`results/gates/g5b.json` — E9 JSON, E11 JSON, 20 match-example PNGs, tests pass.
