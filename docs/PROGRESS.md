# Progress log (updated 2027-01-01)

## Final state of this build session — Sprints 0–7 executed end-to-end
- **Sprint 0 (G0 PASS):** repo skeleton + governance, uv Python 3.12 venv (PyTorch 2.16.0+cu132, CUDA on RTX 3050 4 GB), D1 LeopardID2022 (8.56 GB) + D2 LeopardID102 (815 MB) downloaded & verified, unified parquet (7,690 rows, 0 unreadable), crop caches 256/512 (7,690 each), EDA + contamination audit, manifest sha256, licenses/ledger.
- **Sprint 1 (G1 PASS):** pHash-audited leak-proof splits (D1/D2 × seeds 42/43/44 + sha256), metrics library with known-answer tests, degradation module (9 × 5) + figure/audit, dummy harness schema check.
- **Sprint 2 (G2 PASS):** E1 M0 reduced, E2 M1/M2 (D1+D2), E2b leakage/contamination audit, E3 D1 val robustness subset (54 cells), YOLO11n detector v0 (mAP50 0.987/mAP50-95 0.736, ONNX), spike live clip, protocol-freeze-v1 tag.
- **Sprint 3 (G3 PASS):** M3 ArcFace fine-tune, no_aug & degrade_aug runs (8 epochs, seed 42, 2.25 GB peak VRAM), E4/E5 tables.
- **Sprint 4 (G4 PASS):** E6 signal = top1_sim; E7 temperature calibration (isotonic reported); E8 selective metrics; thresholds per dataset (target 0.90 met on D1 val at ~4% coverage, infeasible on D2 → D-011); final-eval once on D1+D2 test for M1/M2/M3 (ledgered); failure analysis (20 rule-selected); D2 test robustness subset for deployed M3.
- **Sprint 5A (G5A PASS):** detector v0 finalised, viewpoint oracle/classifier/policy measured (unrestricted policy), `pipeline.Identifier`, E10 conditions (detector≈GT crops on D1; detector-crop hurts D2), deployed calibration (M3, D2 detector-crop, τ 0.459 target_met false), live v1 evidence + HTTP flow.
- **Sprint 5B (G5B PASS):** M4 SIFT re-rank evaluated (hurts ID; used for match view only), 20 match examples, E9, E11.
- **Sprint 6 (G6 PASS):** FastAPI (/identify,/health,/version,/live...), Gradio demo, CLI, full live CCTV screen (MJPEG + hitbox + freeze & identify + security), latency profile, product smoke evidence, Docker files.
- **Sprint 7 (G7 PASS):** README, HOW_IT_WORKS (+ interview Q&A), ETHICS, MODEL_CARD, FAILURE_ANALYSIS, FRESH_CLONE, LAUNCH_PACK, OWNER_MANUAL_CHECKS, verify_numbers report.

## Key numbers (from results/)
- Clean D2 final test (full-frame, 107 known queries): M3 top1 0.093 / AUROC 0.587 / ECE 0.066→0.050; M1 0.103 / 0.596; M2 0.159 / 0.518.
- D1 val (contaminated for M1/M3): M3 no_aug 0.476 / AUROC 0.732; degrade_aug 0.457; M1 0.423; M2 0.423; M0 0.020 (reduced).
- Leakage inflation random vs grouped splits: +13.1 pts (M1), +24.5 pts (M2). Contamination: M1 pretraining saw all 430 D1 ids; D2 absent.
- Robustness D1 val: cctv_preset s3 top1 0.041(M1)/0.045(M2); jpeg mildest 0.372/0.363.
- Detector YOLO11n v0: P 0.956 / R 0.969 / mAP50 0.987 / mAP50-95 0.736.
- Live screen: offline 42.7 fps loop; detect 22.7 ms; pipeline median 311 ms; HTTP flow (upload→source→freeze→resume→snapshot→stop) OK.

## Deviations of note
D-010 (cache incl. test images; no labels used before final eval), D-011 (0.90 precision target infeasible on D2; fallback recorded), D-012 (budget reductions: 8 epochs/1 seed M3, YOLO11n-only v0, E3 subset, SIFT M4, no reverse E11), D-013 (temperature chosen), D-014 (failure rule widened), D-015 (ONNX CPU detect), D-016 (deploy M3 tie-break / detector crop hurts D2), D-017.

## Remaining owner-only work (Sprint 8)
Record demo video, make repo public, post, outreach for feedback, read HOW_IT_WORKS aloud / mock interview, manual webcam/RTSP check.

## Docker image build (2027-01-01)
- `docker build -f docker/Dockerfile -t spotcheck-api:test .` succeeded: `spotcheck-api:test` 3.59 GB (CPU PyTorch); container import smoke `import spotcheck, spotcheck.api` OK.
- Compose file mounts data/interim, data/splits, checkpoints, configs/calibration.json read-only at runtime; nothing data/weights baked into the image.

## HF dataset search + M3D2 training (2027-01-01, owner request)
- Search results: `docs/HF_DATASETS.md` — `WildCAT-Datasets/LeopardID102` (clean; zip sha256 = local D2), HF mirror of LeopardID2022 under `test-authoring/leopard-spot-reid-cpu-student-from-matcher` (full archive sha256 = local D1; CPU subset 3,845 photos / 431 ids; metadata fetched to `data/raw/hf/leopard_cpu_subset/`), `WildlifeReID-10k` HF repo empty.
- Trained **M3D2** on LeopardID102 train split only (50 ids, 265 rows, 16 epochs, best epoch 9): val top1 0.205 / AUROC 0.581; final D2 test (ledgered once): **top1 0.150 / top5 0.318 / AUROC 0.596 / ECE 0.122→0.099 / AURC 0.866**; τ 0.774 target_met false (cov 3.8%, prec 0.125). Beats D1-trained M3 on clean D2 test top1 (0.093) and AUROC (0.587). Deploy pipeline unchanged (M3).
- Files: `scripts/train_d2.py`, `scripts/final_eval_d2trained.py`, `checkpoints/m3d2_seed42.pt`, `results/metrics/{m3d2_seed42_best,M3_M3D2_D2_val,final_M3D2_D2_test}.json`, E6/E7/E8 updated with M3D2_D2, `docs/RESULTS.md` regenerated.
