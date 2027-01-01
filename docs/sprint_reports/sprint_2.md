# Sprint 2 — Baselines, audit, robustness, detector v0, protocol freeze — Gate G2 report (2027-01-01)

**Gate verdict: PASS** (`results/gates/g2.json`).

## Done
- M1 MegaDescriptor-T-224 frozen and M2 DINOv2 ViT-S/14 frozen embeddings (caches in `data/interim/embeddings/`), val predictions for D1 & D2 (`E2_M1_*`, `E2_M2_*`); M0 SIFT+RANSAC reduced protocol E1 (`E1_M0_D1_val.json`).
- E2b audit (`E2b_audit.json`, `results/eda/e2b_audit.md`): random-vs-grouped leakage inflation M1 +0.131, M2 +0.245; contamination gap M1−M2 D1 0.000, D2 +0.027.
- E3 robustness grid (54 cells: D1 val, M1/M2, 9 transforms × severities 1/3/5), summary + curves (`E3_robustness_summary.json`, `results/figures/robustness_D1_*.png`).
- Detector v0: YOLO11n 10 epochs at 640 → `detector_v0_val.json` (P 0.956, R 0.969, mAP50 0.987, mAP50-95 0.736), ONNX exported, copied to `checkpoints/detector_best.{pt,onnx}`; synthetic clip + hitbox spike (`results/demo/spike_live.mp4`, `spike_latency.json`).
- RESULTS.md generator (`scripts/make_report.py`), protocol freeze (`docs/PROTOCOL_FREEZE.md`, tag `protocol-freeze-v1`), calibration candidates (`configs/calibration_candidates.json`).

## Numbers (val, seed 42)
- M0 D1 (reduced): top1 0.020, AUROC 0.543.
- M1: D1 0.423 / 0.724 (contaminated); D2 0.164 / 0.574 (clean).
- M2: D1 0.423 / 0.705; D2 0.137 / 0.627.
- E3 highlights (D1 top1 s1→s3→s5): M1 cctv_preset 0.180→0.041→0.000; M2 cctv_preset 0.356→0.045→0.007; M1 motion_blur 0.292→0.082→0.011; M2 ir_night 0.378→0.270→0.037.

## Not done / deviations
- E3 is a severity subset (1/3/5) on D1 val for M1/M2 only; no D2 grid, M0/M3 grid not run (D-012). YOLO26n not compared (D-012). M0 bootstrap n=300 & sample 200/100 (D-012).

## Gate G2 evidence
`results/gates/g2.json` — E1/E2 JSONs, E2b audit, E3 summary, protocol freeze doc + tag, RESULTS.md, spike artifact, tests pass.
