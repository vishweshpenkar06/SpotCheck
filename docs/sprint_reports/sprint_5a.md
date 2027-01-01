# Sprint 5A — Detector, viewpoint, pipeline core, live v1, E10 — Gate G5A report (2027-01-01)

**Gate verdict: PASS** (`results/gates/g5a.json`).

## Done
- Detector data prep (`src/spotcheck/detect/prepare.py`): COCO→YOLO labels from D1 boxes using identification splits; train 4,776 imgs / 4,799 boxes, val 267/268, test 1,752/1,758 (test only read in final scripts). YOLO11n (v0, 10 epochs, 640, 768-px cache): `results/metrics/detector_v0_val.json` P 0.956 / R 0.969 / mAP50 0.987 / mAP50-95 0.736; ONNX export parity used for serving (`Detector.infer`).
- Viewpoint (`viewpoint_val.json`): classifier (left/right/other) val acc 0.831 (confusion matrix stored); oracle same-flank gallery restriction hurts (M1 0.423→0.371; M2 0.423→0.382); predicted policy hurts (M1 0.386; M2 0.401) → policy = unrestricted gallery, reported honestly.
- `pipeline.Identifier` + schemas (statuses OK/UNKNOWN/NO_LEOPARD/LOW_QUALITY, calibrated p_known/p_correct, timings, match view); deployable embedder selected by clean D2 detector-crop val top1 (M3 tied with M1 at 0.0685, tie→M3; D-016); deployed calibration `configs/calibration.json` (T_known 0.0504, T_correct 1.671, τ 0.459, target_met false) and `configs/pipeline.yaml`.
- Headless live v1 + full screen manager (MJPEG, freeze in memory, single shared capture); evidence `results/demo/live_v1.mp4`, `live_v1*.png`, `results/metrics/live_v1_latency.json` (offline loop 42.7 fps, detect median 22.7 ms, freeze payload with match view); HTTP flow tests (`tests/test_live.py`).
- E10 (`E10_crop_comparison_val.json`): D1 detector crops ≈ GT crops (M1 0.445 vs 0.423; M2 0.411 vs 0.423; M3 0.445 vs 0.476), full frames much worse (0.142/0.262/0.146); D2 detector-crop (98.5% detection availability) lower than full-frame (M1 0.068 vs 0.164; M2 0.055 vs 0.137; M3 0.068 vs 0.178) — reported honestly.

## Deviations
D-012 (YOLO26n not compared; detector v0 10 epochs), D-015 (ONNX CPU serving), D-016 (deploy M3 tie-break; D2 detector-crop hurts), D-017.

## Gate G5A evidence
`results/gates/g5a.json` — detector JSONs, pipeline.py, E10 JSON, live_v1 artifacts, tests pass.
