# Sprint 5A — Detector, viewpoint, pipeline core, headless live v1, E10 (indicative 5–6 days)
Master ref: §7.9, §7.10, §7.11, §8 (E10). Gate: **G5A**.
Detector v0 + spike already exist from Sprint 2. This sprint finalizes the detector, integrates everything into `pipeline.identify`, builds headless live v1, and runs E10. Validation first; test via allowlisted final script + ledger.

## Tasks
### 5A.1 Detector dataset (final, leak-free)
- `src/spotcheck/detect/prepare.py`: convert D1 COCO raw `instances_train2022.json` boxes → YOLO labels (`class cx cy w h` normalized, clip 0–1); tests: hand-computed conversion, clipping, multi-box images.
- **Split rule (clean E10):** detector `train` = images in identification `train` partition + safely excluded D1 images (ids with <3 images, `excluded_multid` files not involving U ids, `unknown`-only rows' files if their file is in ID-train) — **never** any image whose `image_id` is in `val_known/test_known/u_val/u_test` (except val for detector val). Detector `val` = identification `val_known` images (GT boxes). Detector `test` = identification `test_known` + `u_test` images (GT boxes) — test read only via allowlisted `--final` script + ledger.
- Audit grid: draw converted boxes on 12 random train images → `results/eda/detector_boxes_audit.png` (visual check). `configs/detector.yaml` committed, class `leopard`.

### 5A.2 Final detector — YOLO11n vs YOLO26n (`detect/{train_detector,infer}.py`)
- `[VERIFY]` ultralytics model names/API. Train both `yolo11n.pt` and `yolo26n.pt` (full run each to early stopping, imgsz 640, auto batch ≤ 4 GB, AMP, patience 15, seed fixed; log `results/logs/detector_*.log`). Pick on **val mAP@50-95 + measured latency** (tie → smaller model / faster); log choice in DEVIATIONS if not YOLO11n.
- Metrics: precision, recall, mAP@50, mAP@50-95 on val; test via `--final` allowlisted script (ledger logged); degraded val grid (9 transforms × severities 1,3,5 on a fixed val subset; at least the 5 transforms used in cctv_preset) → `results/metrics/detector_*.json`.
- Export ONNX (`checkpoints/detector_best.onnx`) + `[VERIFY]` onnxruntime parity on CPU/GPU (box/conf tolerance); latencies recorded.
- `Detector.detect(frame) -> list[{bbox, conf, label}]`, conf threshold config (0.25 start), NMS, thread-safe pure function.
- **D2 detection audit (no GT boxes exist):** run detector on 50 seeded D2 val frames (full frames), save overlay contact sheet `results/eda/d2_detector_audit.png`, agent visually counts detected frames → reported as "detector hit-rate audit (n=50, manual visual verification)" — never call it recall.

### 5A.3 Viewpoint handling (D1 `viewpoint`: left 2,283 · right 2,219 · back 1,043 · front 902 · down 200 · null 178)
- Collapse to **flank classes**: `left`, `right`, `other` (back/front/down/null). Only left/right define a flank.
- (a) **Oracle:** GT restriction — for left/right val queries, restrict gallery to same-flank gallery images; other → unrestricted → metrics per dataset val (`viewpoint_gt_restricted_val.json`). Report alongside unrestricted.
- (b) **Classifier:** small timm backbone (e.g. `resnet18` / `mobilenetv3_large_100` / `swin_tiny`, 224, 3-class left/right/other) trained on D1 train crops; val accuracy + confusion matrix → `viewpoint_classifier_val.json`.
- (c) **Predicted policy:** restrict gallery to predicted flank when classifier confidence ≥ threshold, else search all; threshold tuned on val; compare with unrestricted + oracle; pick policy on **D2 val clean** (tie → D1 val) — default unrestricted if no gain. Report all three honestly.
- Add viewpoint-stratified metrics to E2/E4 summaries.

### 5A.4 `pipeline.identify` core (`src/spotcheck/{pipeline,schemas}.py`)
- `identify(image: PIL.Image) -> list[Result]`: 0 leopards → `[Result(status="NO_LEOPARD")]`; each leopard → one Result: `{status: OK|UNKNOWN|LOW_QUALITY, candidates[≤3]{individual_id, score, confidence}, unknown_threshold, crop_bbox, viewpoint, match_view_png_base64 (null until 5B), timings_ms{detect,embed,search,total}, model_version, disclaimer}`. Multi-leopard → multiple Results.
- **Deployable embedder selection rule (frozen):** among M1, M2, M3-best choose highest **D2 val (clean) closed top-1 using detector crops**; tie → D1 val closed top-1; documented in config + deviation if not M3. Gallery = `train` embeddings; per-dataset τ/calibration from `configs/eval.yaml`; deployed default = D2-fitted τ (clean condition).
- `LOW_QUALITY` numeric rule (config): box short side < 32 px OR box area < 0.5% of frame OR Laplacian-variance blur below threshold (threshold tuned on val). Tests for each.
- Pydantic schema validation; disclaimer constant; tests (`tests/test_pipeline.py`): NO_LEOPARD, corrupt/empty input, UNKNOWN via U_val sample at frozen τ, LOW_QUALITY synthetic, multi-box synthetic → 2 Results, schema round-trip.

### 5A.5 Headless live v1 (`app/live_v1.py` + minimal HTML via FastAPI)
- Capture thread always grabs latest frame (`CAP_PROP_BUFFERSIZE=1`), inference thread separate, MJPEG serves latest annotated JPEG (server-side drawing: rectangle + corner ticks + `Leopard 0.xx` + timestamp + FPS); **freeze stores full-res raw frame + boxes in memory (no disk)**; `POST /live/freeze` → atomic snapshot → `pipeline.identify()` → minimal review panel (top-3/UNKNOWN + timings). Open timeout ~5 s; capture released in `finally`.
- Evidence: `results/demo/live_v1.png`, `live_v1.mp4` (use synthetic clip from D2 `No_ID` stills + a real D1 val image sequence), FPS (GPU YOLO-only) + identify latency separate → `results/metrics/live_v1_latency.json`; tests with mock capture (no camera in CI): stream yields JPEG, box draw unit test, source failure → error not crash, freeze schema-valid.
- Full hardened UI/security = Sprint 6.

### 5A.6 E10 — end-to-end: GT crop vs detector crop vs full frame (validation)
- D1 val: identify with (i) GT bbox crop +10% margin, (ii) detector crop, (iii) full frame (fairness control) — clean + degraded subset (ir_night, motion_blur, low_res, cctv_preset at s3), chosen embedder → `results/metrics/E10_crop_comparison_val.json`; count detector misses / crop errors.
- D2 val clean (headline): full-frame vs detector-crop → `E10_d2_val.json`; report detection availability from 5A.2 audit.
- Final test version through allowlisted final-eval in Sprint 6 (ledger).

## Gate G5A acceptance (`docs/sprint_reports/sprint_5a.md`, `results/gates/g5a.json`)
| # | Criterion | Evidence |
|---|---|---|
| G5A.1 | Detector YOLO conversion tests + audit grid pass | `tests/test_detector_data.py`, `results/eda/detector_boxes_audit.png` |
| G5A.2 | YOLO11n vs YOLO26n trained + compared; val metrics + degraded val + ONNX parity; D2 detection audit | `results/metrics/detector_*.json`, `checkpoints/detector_best.*`, `d2_detector_audit.png` |
| G5A.3 | Viewpoint (a) oracle, (b) classifier, (c) predicted policy measured; policy chosen on val | `results/metrics/viewpoint_*.json` |
| G5A.4 | `pipeline.identify` all statuses + embedder selection rule + tests pass | `tests/test_pipeline.py` |
| G5A.5 | Headless live v1 runs from clip: MJPEG + hitbox + freeze-identify + latency | `results/demo/live_v1.*`, `results/metrics/live_v1_latency.json` |
| G5A.6 | E10 val (D1 + D2) saved | `results/metrics/E10_*.json` |
| G5A.7 | `make gate 5a` exits 0; tag `gate-g5a` | `results/gates/g5a.json` |

STOP: detector val mAP@50 < ~0.5 after real training → investigate; Roboflow fallback needs owner STOP + license check (deferred Q4).
