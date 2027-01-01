# Sprint 5 — Detection, viewpoint, re-ranking, match view (Mon Jan 18 → Sun Jan 24, 2027)
Master ref: §7.9, §7.10, §8 E9–E11. Gate G5.

## Agent tasks
1. Detector data: convert D1 COCO boxes → YOLO format, grouped split by individual/burst (no near-dup leak). Fallback Roboflow only if D1 boxes insufficient (license recorded first).
2. Train YOLO11n single-class `leopard` (VERIFY ultralytics names at install); metrics P/R/mAP@50/mAP@50-95 clean + degraded held-out.
3. Viewpoint (D1 labels): (a) GT-viewpoint eval, (b) small viewpoint classifier (acc reported), (c) restrict gallery by predicted viewpoint only when confident. Report each honestly; pick by val.
4. M4: M3 top-10 → local re-rank (LightGlue/LoFTR — VERIFY availability+license; fallback SIFT-inlier rerank). E9 M3 vs M4.
5. Match view: query+best gallery side-by-side, matched keypoints linked; 20+ examples → `results/figures/match_examples/`; caption everywhere: *"Supports expert review. Not proof of identity."*
6. E10 end-to-end: GT crops vs detector crops (clean+degraded), crop margin 10%; edge statuses NO_LEOPARD / multi-leopard list / LOW_QUALITY tiny-box.
7. E11 cross-dataset: train D1 → test D2 (+reverse if budget). E12 CzechLynx only if ahead of schedule (needs Kaggle creds, Q5).
8. **Live-detection smoke test (owner-requested, early proof of the live screen):** OpenCV capture loop over webcam (index 0) and a sample leopard video file; run detector (throttled, e.g. every 2nd–3rd frame), draw hitbox per detection — rectangle + `Leopard <conf>` label + corner ticks — reuse last boxes on skipped frames; show FPS counter. Headless-safe: also writes an annotated sample clip to `results/demo/live_smoke.mp4`. Full browser live screen is Sprint 6 task 6.

## Acceptance (Gate G5)
Detector + E9/E10/E11 numbers saved; match views exist and are human-readable; viewpoint effect quantified (even if answer is "doesn't help"); live smoke clip exists with boxes drawn on a moving leopard video.
