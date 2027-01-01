# Sprint 6 — Product layer (Mon Jan 25 → Sun Jan 31, 2027)
Master ref: §7.11. Gate G6.

## Agent tasks
1. `pipeline.identify(image) -> Result` + pydantic schema (`status, candidates[≤3: id/score/confidence], unknown_threshold, crop_bbox, viewpoint, match_view_png_base64, timings_ms, model_version, disclaimer`). Statuses: OK / NO_LEOPARD / UNKNOWN / LOW_QUALITY. Never crash on corrupt/empty input.
2. FastAPI: `POST /identify` (multipart, 10 MB limit, MIME validation, no image storage by default), `GET /health`, `GET /version` (checkpoint hash+git commit). API tests: valid / corrupt / no-leopard / oversized.
3. Gradio demo: upload + degradation-preset buttons, detection overlay, top-3 + confidence bars, UNKNOWN banner, match view, disclaimer *"Research prototype. Assists expert review. Not for enforcement decisions."*
4. CLI `python -m spotcheck.cli identify path.jpg`; latency profile CPU/GPU (median+p95, 200 runs) → `results/metrics/latency.json`.
5. Docker CPU image + compose; fresh-clone smoke test in clean dir (`make setup && make test && make demo` path exercised as far as CPU allows).
6. Optional last: Telegram bot (token env-only) — only if Q4 says include and core is green.

## Live CCTV screen (owner-requested 2026-12-16 — mandatory, overrides master §2.3 "no real-time" scope)
Goal: a real-time screen showing live footage with a detection hitbox drawn around any leopard, like a CCTV monitor.
1. **Sources (all free/local, laptop-only):** laptop webcam (default), video-file upload/playback, or an RTSP/HTTP stream URL the owner provides for a camera he owns/has permission to use. No SGNP/public CCTV integration — none is accessible, and no footage is stored by default.
2. **Implementation:** `app/live_app.py` + FastAPI page (`GET /live`) streaming annotated frames as MJPEG (`GET /live.mjpeg?source=...`); frames captured with OpenCV `VideoCapture`, detector (Sprint 5 YOLO11n) run in a worker thread throttled to fit the RTX 3050 (target ≥10 FPS overlay; boxes persist between detections via IoU matching), boxes drawn server-side with `cv2.rectangle` + label `Leopard <conf>` + corner ticks + frame timestamp + FPS counter in the corner. Multiple leopards → multiple hitboxes. No leopard → clean feed, no box, no crash.
3. **Freeze & Identify:** button (and auto-capture of the clearest frame per detection, configurable) pauses the feed and runs `pipeline.identify()` on that frame/crop → side panel shows top-3 + calibrated confidence or UNKNOWN, plus the match view. Resume button returns to live. Re-ID is *not* run every frame (cost + flicker) — detection is real-time, identification is on-demand.
4. **Controls:** source selector (webcam / file / stream URL), start-stop, snapshot (save annotated frame locally), optional record-annotated-video toggle (local file only). Clear error states: camera busy/not found, stream unreachable, bad URL.
5. **Safety/privacy:** only cameras/files the owner has rights to; stream URL/credentials via env or local input only, never committed/logged; frames not stored unless snapshot/record explicitly pressed; on-screen disclaimer same as Gradio demo.
6. **Tests:** detector-draw unit test (box coords/label on synthetic frame); stream endpoint returns JPEG frames; source-failure handled without crashing server; `results/demo/live_screen.png` screenshot + `results/demo/live_smoke.mp4` (from Sprint 5) as evidence. Latency/FPS on laptop GPU+CPU recorded in `results/metrics/latency.json`.

## Acceptance (Gate G6)
Fresh clone runs demo + live screen; `curl /identify` returns schema-valid JSON; no-leopard → NO_LEOPARD; unseen individual triggers UNKNOWN on some examples; disclaimer visible in UI. **Live screen:** opening `/live` shows the selected source streaming; a leopard in frame (webcam test clip/file) gets a hitbox + label tracking it across frames; Freeze & Identify returns top-3/UNKNOWN for that frame; FPS counter visible; killing the source shows an error, not a hung server.
