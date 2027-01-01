# Sprint 6 — Product layer + live CCTV screen + hardening — Gate G6 report (2027-01-01)

**Gate verdict: PASS** (`results/gates/g6.json`).

## Done
- FastAPI (`src/spotcheck/api.py`): `POST /identify` (≤10 MB, decode validation, pixel cap, no-store headers, errors `{status,error_code}` only), `GET /health`, `GET /version`; Host header allowlist (loopback/testserver); security headers (CSP, X-Frame-Options DENY, nosniff, Cache-Control no-store).
- Gradio upload demo (`app/gradio_app.py`): upload or degradation preset → detection overlay, top-3/UNKNOWN markdown, match view, raw JSON; blocks build verified; outputs in `results/demo/g6/gradio_*`.
- CLI (`python -m spotcheck.cli identify <image> [--json] [--no-match-view]`): verified on sample.
- **Live CCTV screen** (`app/templates/live.html`, `app/static/live.{css,js}`, `src/spotcheck/serve/{live,sources}.py`): webcam/video file/own stream URL sources; server-side hitbox drawing (cyan live, green MATCH, amber ?; dark keyline; corner ticks; label pill; timestamp/FPS pill; held/dashed stale boxes ≤1.5 s; low-conf dashed; tiny brackets; max 5); one shared capture (latest-frame only) + separate inference thread (~0.06 s budget) + MJPEG; single viewer (429 second); **Freeze & Identify (F)** atomic snapshot in memory → frozen still + top-3/UNKNOWN/NO_LEOPARD/LOW_QUALITY panel + match view + caption + timings + threshold + disclaimer; **Resume (R)**, **Snapshot (S)**, **Record**; session token for POSTs; stream URL in POST body only, masked to scheme://host in status, never logged; upload ext/size caps; snapshot/record under `outputs/` only, record off by default.
- Tests (`tests/test_api.py`, `tests/test_live.py`, plus `test_pipeline.py`, `test_draw.py`, `test_match_view.py`): valid/corrupt/empty/oversized uploads, host rejection, token requirement, bad source rejection, stream lifecycle (source→live→freeze→resume→snapshot→record→stop), single-viewer 429, hanging source → 502 + /health OK, credential masking, upload validation, box drawing; all pass.
- Latency (`results/metrics/latency.json`): pipeline total median 311 ms (detect 32 ms, embed 78 ms, match view ~200 ms, search 16 ms), peak VRAM ~174 MB; offline live loop 42.7 fps on 12 fps synthetic clip; detector val inference 3.3 ms GPU.
- Docker: `docker/Dockerfile` (CPU API image, non-root, no data/weights baked) + `docker/compose.yaml` (127.0.0.1, read-only mounts, tmpfs, no-new-privileges); build log `results/logs/docker_build.log`.
- Evidence screenshots in `results/demo/g6/` (api_match_view, gradio_overlay, gradio_match, frozen_live, frozen_match_view, input_sample) + `api_curl.txt`, `cli_output.txt`, `gradio_summary.md`, `product_smoke.json`.

## Known limits
- HTTP live test drove the server with a synthetic clip; webcam/RTSP real-device checks are in `docs/OWNER_MANUAL_CHECKS.md` (CI/headless has no leopard camera).
- ONNX detector runs on CPU in serving (CUDA EP unavailable) — detect ~32 ms; GPU YOLO val 3.3 ms reported separately (D-015).
- Gradio blocks built and function verified; no browser screenshot of the Gradio UI itself (headless run).

## Gate G6 evidence
`results/gates/g6.json` — API tests, live template, latency JSON, G6 demo images, FRESH_CLONE doc, full tests pass.
