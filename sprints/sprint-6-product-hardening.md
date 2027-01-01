# Sprint 6 — Product layer + live CCTV screen + hardening (indicative 6–8 days)
Master ref: §7.11. Gate: **G6**. Owner-mandated live screen (Q8) is completed here. This file incorporates the security and UI reviews; requirements below are binding, not suggestions.

## Tasks
### 6.1 Serving pipeline hardening + API (`src/spotcheck/{pipeline,api,cli,schemas}.py`)
- Finalize `pipeline.identify()` with chosen detector + embedder + threshold/calibration + match view; timing per stage; model hashes in `model_version`.
- FastAPI:
  - `POST /identify` multipart image, ≤10 MB body enforced before parse, MIME + PIL decode validation, pixel/side cap (reject > 8000 px side or decompression-bomb ratio), returns `{"results": [Result,…]}` (list; a single-leopard result is a list of 1; schema deviation from master's flat object logged); simple loopback rate limit; `Cache-Control: no-store`; errors return only `{status, error_code}` (no tracebacks/paths).
  - `GET /health` → `{status:"ok", model_loaded: true/false}`; `GET /version` → checkpoint hashes, config hash, git commit.
- CLI: `python -m spotcheck.cli identify path.jpg [--json]`; tests.
- API tests: valid image, corrupt bytes, oversized body, non-image MIME, no-leopard → NO_LEOPARD, UNKNOWN via a U_val sample at frozen τ, multi-leopard synthetic → multiple results.

### 6.2 Gradio upload demo (`app/gradio_app.py`)
- Upload image or pick degradation preset (none/ir_night/blur/low_res/jpeg/cctv_preset at severity 1–5) applied live for demonstration; show detection overlay, top-3 candidates with calibrated confidence bars, UNKNOWN banner, match view, timings, model version; disclaimer *"Research prototype. Assists expert review. Not for enforcement decisions."* on screen.
- Tests: app launches headless; inference call path mocked/real CPU fixture.

### 6.3 Live CCTV screen — full build (plain HTML/CSS/vanilla JS served by FastAPI; NOT Gradio)
**Architecture:**
- `src/spotcheck/serve/{live.py,sources.py,security.py}`, `app/live_app.py`, `app/templates/live.html`, `app/static/live.css`, `app/static/live.js`. Runs on `uvicorn` from `make live` (binds **127.0.0.1 only**).
- **Sources (free/local only):** webcam (device index 0), uploaded video file, or RTSP/HTTP(S) stream URL the owner controls. No public/SGNP CCTV; no storage by default.
- **Capture:** one server-owned capture per source (refcount), global limit 1 active stream (second viewer → HTTP 429); capture thread always grabs the latest frame (`CAP_PROP_BUFFERSIZE=1`, latest-frame-only bounded slot, drop old); separate inference thread runs `Detector.detect` under a **time budget** (measure; e.g. every ~150–250 ms — not on every frame); MJPEG loop serves the latest annotated JPEG; latest detections cached for drawing; capture release in `finally`; open timeout ~5 s + reconnect cap + watchdog releases stalled `read()`; freeze stores the full-res raw frame + boxes in memory only (no disk).
- **Drawing (server-side `src/spotcheck/detect/draw.py`, shared):** boxes are detection-only (never identity). Full thin rectangle + four corner ticks; stroke `clamp(round(0.02*min(w,h)),2,5)` px with 2 px dark keyline; tick length `clamp(0.2*min(w,h),10,32)`; label pill `Leopard 0.87` / `#1 Leopard 0.87` (conf-desc order), dark pill `#0B0F14` @85% + `#F8FAFC` text ≥16 px at 960 width, clamped inside frame; top-left telemetry pill `YYYY-MM-DD HH:MM:SS · 12.4 FPS`; stale/held detection (IoU-matched between ticks) → dim dashed corner ticks (55% alpha) + `· held 0.4s`, expire after 1.5 s or IoU < 0.3; low conf (<0.35) thin dashed + `low`; tiny box (<32 px short side or <2% frame area) corner brackets only + `small`; cap 5 boxes highest conf.
- **Colors:** live = cyan `#22D3EE`; frozen match candidate = green `#34D399` + check glyph + `MATCH`; frozen UNKNOWN = amber `#FBBF24` + `?` glyph + dashed. Never color-only.
- **Endpoints:** `GET /live` (page), `POST /live/source` (body: `{kind: webcam|file|stream, value?, name?}` — stream URL/creds in body only), `POST /live/stop`, `GET /live.mjpeg` (single stream), `POST /live/freeze` (atomic snapshot of latest raw frame + boxes under lock → returns frozen annotated still + runs `pipeline.identify()` in request/worker; single-flight lock; never blocks capture thread), `POST /live/snapshot` (PNG/JPEG to `outputs/`), `POST /live/record` (start/stop annotated MP4 to `outputs/`, off by default). All POSTs require per-session token header + `Host` loopback check. No CORS wildcard.

**UI (states + layout):**
- Layout: top bar (`SpotCheck · Live`, link to upload demo, persistent disclaimer **"Research prototype. Assists expert review. Not for enforcement decisions."**); source row (Webcam | File | Stream URL, Start/Stop, masked URL input `type=password` never echoed); stage (stream or state card, telemetry, transport row: **Freeze & Identify** primary, **Resume**, **Snapshot**, **Record annotated video** toggle); review panel; status strip (model version, stream state, save location/toast).
- States: no source → "Choose a source to begin"; connecting (spinner + Cancel, 8 s timeout); live no leopard (clean feed, pill "Live · No leopard detected"; panel "Freeze a frame to review"); live leopard(s) (hitboxes, pill "Live · 1 leopard"); frozen analyzing (still held, "Analyzing frame…", controls locked); frozen match candidate (green box + MATCH, panel header `Review · frozen HH:MM:SS`, top-3 rows with rank/id/calibrated confidence % + bar + viewpoint, threshold shown); frozen UNKNOWN (amber banner "UNKNOWN — no confident match" first; candidates below under "Nearest gallery matches — not an identification" visually demoted); frozen NO_LEOPARD / LOW_QUALITY (plain-language advice + Resume); error (inline card with cause + Retry; e.g. "Stream unreachable — check URL").
- Every result panel shows: match view image + caption **"Supports expert review. Not proof of identity."**, timings (detect/embed/search/total), short checkpoint hash, disclaimer.
- Keyboard: **F** freeze, **R** resume (reattach MJPEG with cache-busting query, Connecting ≤2 s), **S** snapshot; shortcuts ignored while focus is in an input; hints shown on buttons. Freeze still appears ≤250 ms; resume ≤2 s.
- Accessibility: body 15–16 px, labels ≥13 px, controls ≥40 px, focus ring `#FDE68A`; `aria-live="polite"` for state/result changes (not FPS); `prefers-reduced-motion` honored (no pulse/shimmer/animated bars); text contrast ≥4.5:1; status = glyph + word + solid/dashed + color.
- Auto-capture off by default; if enabled, badge "Auto-captured" and same review flow.

**Security/privacy requirements (from security review — binding):**
- H1: stream URL/credentials never in query params, browser history, referrer, logs, errors, or DOM echo; `GET /live.mjpeg` uses opaque server-side source ID only; URL creds accepted once in POST body or env (`SPOTCHECK_STREAM_URL`); logs mask to `scheme://host`; access log filtered for `/live*`.
- H2: never pass raw user text to OpenCV `VideoCapture`; allowlist `{webcam:0, file:<uuid>, stream:<saved>}`; URL scheme check `rtsp|rtsps|http|https`; open timeout + watchdog; generic "stream unreachable" error.
- H3: single shared capture with refcount; second viewer 429; bounded latest-frame slot; `try/finally` release; per-connection max duration.
- M1: bind 127.0.0.1; reject non-loopback `Host` (DNS rebinding); POST + per-session token for state changes; no wildcard CORS.
- M2: uploads: enforce size cap while streaming to temp, UUID filename + allowlisted ext (ignore client filename), max video frames/resolution, reject path-like names, delete temp in `finally`, no shell/ffmpeg string interpolation.
- M3: exception handlers return `{status, error_code}` only; debug off.
- M4: snapshot/record server-generated names under `outputs/` only; record indicator drawn on-frame; off by default; disk-space precheck; `Cache-Control: no-store` on `/live` + MJPEG.
- L1: headers on `/live`: `Content-Security-Policy: default-src 'self'; img-src 'self' blob:; style-src 'self'; script-src 'self'`, `X-Frame-Options: DENY`, `frame-ancestors 'none'`, `X-Content-Type-Options: nosniff`.
- L2: `POST /identify` pixel cap + body cap + loopback rate limit (as 6.1).
- L3: pinned lockfile, `pip-audit` CI step, pre-commit secret scan covers `.env`; Docker non-root, read-only mounts for uploads/outputs, webcam/RTSP not exposed by default.

### 6.4 CLI + latency + Docker
- Latency profile: CPU and GPU, per stage (detect, embed, search, match view, total) median + p95 over 200 runs after warmup; peak VRAM; live FPS measured on GPU with the **detector only** (identification latency measured separately from `identify()`); FPS recorded + documented fallback if lower → `results/metrics/latency.json`.
- Test clip: `results/demo/synthetic_clip.mp4` built from D2 `No_ID` stills (pan/zoom; labelled synthetic, local only) + real D1 val images for the upload demo; CI has no camera → all live tests use video files + mock capture; real webcam/RTSP checks go to `docs/OWNER_MANUAL_CHECKS.md`.
- `docker/Dockerfile` (CPU API image; non-root; no datasets/weights baked) + `docker/compose.yaml`; build log `results/logs/docker_build.log`; smoke test compose API. Live screen documented as native run (needs camera).
- Fresh-clone smoke test in a clean directory: `make setup && make test`; `make models` fetches public weights (MegaDescriptor/DINOv2 HF; detector ONNX; M3 checkpoint from documented local artifact path/`MODEL_DIR` since git-ignored) → `make api` / `make demo` / `make live`; exact sequence + outputs in `docs/FRESH_CLONE.md`.

## Gate G6 acceptance (`docs/sprint_reports/sprint_6.md`, `results/gates/g6.json`) — core AND live
**Core**
1. `curl /identify` valid image → schema-valid JSON (`results/demo/g6/api_curl.txt`); corrupt/oversize/non-image → clean error codes; `GET /health`, `/version` OK.
2. No-leopard image → `NO_LEOPARD`; a U_val sample at frozen τ → `UNKNOWN`; match view present on a matched sample with caption.
3. Gradio demo launches; disclaimer visible; screenshot `results/demo/g6/gradio.png`.
4. CLI works on sample image; Docker CPU image builds + compose smoke (`results/logs/docker_build.log`).
5. Latency JSON complete; fresh-clone sequence documented and executed (`docs/FRESH_CLONE.md`).
**Live (15 checks; screenshots in `results/demo/g6/`)**
6. `/live` at 1440×900 and 390×844: no overflow/console errors → `ui_desktop.png`, `ui_mobile.png`.
7. Initial state shows source prompt, webcam selected, Freeze disabled.
8. Start reaches live with advancing timestamp + FPS ≤ 5 s.
9. No-leopard clip: clean feed, zero boxes → `live_clean.png`.
10. Single-leopard clip: box tracks, label `Leopard 0.xx` → `live_leopard.png`; multi clip ≥ 2 boxes → `live_multi.png`.
11. Stale rule: held boxes dim/dashed, gone within 1.5 s → `live_held.png`.
12. Night-IR synthetic clip: boxes/labels legible → `live_night.png`.
13. FPS ≥ 10 overlay measured on RTX 3050 (CPU value recorded); UI/server FPS agree ±1; in latency.json.
14. Freeze (button & F): still ≤ 250 ms; result top-3 calibrated or UNKNOWN; match view + caption; timings; hash; disclaimer → `frozen_match.png`, `frozen_unknown.png`; NO_LEOPARD/LOW_QUALITY guidance → `frozen_no_leopard.png`, `frozen_low_quality.png`.
15. 10 freeze/resume cycles: resume ≤ 2 s, single stream, no duplicates. Bad URL / busy webcam / mid-stream kill → inline error + Retry ≤ 5 s; `/health` stays 200 → `error_stream.png`, `error_camera.png`. Webcam/RTSP real-device checks listed in `docs/OWNER_MANUAL_CHECKS.md`.
**Security tests (must pass in pytest):** `source=` full RTSP URL rejected; logs never contain URL/creds; second concurrent `/live.mjpeg` → 429; capture released after disconnect (reopenable via mock); hanging source → error within timeout, server responsive; non-localhost `Host` rejected; cross-origin POST without token rejected; upload oversized/renamed HTML as .mp4/path-like filename rejected + temp dir clean; errors contain no traceback/path/URL; snapshot only under `outputs/`, nothing written with recording off; headers CSP/XFO/nosniff present; `make gate 6` exits 0; tag `gate-g6`.
