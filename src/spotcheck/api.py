"""FastAPI service: /identify, /health, /version + the live CCTV screen (/live, /live.mjpeg, freeze...)."""

from __future__ import annotations

import io
import secrets
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

from .schemas import DISCLAIMER, IdentifyResponse
from .serve.live import LiveStreamManager, TooManyViewers
from .serve.sources import SourceSpec, validate_stream_url
from .utils.config import config_hash
from .utils.logging import get_logger
from .utils.runmeta import git_commit

log = get_logger("spotcheck.api")
ROOT = Path(__file__).resolve().parents[2]

MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_IMAGE_SIDE = 8000
MAX_IMAGE_PIXELS = 40_000_000
ALLOWED_LOOPBACK = {"127.0.0.1", "localhost", "testserver", "::1"}


class AppState:
    def __init__(
        self, identifier=None, manager=None, upload_dir: Path | None = None, out_dir: Path | None = None
    ):
        self._identifier = identifier
        self._manager = manager
        self.token = secrets.token_urlsafe(24)
        self.upload_dir = upload_dir or (ROOT / "outputs/uploads")
        self.out_dir = out_dir or (ROOT / "outputs")
        self.errors: list[dict] = []
        self.identifier_error: str | None = None

    @property
    def identifier(self):
        if self._identifier is None:
            try:
                from .pipeline import Identifier

                self._identifier = Identifier()
            except Exception as e:  # lazy load errors are surfaced via /health
                self.identifier_error = str(e)
                raise
        return self._identifier

    @property
    def manager(self) -> LiveStreamManager:
        if self._manager is None:
            ident = self.identifier
            self._manager = LiveStreamManager(
                identify_fn=lambda img: ident.identify(img),
                detector=ident.detector,
                upload_dir=self.upload_dir,
                out_dir=self.out_dir,
            )
        return self._manager


def _error(code: str, status: int = 400, detail: str | None = None) -> JSONResponse:
    body = {"status": "error", "error_code": code}
    if detail:
        body["detail"] = detail
    return JSONResponse(body, status_code=status)


def _load_image_bytes(data: bytes) -> Image.Image:
    if len(data) == 0:
        raise ValueError("empty")
    if len(data) > MAX_IMAGE_BYTES:
        raise ValueError("too_large")
    try:
        im = Image.open(io.BytesIO(data))
        w, h = im.size
        if max(w, h) > MAX_IMAGE_SIDE or w * h > MAX_IMAGE_PIXELS:
            raise ValueError("too_many_pixels")
        im = im.convert("RGB")
        im.load()
        return im
    except ValueError as e:
        raise e from None
    except Exception as e:
        raise ValueError("invalid_image") from e


def create_app(
    identifier=None, manager=None, upload_dir: Path | None = None, out_dir: Path | None = None
) -> FastAPI:
    app = FastAPI(title="SpotCheck", version="0.1.0")
    state = AppState(identifier=identifier, manager=manager, upload_dir=upload_dir, out_dir=out_dir)
    app.state.spotcheck = state
    static_dir = ROOT / "app/static"
    if static_dir.exists():
        app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    @app.middleware("http")
    async def security_middleware(request: Request, call_next):
        host = (request.headers.get("host") or "").split(":")[0].lower()
        if host and host not in ALLOWED_LOOPBACK:
            return JSONResponse({"status": "error", "error_code": "forbidden_host"}, status_code=403)
        response = await call_next(request)
        path = request.url.path
        if path.startswith("/live") or path.startswith("/identify") or path.startswith("/static/live"):
            response.headers["Cache-Control"] = "no-store"
            response.headers["X-Content-Type-Options"] = "nosniff"
            response.headers["X-Frame-Options"] = "DENY"
            response.headers["Content-Security-Policy"] = (
                "default-src 'self'; img-src 'self' blob: data:; style-src 'self'; script-src 'self'; "
                "frame-ancestors 'none'; base-uri 'none'"
            )
        return response

    def _require_token(request: Request) -> bool:
        tok = request.headers.get("x-live-token", "")
        return secrets.compare_digest(tok or "", state.token)

    @app.get("/health")
    def health() -> dict[str, Any]:
        loaded = state._identifier is not None
        return {"status": "ok", "model_loaded": bool(loaded), "identifier_error": state.identifier_error}

    @app.get("/version")
    def version() -> dict[str, Any]:
        ident = state._identifier
        cfg_file = ROOT / "configs/pipeline.yaml"
        return {
            "model_version": getattr(ident, "model_version", "") if ident else "",
            "config_hash": config_hash(cfg_file) if cfg_file.exists() else "",
            "git_commit": git_commit(),
            "calibration": getattr(ident, "cal", {}) if ident else {},
            "disclaimer": DISCLAIMER,
        }

    @app.post("/identify")
    async def identify(request: Request, file: UploadFile = File(...)):
        time.perf_counter()
        try:
            data = await file.read(MAX_IMAGE_BYTES + 1)
        finally:
            await file.close()
        try:
            im = _load_image_bytes(data)
        except ValueError as e:
            code = str(e)
            return _error(
                (
                    code
                    if code in {"too_large", "too_many_pixels", "empty", "invalid_image"}
                    else "invalid_image"
                ),
                413 if code == "too_large" else 400,
            )
        try:
            ident = state.identifier
        except Exception as e:
            return _error("model_unavailable", 503, str(e)[:200])
        results = ident.identify(im)
        payload = IdentifyResponse(results=results, model_version=ident.model_version)
        return JSONResponse(payload.model_dump())

    # ------------------------------------------------------------------ live screen
    @app.get("/live", response_class=HTMLResponse)
    def live_page():
        tpl = ROOT / "app/templates/live.html"
        if not tpl.exists():
            return HTMLResponse("<h1>Live screen template missing</h1>", status_code=500)
        html = tpl.read_text().replace("__LIVE_TOKEN__", state.token).replace("__DISCLAIMER__", DISCLAIMER)
        return HTMLResponse(html)

    @app.get("/live/status")
    def live_status() -> dict[str, Any]:
        try:
            m = state.manager
        except Exception as e:
            return {"state": "error", "error": "model_unavailable", "detail": str(e)[:200]}
        return m.status()

    @app.post("/live/upload")
    async def live_upload(request: Request, file: UploadFile = File(...)):
        if not _require_token(request):
            return _error("forbidden", 403)
        try:
            m = state.manager
            uid = m.uploads.register_upload(file.filename or "", file.file)
            return {"file_id": uid}
        except ValueError as e:
            return _error(str(e).replace(" ", "_"), 400)
        except Exception as e:
            return _error("upload_failed", 400, str(e)[:120])
        finally:
            await file.close()

    @app.post("/live/source")
    async def live_source(request: Request):
        if not _require_token(request):
            return _error("forbidden", 403)
        try:
            body = await request.json()
        except Exception:
            return _error("invalid_json", 400)
        kind = body.get("kind")
        try:
            m = state.manager
            if kind == "webcam":
                spec = SourceSpec("webcam", 0, name="Webcam")
            elif kind == "file":
                spec = SourceSpec("file", body.get("value", ""), name="Video file")
            elif kind == "stream":
                validate_stream_url(str(body.get("value", "")))
                spec = SourceSpec("stream", body.get("value", ""), name="Stream")
            elif kind == "demo":
                clip = ROOT / "results/demo/synthetic_clip.mp4"
                if not clip.exists():
                    return _error(
                        "demo_clip_missing", 404, "run scripts/live_demo.py or scripts/live_spike.py first"
                    )
                uid = m.uploads.register_existing(clip)
                spec = SourceSpec("file", uid, name="Demo clip")
            else:
                return _error("invalid_source", 400)
            sid = m.start(spec, wait_s=float(body.get("wait_s", 8.0)))
            return {"ok": True, "source_id": sid, "status": m.status()}
        except ValueError as e:
            return _error(str(e).replace(" ", "_").lower(), 400)
        except RuntimeError:
            return _error("stream_unreachable", 502, "stream unreachable")
        except Exception as e:
            log.error("live source error: %s", str(e)[:200])
            return _error("source_failed", 500)

    @app.post("/live/stop")
    async def live_stop(request: Request):
        if not _require_token(request):
            return _error("forbidden", 403)
        try:
            state.manager.stop()
        except Exception:
            pass
        return {"ok": True, "status": "idle"}

    @app.get("/live.mjpeg")
    def live_mjpeg(request: Request):
        try:
            m = state.manager
        except Exception:
            return _error("model_unavailable", 503)
        try:
            m.begin_viewer()
        except TooManyViewers:
            return _error("too_many_viewers", 429)
        except RuntimeError:
            return _error("no_live_stream", 409)

        def gen():
            boundary = b"--frame\r\n"
            try:
                for jpg in m.mjpeg_frames():
                    yield boundary + b"Content-Type: image/jpeg\r\nContent-Length: " + str(
                        len(jpg)
                    ).encode() + b"\r\n\r\n" + jpg + b"\r\n"
            finally:
                pass

        return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame")

    @app.post("/live/freeze")
    async def live_freeze(request: Request):
        if not _require_token(request):
            return _error("forbidden", 403)
        try:
            m = state.manager
            out = m.freeze()
            return out
        except RuntimeError as e:
            return _error("no_frame", 409, str(e)[:120])
        except Exception as e:
            log.error("freeze error: %s", str(e)[:200])
            return _error("freeze_failed", 500)

    @app.post("/live/resume")
    async def live_resume(request: Request):
        if not _require_token(request):
            return _error("forbidden", 403)
        try:
            state.manager.resume()
            return {"ok": True}
        except Exception:
            return _error("resume_failed", 500)

    @app.post("/live/snapshot")
    async def live_snapshot(request: Request):
        if not _require_token(request):
            return _error("forbidden", 403)
        try:
            p = state.manager.snapshot()
            return {"ok": True, "path": p}
        except Exception as e:
            return _error("snapshot_failed", 409, str(e)[:120])

    @app.post("/live/record")
    async def live_record(request: Request):
        if not _require_token(request):
            return _error("forbidden", 403)
        try:
            body = await request.json()
            out = state.manager.set_recording(bool(body.get("on", False)))
            return {"ok": True, **out}
        except Exception as e:
            return _error("record_failed", 409, str(e)[:120])

    return app


app = create_app()
