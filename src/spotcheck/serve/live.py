"""Live screen stream manager: one shared capture, separate inference thread, MJPEG frames, atomic freeze."""

from __future__ import annotations

import base64
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
from PIL import Image

from ..detect.draw import draw_detections
from .sources import MAX_STREAM_SECONDS, SourceSpec, UploadRegistry, mask_url


class TooManyViewers(RuntimeError):
    pass


def _default_capture_factory(value: Any):
    return cv2.VideoCapture(value)


class LiveStreamManager:
    def __init__(
        self,
        identify_fn: Callable[[Image.Image], list[Any]],
        detector: Any | None = None,
        upload_dir: Path | None = None,
        out_dir: Path | None = None,
        max_stream_seconds: int = MAX_STREAM_SECONDS,
        detect_budget_s: float = 0.06,
        capture_factory: Callable[[Any], Any] | None = None,
        source_value_fn: Callable[[SourceSpec], Any] | None = None,
    ):
        self.identify_fn = identify_fn
        self.detector = detector
        self.out_dir = Path(out_dir) if out_dir else Path("outputs")
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.uploads = UploadRegistry(upload_dir or (self.out_dir / "uploads"))
        self.max_stream_seconds = max_stream_seconds
        self.detect_budget_s = detect_budget_s
        self.capture_factory = capture_factory or _default_capture_factory
        self.source_value_fn = source_value_fn

        self._lock = threading.RLock()
        self._freeze_lock = threading.Lock()
        self._stop_evt = threading.Event()
        self._threads: list[threading.Thread] = []
        self._cap = None
        self._state = "idle"
        self._error: str | None = None
        self._source_id: str | None = None
        self._source_kind: str | None = None
        self._source_name: str = ""
        self._source_for_cleanup: str | None = None
        self._raw_frame: np.ndarray | None = None
        self._raw_ts: float = 0.0
        self._jpeg: bytes | None = None
        self._dets: list[dict[str, Any]] = []
        self._last_detect_ts: float = 0.0
        self._fps: float = 0.0
        self._viewers: int = 0
        self._recording = False
        self._writer = None
        self._rec_path: Path | None = None
        self._frozen_jpeg: bytes | None = None
        self._frame_ready = threading.Event()

    # ------------------------------------------------------------------ state
    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "state": self._state,
                "error": self._error,
                "source_id": self._source_id,
                "source_kind": self._source_kind,
                "source_name": self._source_name,
                "fps": round(self._fps, 1),
                "viewers": self._viewers,
                "recording": self._recording,
                "frozen": self._frozen_jpeg is not None,
                "n_detections": len(self._dets),
            }

    def _set_state(self, state: str, error: str | None = None) -> None:
        with self._lock:
            self._state = state
            self._error = error

    # ------------------------------------------------------------------ source
    def resolve_source(self, spec: SourceSpec) -> tuple[str, Any]:
        """Return (opaque source id, value for OpenCV). Only allowlisted values reach OpenCV."""
        if spec.kind == "webcam":
            return uuid.uuid4().hex, 0
        if spec.kind == "file":
            if self.source_value_fn:
                return uuid.uuid4().hex, self.source_value_fn(spec)
            p = self.uploads.resolve(str(spec.value))
            return uuid.uuid4().hex, str(p)
        if spec.kind == "stream":
            from .sources import validate_stream_url

            url = validate_stream_url(str(spec.value))
            return uuid.uuid4().hex, url
        raise ValueError("invalid source kind")

    def start(self, spec: SourceSpec, wait_s: float = 8.0) -> str:
        self.stop()
        sid, value = self.resolve_source(spec)
        stop_evt = threading.Event()
        frame_ready = threading.Event()
        with self._lock:
            self._stop_evt = stop_evt
            self._frame_ready = frame_ready
            self._source_id = sid
            self._source_kind = spec.kind
            self._source_name = URL.safe_name(spec) if spec.kind == "stream" else (spec.name or spec.kind)
            self._state = "connecting"
            self._error = None
            self._raw_frame = None
            self._jpeg = None
            self._dets = []
            self._frozen_jpeg = None
            self._frame_ready.clear()
        loop_file = spec.kind in ("file", "demo")
        t_cap = threading.Thread(
            target=self._capture_loop,
            args=(value, stop_evt, frame_ready, loop_file),
            daemon=True,
            name="live-capture",
        )
        t_inf = threading.Thread(target=self._infer_loop, args=(stop_evt,), daemon=True, name="live-infer")
        self._threads = [t_cap, t_inf]
        t_cap.start()
        t_inf.start()
        ok = frame_ready.wait(timeout=wait_s)
        if not ok:
            with self._lock:
                err = self._error or "stream unreachable (timeout)"
            self.stop()
            with self._lock:
                self._state = "error"
                self._error = err
            raise RuntimeError(err)
        return sid

    def stop(self) -> None:
        try:
            self._stop_evt.set()
        except Exception:
            pass
        threads = list(self._threads)
        self._threads = []
        for t in threads:
            t.join(timeout=3.0)
        with self._lock:
            cap = self._cap
            self._cap = None
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass
        self._stop_recording()
        with self._lock:
            if self._state != "error":
                self._state = "idle"
            self._raw_frame = None
            self._jpeg = None
            self._dets = []
            self._source_id = None
            self._source_kind = None
            self._source_name = ""
            self._viewers = 0

    # ------------------------------------------------------------------ threads
    def _capture_loop(
        self, value: Any, stop_evt: threading.Event, ready: threading.Event, loop_file: bool = False
    ) -> None:
        cap = None
        try:
            cap = self.capture_factory(value)
            try:
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            except Exception:
                pass
            with self._lock:
                self._cap = cap
            t0 = time.time()
            fails = 0
            frames_read = 0
            while not stop_evt.is_set():
                if time.time() - t0 > self.max_stream_seconds:
                    break
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    # video files (incl. the demo clip) loop seamlessly at EOF
                    if loop_file and frames_read > 0:
                        try:
                            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        except Exception:
                            pass
                        time.sleep(0.05)
                        fails += 1
                        if fails >= 60:
                            raise RuntimeError("stream unreachable")
                        continue
                    fails += 1
                    if fails >= 30:
                        raise RuntimeError("stream unreachable")
                    time.sleep(0.05)
                    continue
                fails = 0
                frames_read += 1
                t_read = time.time()
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                with self._lock:
                    self._raw_frame = rgb
                    self._raw_ts = time.time()
                    if self._state == "connecting":
                        self._state = "live"
                ready.set()
                # pace fast sources (files / fake captures) to <= ~60 fps so threads do not spin on the GIL
                spent = time.time() - t_read
                if spent < 1.0 / 60.0:
                    stop_evt.wait(1.0 / 60.0 - spent)
        except Exception as e:
            with self._lock:
                self._state = "error"
                self._error = str(e)[:200] if "unreachable" in str(e).lower() else "stream unreachable"
        finally:
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass

    def _infer_loop(self, stop_evt: threading.Event) -> None:
        last_t = time.time()
        while not stop_evt.is_set():
            with self._lock:
                frame = self._raw_frame
                state = self._state
            if frame is None or state != "live":
                last_t = time.time()
                stop_evt.wait(0.02)  # never sleep while holding the lock
                continue
            with self._lock:
                frame = self._raw_frame
            if frame is None:
                continue
            frame = frame.copy()
            now = time.time()
            if now - last_t >= self.detect_budget_s:
                try:
                    dets = self.detector.detect(frame) if self.detector is not None else []
                except Exception:
                    dets = []
                dt = max(1e-3, time.time() - last_t)
                with self._lock:
                    self._dets = dets
                    self._last_detect_ts = time.time()
                    self._fps = 0.9 * self._fps + 0.1 * (1.0 / dt) if self._fps > 0 else 1.0 / dt
                last_t = time.time()
            with self._lock:
                dets = [dict(d) for d in self._dets]
                last_det = self._last_detect_ts
                fps = self._fps
                recording = self._recording
            held = max(0.0, time.time() - last_det)
            shown = []
            for d in dets:
                dd = dict(d)
                dd["held"] = 0.0 if held < 0.08 else min(held, 1.5)
                shown.append(dd)
            if held > 1.5:
                shown = []
            ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            annotated = draw_detections(frame, shown, style="live", fps=fps, timestamp=ts)
            ok, buf = cv2.imencode(
                ".jpg", cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 80]
            )
            if ok:
                with self._lock:
                    self._jpeg = buf.tobytes()
            if recording:
                self._write_record_frame(annotated)
            time.sleep(0.03)

    # ------------------------------------------------------------------ viewers / MJPEG
    def begin_viewer(self) -> None:
        with self._lock:
            if self._viewers >= 1:
                raise TooManyViewers("a viewer is already connected")
            if self._state != "live":
                raise RuntimeError("no live stream")
            self._viewers += 1

    def end_viewer(self) -> None:
        with self._lock:
            self._viewers = max(0, self._viewers - 1)

    def mjpeg_frames(self):
        """Generator of JPEG bytes for an active viewer (call begin_viewer/end_viewer around it)."""
        try:
            while not self._stop_evt.is_set():
                with self._lock:
                    jpeg = self._jpeg
                    st = self._state
                if jpeg is not None and st == "live":
                    yield jpeg
                time.sleep(1.0 / 15.0)
        finally:
            self.end_viewer()

    # ------------------------------------------------------------------ freeze / snapshot / record
    def freeze(self) -> dict[str, Any]:
        with self._freeze_lock:
            with self._lock:
                if self._raw_frame is None:
                    raise RuntimeError("no frame available")
                frame = self._raw_frame.copy()
                dets = [dict(d) for d in self._dets]
                held = max(0.0, time.time() - self._last_detect_ts)
            if held > 1.5:
                dets = []
            t0 = time.perf_counter()
            results = self.identify_fn(Image.fromarray(frame))
            identify_ms = (time.perf_counter() - t0) * 1000.0
            result_dicts = [r.model_dump() if hasattr(r, "model_dump") else r for r in results]
            # annotate frozen still: match/unknown state per leopard result (in order)
            shown = []
            for i, d in enumerate(dets):
                st = "live"
                if i < len(result_dicts):
                    status = result_dicts[i].get("status")
                    st = "match" if status == "OK" else ("unknown" if status == "UNKNOWN" else "live")
                shown.append({**d, "state": st, "held": 0.0})
            ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            still = draw_detections(
                frame,
                shown,
                style="unknown" if any(r.get("status") == "UNKNOWN" for r in result_dicts) else "live",
                fps=None,
                timestamp=ts,
                numbered=len(shown) > 1,
            )
            ok, buf = cv2.imencode(".png", cv2.cvtColor(still, cv2.COLOR_RGB2BGR))
            png = buf.tobytes() if ok else b""
            with self._lock:
                self._frozen_jpeg = png
            return {
                "image_base64": base64.b64encode(png).decode("ascii"),
                "results": result_dicts,
                "detections": shown,
                "identify_ms": round(identify_ms, 1),
                "frozen_at": ts,
            }

    def resume(self) -> None:
        with self._lock:
            self._frozen_jpeg = None

    def snapshot(self, use_frozen: bool = True) -> str:
        with self._lock:
            jpg = self._jpeg
            frz = self._frozen_jpeg
        name = f"snapshot_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.png"
        path = self.out_dir / name
        if use_frozen and frz is not None:
            path.write_bytes(frz)
        elif jpg is not None:
            path.write_bytes(jpg)
        else:
            raise RuntimeError("no frame available")
        return str(path)

    def set_recording(self, on: bool) -> dict[str, Any]:
        with self._lock:
            if on == self._recording:
                return {"recording": self._recording, "path": str(self._rec_path) if self._rec_path else None}
            if on:
                frame = self._raw_frame
                if frame is None:
                    raise RuntimeError("no frame available")
                h, w = frame.shape[:2]
                self._rec_path = self.out_dir / f"record_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4"
                self._writer = cv2.VideoWriter(
                    str(self._rec_path), cv2.VideoWriter_fourcc(*"mp4v"), 12.0, (w, h)
                )
                self._recording = True
                self._rec_last_t = 0.0
            else:
                self._stop_recording()
        return {"recording": self._recording, "path": str(self._rec_path) if self._rec_path else None}

    def _stop_recording(self) -> None:
        with self._lock:
            self._recording = False
            if self._writer is not None:
                try:
                    self._writer.release()
                except Exception:
                    pass
                self._writer = None

    def _write_record_frame(self, annotated_rgb: np.ndarray) -> None:
        if time.time() - getattr(self, "_rec_last_t", 0.0) < 1.0 / 12.0:
            return
        with self._lock:
            w = self._writer
        if w is not None:
            try:
                w.write(cv2.cvtColor(annotated_rgb, cv2.COLOR_RGB2BGR))
                self._rec_last_t = time.time()
            except Exception:
                pass


class URL:
    @staticmethod
    def safe_name(spec: SourceSpec) -> str:
        return mask_url(str(spec.value)) if spec.kind == "stream" else (spec.name or spec.kind)
