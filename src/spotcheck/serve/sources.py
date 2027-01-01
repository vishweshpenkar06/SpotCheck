"""Source validation + opaque IDs. Raw user text is never handed directly to OpenCV."""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

ALLOWED_SCHEMES = {"rtsp", "rtsps", "http", "https"}
ALLOWED_VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
MAX_UPLOAD_BYTES = 200 * 1024 * 1024  # 200 MB
MAX_STREAM_SECONDS = 10 * 60


@dataclass
class SourceSpec:
    kind: str  # webcam | file | stream
    value: object  # 0 | path (resolved from uploads registry) | validated URL
    name: str = ""


def mask_url(url: str) -> str:
    """scheme://host only — never scheme://user:pass@host or path/query."""
    try:
        p = urlparse(url)
        host = p.hostname or ""
        return f"{p.scheme}://{host}"
    except Exception:
        return "stream"


def validate_stream_url(url: str) -> str:
    if not isinstance(url, str) or len(url) > 2048 or any(c in url for c in "\r\n\t"):
        raise ValueError("invalid stream URL")
    p = urlparse(url.strip())
    if p.scheme.lower() not in ALLOWED_SCHEMES:
        raise ValueError("unsupported stream scheme")
    if not p.hostname:
        raise ValueError("stream URL missing host")
    return url.strip()


class UploadRegistry:
    """Maps opaque upload IDs to validated temp video files inside upload_dir."""

    def __init__(self, upload_dir: Path):
        self.dir = upload_dir
        self.dir.mkdir(parents=True, exist_ok=True)
        self._map: dict[str, Path] = {}

    def register_existing(self, path: Path) -> str:
        """Used by tests / headless runs to register an already-saved file."""
        ext = path.suffix.lower()
        if ext not in ALLOWED_VIDEO_EXT:
            raise ValueError("unsupported video extension")
        uid = uuid.uuid4().hex
        dest = self.dir / f"{uid}{ext}"
        dest.write_bytes(path.read_bytes())
        self._map[uid] = dest
        return uid

    def register_upload(self, filename: str, stream) -> str:
        """Stream an uploaded file to disk with a size cap; ignores the client filename."""
        ext = Path(filename or "").suffix.lower()
        if ext not in ALLOWED_VIDEO_EXT:
            raise ValueError("unsupported video extension")
        uid = uuid.uuid4().hex
        dest = self.dir / f"{uid}{ext}"
        total = 0
        try:
            with open(dest, "wb") as f:
                while True:
                    chunk = stream.read(1 << 20)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > MAX_UPLOAD_BYTES:
                        raise ValueError("video too large")
                    f.write(chunk)
        except Exception:
            dest.unlink(missing_ok=True)
            raise
        self._map[uid] = dest
        return uid

    def resolve(self, uid: str) -> Path:
        if uid not in self._map:
            raise ValueError("unknown file id")
        p = self._map[uid]
        if not p.exists():
            raise ValueError("file no longer available")
        return p

    def cleanup(self, uid: str | None = None) -> None:
        if uid:
            p = self._map.pop(uid, None)
            if p:
                p.unlink(missing_ok=True)
        else:
            for p in self._map.values():
                p.unlink(missing_ok=True)
            self._map.clear()


def looks_like_video(path: Path) -> bool:
    return (
        path.suffix.lower() in ALLOWED_VIDEO_EXT
        and re.match(r"^[0-9a-f]{32}\.[a-z0-9]+$", path.name) is not None
    )
