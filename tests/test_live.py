import time
from pathlib import Path

import pytest
from conftest import make_app
from fastapi.testclient import TestClient

from spotcheck.serve.sources import mask_url, validate_stream_url


def _setup(tmp_path, **kw):
    app, ident, mgr, captures = make_app(tmp_path, **kw)
    client = TestClient(app)
    token = app.state.spotcheck.token
    hdr = {"X-Live-Token": token}
    return client, hdr, mgr, captures


def test_live_requires_token_and_rejects_bad_source(tmp_path):
    client, hdr, mgr, captures = _setup(tmp_path)
    r = client.post("/live/source", json={"kind": "webcam"})
    assert r.status_code == 403
    r = client.post("/live/source", json={"kind": "stream", "value": "file:///etc/passwd"}, headers=hdr)
    assert r.status_code == 400
    r = client.post("/live/source", json={"kind": "evil"}, headers=hdr)
    assert r.status_code == 400


def test_stream_lifecycle_freeze_snapshot_record_stop(tmp_path):
    client, hdr, mgr, captures = _setup(tmp_path)
    r = client.post("/live/source", json={"kind": "webcam"}, headers=hdr)
    assert r.status_code == 200, r.text
    st = client.get("/live/status").json()
    assert st["state"] == "live" and st["source_kind"] == "webcam"
    # wait for annotated frames
    deadline = time.time() + 3
    jpeg = None
    while time.time() < deadline:
        with mgr._lock:
            jpeg = mgr._jpeg
        if jpeg:
            break
        time.sleep(0.05)
    assert jpeg is not None and jpeg[:2] == b"\xff\xd8"
    # wait until a detection tick has produced boxes, then freeze
    deadline = time.time() + 3
    while time.time() < deadline:
        with mgr._lock:
            if mgr._dets:
                break
        time.sleep(0.05)
    r = client.post("/live/freeze", headers=hdr)
    assert r.status_code == 200
    j = r.json()
    assert j["results"][0]["status"] == "OK"
    assert len(j["image_base64"]) > 100
    assert len(j["detections"]) >= 1
    # resume
    assert client.post("/live/resume", headers=hdr).status_code == 200
    # snapshot (server-generated path under outputs)
    r = client.post("/live/snapshot", headers=hdr)
    assert r.status_code == 200
    p = Path(r.json()["path"])
    assert p.exists() and p.parent == (tmp_path / "outputs")
    # record toggle
    r = client.post("/live/record", json={"on": True}, headers=hdr)
    assert r.status_code == 200 and r.json()["recording"] is True
    time.sleep(0.2)
    r = client.post("/live/record", json={"on": False}, headers=hdr)
    assert r.status_code == 200 and r.json()["recording"] is False
    # stop releases capture
    r = client.post("/live/stop", headers=hdr)
    assert r.status_code == 200
    assert captures and captures[0].released
    assert client.get("/live/status").json()["state"] == "idle"


def test_mjpeg_single_viewer_limit(tmp_path):
    client, hdr, mgr, captures = _setup(tmp_path)
    client.post("/live/source", json={"kind": "webcam"}, headers=hdr)
    mgr.begin_viewer()
    r = client.get("/live.mjpeg")
    assert r.status_code == 429
    mgr.end_viewer()
    # generator yields JPEG for active viewer
    mgr.begin_viewer()
    gen = mgr.mjpeg_frames()
    deadline = time.time() + 3
    frame = None
    while time.time() < deadline:
        frame = next(gen)
        if frame:
            break
    gen.close()
    assert frame is not None and frame[:2] == b"\xff\xd8"
    client.post("/live/stop", headers=hdr)


def test_hanging_source_returns_error_and_server_stays_up(tmp_path):
    client, hdr, mgr, captures = _setup(tmp_path, fail_capture=True)
    r = client.post("/live/source", json={"kind": "webcam", "wait_s": 0.5}, headers=hdr)
    assert r.status_code == 502 and r.json()["error_code"] == "stream_unreachable"
    assert client.get("/health").status_code == 200


def test_stream_source_credentials_masked(tmp_path):
    client, hdr, mgr, captures = _setup(tmp_path)
    url = "rtsp://user:supersecret@192.0.2.10:554/stream1"  # pragma: allowlist secret
    r = client.post("/live/source", json={"kind": "stream", "value": url, "wait_s": 2}, headers=hdr)
    assert r.status_code == 200
    st = client.get("/live/status").json()
    assert "supersecret" not in str(st) and st["source_name"] == "rtsp://192.0.2.10"
    assert st["source_id"] and url not in st["source_id"]
    assert mask_url(url) == "rtsp://192.0.2.10"
    client.post("/live/stop", headers=hdr)


def test_stream_url_validation():
    for bad in ["file:///etc/passwd", "gst-launch-1.0 videotestsrc", "ftp://host/x", "rtsp://", ""]:
        with pytest.raises(ValueError):
            validate_stream_url(bad)
    assert validate_stream_url("rtsp://192.0.2.1/live").startswith("rtsp://")


def test_upload_validation(tmp_path):
    client, hdr, mgr, captures = _setup(tmp_path)
    r = client.post(
        "/live/upload", files={"file": ("../../evil.sh", b"#!/bin/sh", "text/plain")}, headers=hdr
    )
    assert r.status_code == 400
    r = client.post(
        "/live/upload", files={"file": ("clip.mp4", b"fake video bytes", "video/mp4")}, headers=hdr
    )
    assert r.status_code == 200 and r.json()["file_id"]
    fid = r.json()["file_id"]
    r = client.post("/live/source", json={"kind": "file", "value": fid, "wait_s": 2}, headers=hdr)
    assert r.status_code == 200
    client.post("/live/stop", headers=hdr)


def test_demo_clip_source(tmp_path):
    from pathlib import Path

    clip = Path(__file__).resolve().parents[1] / "results/demo/synthetic_clip.mp4"
    if not clip.exists():
        pytest.skip("synthetic clip not generated locally")
    client, hdr, mgr, captures = _setup(tmp_path)
    r = client.post("/live/source", json={"kind": "demo", "wait_s": 2}, headers=hdr)
    assert r.status_code == 200, r.text
    st = client.get("/live/status").json()
    assert st["state"] == "live"
    client.post("/live/stop", headers=hdr)
