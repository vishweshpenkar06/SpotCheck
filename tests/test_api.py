from conftest import make_app, png_bytes
from fastapi.testclient import TestClient


def _client(tmp_path, **kw):
    app, ident, mgr, captures = make_app(tmp_path, **kw)
    return TestClient(app), app, ident, mgr, captures


def test_health_and_version(tmp_path):
    c, *_ = _client(tmp_path)
    r = c.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"
    v = c.get("/version")
    assert v.status_code == 200 and "git_commit" in v.json() and "disclaimer" in v.json()


def test_identify_valid_and_errors(tmp_path):
    c, *_ = _client(tmp_path)
    r = c.post("/identify", files={"file": ("x.png", png_bytes(), "image/png")})
    assert r.status_code == 200
    j = r.json()
    assert len(j["results"]) == 1
    res = j["results"][0]
    assert res["status"] == "OK"
    assert res["candidates"][0]["individual_id"] == "L-001"
    assert "disclaimer" in res and "Research prototype" in res["disclaimer"]
    # corrupt bytes
    r = c.post("/identify", files={"file": ("x.png", b"not an image", "image/png")})
    assert r.status_code == 400 and r.json()["error_code"] == "invalid_image"
    # empty
    r = c.post("/identify", files={"file": ("x.png", b"", "image/png")})
    assert r.status_code == 400 and r.json()["error_code"] == "empty"
    # oversized > 10MB
    big = b"\x00" * (10 * 1024 * 1024 + 10)
    r = c.post("/identify", files={"file": ("x.png", big, "image/png")})
    assert r.status_code == 413 and r.json()["error_code"] == "too_large"


def test_identify_unknown_status(tmp_path):
    c, *_ = _client(tmp_path, status="UNKNOWN")
    r = c.post("/identify", files={"file": ("x.png", png_bytes(), "image/png")})
    assert r.status_code == 200
    assert r.json()["results"][0]["status"] == "UNKNOWN"


def test_host_header_and_security_headers(tmp_path):
    c, *_ = _client(tmp_path)
    r = c.get("/live")
    assert r.status_code == 200
    assert "Content-Security-Policy" in r.headers and "X-Frame-Options" in r.headers
    assert "no-store" in r.headers.get("Cache-Control", "")
    assert "Research prototype" in r.text and "live-token" in r.text
    r = c.get("/health", headers={"Host": "evil.example"})
    assert r.status_code == 403


def test_errors_do_not_leak_details(tmp_path):
    c, *_ = _client(tmp_path)
    r = c.post("/identify", files={"file": ("x.png", b"junk", "image/png")})
    body = r.text.lower()
    assert "traceback" not in body and "/home" not in body
