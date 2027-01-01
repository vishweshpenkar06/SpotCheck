#!/usr/bin/env python3
"""Headless live-screen evidence: synthetic clip → MJPEG/screen checks + annotated video + Freeze & Identify.

Saves: results/demo/live_v1.mp4, results/demo/live_v1.png, results/metrics/live_v1_latency.json, optional g6 shots.
"""

from __future__ import annotations

import argparse
import base64
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import httpx
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

sys.path.insert(0, str(ROOT / "scripts"))

from live_spike import build_synthetic_clip  # noqa: E402

from spotcheck.detect.draw import draw_detections  # noqa: E402
from spotcheck.utils.logging import now_iso  # noqa: E402


def run_offline_loop(ident, clip: Path, every: int = 3, max_frames: int = 0) -> dict:
    det = ident.detector
    cap = cv2.VideoCapture(str(clip))
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 12.0
    out_path = ROOT / "results/demo/live_v1.mp4"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    vw = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (W, H))
    times, identify_ms = [], []
    last_dets: list = []
    last_tick = -1.0
    best = {"conf": -1.0}
    n = 0
    t0 = time.time()
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        n += 1
        if max_frames and n > max_frames:
            break
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        now = time.time()
        fresh = n % every == 1 or not last_dets
        if fresh:
            t1 = time.perf_counter()
            last_dets = det.detect(rgb)
            times.append((time.perf_counter() - t1) * 1000.0)
            last_tick = now
            if last_dets and max(d["conf"] for d in last_dets) > best["conf"]:
                d = max(last_dets, key=lambda x: x["conf"])
                best = {"conf": float(d["conf"]), "frame": rgb.copy(), "det": d, "frame_idx": n}
        held = max(0.0, now - last_tick)
        shown = [{**d, "held": 0.0 if fresh else min(held, 1.5)} for d in last_dets]
        if held > 1.5:
            shown = []
        annotated = draw_detections(
            rgb, shown, style="live", fps=fps_in, timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        )
        vw.write(cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR))
        if best.get("frame_idx") == n:
            Image.fromarray(annotated).save(ROOT / "results/demo/live_v1.png")
    cap.release()
    vw.release()
    elapsed = time.time() - t0
    out = {
        "frames": n,
        "clip_fps": fps_in,
        "loop_fps": n / elapsed if elapsed else None,
        "detect_ms_median": float(np.median(times)) if times else None,
        "detect_ms_p95": float(np.percentile(times, 95)) if times else None,
        "n_fresh_detect_frames": len(times),
        "best_conf": best["conf"],
        "timestamp": now_iso(),
    }
    # freeze & identify on best frame through the real pipeline
    if best.get("frame") is not None:
        t1 = time.perf_counter()
        results = ident.identify(Image.fromarray(best["frame"]))
        identify_ms.append((time.perf_counter() - t1) * 1000.0)
        res = results[0]
        # annotate frozen still: match/unknown state
        state = "match" if res.status == "OK" else ("unknown" if res.status == "UNKNOWN" else "live")
        shown = [{**best["det"], "state": state, "held": 0.0}]
        frozen = draw_detections(
            best["frame"],
            shown,
            style="unknown" if state == "unknown" else "live",
            timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        )
        Image.fromarray(frozen).save(ROOT / "results/demo/live_v1_frozen.png")
        out["freeze_result"] = {
            "status": res.status,
            "top_candidates": [c.model_dump() for c in res.candidates],
            "timings_ms": res.timings_ms,
            "model_version": res.model_version,
            "unknown_threshold": res.unknown_threshold,
            "has_match_view": bool(res.match_view_png_base64),
        }
        out["identify_ms"] = identify_ms[0]
        if res.match_view_png_base64:
            (ROOT / "results/demo/live_v1_match.png").write_bytes(base64.b64decode(res.match_view_png_base64))
    try:
        import torch

        if torch.cuda.is_available():
            out["peak_vram_mb"] = round(torch.cuda.max_memory_allocated() / 1e6, 1)
    except Exception:
        pass
    (ROOT / "results/metrics/live_v1_latency.json").write_text(json.dumps(out, indent=2, default=str))
    return out


def run_http_checks(clip: Path, port: int = 8011) -> dict:
    """Drive the real FastAPI server: upload clip → /live/source → status → freeze → resume → snapshot → stop."""
    out: dict = {}
    env = dict(**__import__("os").environ)
    proc = subprocess.Popen(
        [str(ROOT / ".venv/bin/uvicorn"), "spotcheck.api:app", "--host", "127.0.0.1", "--port", str(port)],
        cwd=ROOT,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        env=env,
    )
    try:
        base = f"http://127.0.0.1:{port}"
        for _ in range(60):
            try:
                if httpx.get(base + "/health", timeout=2).status_code == 200:
                    break
            except Exception:
                pass
            time.sleep(1)
        page = httpx.get(base + "/live", timeout=10)
        tok = page.text.split('name="live-token" content="')[1].split('"')[0]
        hdr = {"X-Live-Token": tok}
        out["live_page_status"] = page.status_code
        out["has_disclaimer"] = "Research prototype" in page.text
        out["csp"] = "Content-Security-Policy" in page.headers
        # upload clip
        with open(clip, "rb") as f:
            r = httpx.post(
                base + "/live/upload",
                files={"file": ("synthetic_clip.mp4", f, "video/mp4")},
                headers=hdr,
                timeout=60,
            )
        out["upload_status"] = r.status_code
        fid = r.json().get("file_id")
        r = httpx.post(
            base + "/live/source", json={"kind": "file", "value": fid, "wait_s": 10}, headers=hdr, timeout=30
        )
        out["source_status"] = r.status_code
        time.sleep(1.5)
        st = httpx.get(base + "/live/status", timeout=10).json()
        out["status_live"] = st.get("state")
        out["fps_reported"] = st.get("fps")
        # mjpeg single-viewer check: first request in a thread would block; rely on manager-level test.
        r = httpx.post(base + "/live/freeze", headers=hdr, timeout=120)
        out["freeze_status"] = r.status_code
        if r.status_code == 200:
            fj = r.json()
            out["freeze_result_status"] = fj["results"][0]["status"]
            out["freeze_has_match_view"] = bool(fj["results"][0].get("match_view_png_base64"))
            Path(ROOT / "results/demo/g6").mkdir(parents=True, exist_ok=True)
            (ROOT / "results/demo/g6/frozen_live.png").write_bytes(base64.b64decode(fj["image_base64"]))
            if fj["results"][0].get("match_view_png_base64"):
                (ROOT / "results/demo/g6/frozen_match_view.png").write_bytes(
                    base64.b64decode(fj["results"][0]["match_view_png_base64"])
                )
            out["freeze_runtime_sec"] = fj.get("identify_ms")
        r = httpx.post(base + "/live/resume", headers=hdr, timeout=10)
        out["resume_status"] = r.status_code
        r = httpx.post(base + "/live/snapshot", headers=hdr, timeout=10)
        out["snapshot_status"] = r.status_code
        r = httpx.post(base + "/live/stop", headers=hdr, timeout=10)
        out["stop_status"] = r.status_code
        out["version"] = httpx.get(base + "/version", timeout=10).json().get("model_version")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--http", action="store_true", help="also run the FastAPI live-screen HTTP flow")
    ap.add_argument("--every", type=int, default=3)
    ap.add_argument("--max-frames", type=int, default=240)
    args = ap.parse_args()
    from spotcheck.pipeline import Identifier

    clip = build_synthetic_clip(ROOT / "results/demo/synthetic_clip.mp4")
    ident = Identifier()
    out = {"offline": run_offline_loop(ident, clip, every=args.every, max_frames=args.max_frames)}
    if args.http:
        out["http"] = run_http_checks(clip)
    existing = {}
    p = ROOT / "results/metrics/live_v1_latency.json"
    if p.exists():
        existing = json.loads(p.read_text())
    existing.update(out)
    p.write_text(json.dumps(existing, indent=2, default=str))
    print(json.dumps(out, indent=2, default=str)[:3000])


if __name__ == "__main__":
    main()
