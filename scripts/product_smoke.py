#!/usr/bin/env python3
"""Product-layer smoke: API (/identify, /health, /version), CLI, Gradio function, latency profile → G6 evidence."""

from __future__ import annotations

import base64
import json
import subprocess
import sys
import time
from pathlib import Path

import httpx
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from spotcheck.data import dataset as D  # noqa: E402

OUT = ROOT / "results/demo/g6"
OUT.mkdir(parents=True, exist_ok=True)


def pick_sample() -> Path:
    sdf = D.load_dataset("D2", 42)
    row = sdf[(sdf["split"] == "val_known")].iloc[0]
    p = ROOT / row["path"]
    img = Image.open(p).convert("RGB")
    outp = OUT / "input_sample.png"
    img.save(outp)
    return outp


def run_api(sample: Path, port: int = 8012) -> dict:
    proc = subprocess.Popen(
        [str(ROOT / ".venv/bin/uvicorn"), "spotcheck.api:app", "--host", "127.0.0.1", "--port", str(port)],
        cwd=ROOT,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    base = f"http://127.0.0.1:{port}"
    out = {}
    try:
        for _ in range(90):
            try:
                if httpx.get(base + "/health", timeout=2).status_code == 200:
                    break
            except Exception:
                pass
            time.sleep(1)
        lines = []
        health = httpx.get(base + "/health", timeout=10)
        version = httpx.get(base + "/version", timeout=10)
        data = sample.read_bytes()
        r = httpx.post(base + "/identify", files={"file": ("sample.png", data, "image/png")}, timeout=180)
        lines.append(f"GET /health -> {health.status_code} {health.text}")
        lines.append(f"GET /version -> {version.status_code} {json.dumps(version.json())[:400]}")
        lines.append(f"POST /identify (valid image) -> {r.status_code}")
        j = r.json()
        res = j["results"][0]
        lines.append(
            json.dumps(
                {
                    k: res.get(k)
                    for k in [
                        "status",
                        "unknown_threshold",
                        "crop_bbox",
                        "timings_ms",
                        "model_version",
                        "disclaimer",
                        "message",
                    ]
                },
                indent=1,
            )
        )
        lines.append("candidates: " + json.dumps(res.get("candidates")))
        lines.append(f"has match_view: {bool(res.get('match_view_png_base64'))}")
        if res.get("match_view_png_base64"):
            (OUT / "api_match_view.png").write_bytes(base64.b64decode(res["match_view_png_base64"]))
        # error cases
        for name, payload in [("corrupt", b"not-an-image"), ("empty", b"")]:
            rr = httpx.post(base + "/identify", files={"file": ("x.png", payload, "image/png")}, timeout=30)
            lines.append(f"POST /identify ({name}) -> {rr.status_code} {rr.text[:120]}")
        rr = httpx.post(
            base + "/identify",
            files={"file": ("x.png", b"\x00" * (10 * 1024 * 1024 + 5), "image/png")},
            timeout=60,
        )
        lines.append(f"POST /identify (oversized >10MB) -> {rr.status_code} {rr.text[:120]}")
        (OUT / "api_curl.txt").write_text("\n".join(lines) + "\n")
        out = {
            "health": health.status_code,
            "version": version.status_code,
            "identify": r.status_code,
            "identify_status": res.get("status"),
            "identify_candidates": res.get("candidates"),
            "match_view": bool(res.get("match_view_png_base64")),
            "error_cases": "see api_curl.txt",
        }
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()
    return out


def run_cli(sample: Path) -> dict:
    r = subprocess.run(
        [
            str(ROOT / ".venv/bin/python"),
            "-m",
            "spotcheck.cli",
            "identify",
            str(sample),
            "--json",
            "--no-match-view",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=180,
    )
    (OUT / "cli_output.txt").write_text((r.stdout or "") + "\n" + (r.stderr or ""))
    try:
        j = json.loads((r.stdout or "{}").strip())
    except Exception:
        j = {}
    return {"returncode": r.returncode, "status": j.get("status"), "model_version": j.get("model_version")}


def run_gradio(sample: Path) -> dict:
    sys.path.insert(0, str(ROOT))
    import importlib

    mod = importlib.import_module("app.gradio_app")
    img = Image.open(sample).convert("RGB")
    summary, overlay, match, data = mod.run(img, "none", 3)
    (OUT / "gradio_summary.md").write_text(summary)
    if overlay is not None:
        overlay.save(OUT / "gradio_overlay.png")
    if match is not None:
        match.save(OUT / "gradio_match.png")
    demo = mod.build()
    out = {
        "summary_head": summary.splitlines()[0] if summary else "",
        "overlay": overlay is not None,
        "match": match is not None,
        "demo_blocks_built": demo is not None,
        "status": data.get("status") if isinstance(data, dict) else None,
    }
    try:
        demo.close()
    except Exception:
        pass
    return out


def latency_profile(sample: Path, n: int = 25) -> dict:
    from spotcheck.pipeline import Identifier

    ident = Identifier(use_match_view=True)
    img = Image.open(sample).convert("RGB")
    # warmup
    ident.identify(img)
    tot, det, emb, srch, exp = [], [], [], [], []
    for _ in range(n):
        r = ident.identify(img)[0]
        t = r.timings_ms
        tot.append(t.get("total", 0))
        det.append(t.get("detect", 0))
        emb.append(t.get("embed", 0))
        srch.append(t.get("search", 0))
        exp.append(t.get("explain", 0))
    # CPU embed timing (single crop, frozen M1-sized input via M3 on CPU would be slow; use M1 CPU embedder for reference)
    cpu_ms = None
    try:
        from spotcheck.models.frozen import FrozenEmbedder

        e_cpu = FrozenEmbedder("M1", device="cpu")
        crop = D.load_crop(D.load_dataset("D1", 42).iloc[0], 256)
        t0 = time.perf_counter()
        e_cpu.embed_images([crop])
        cpu_ms = (time.perf_counter() - t0) * 1000.0
    except Exception:
        pass
    out = {
        "pipeline": ident.model_version,
        "n_runs": n,
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "total_ms": {"median": float(np.median(tot)), "p95": float(np.percentile(tot, 95))},
        "detect_ms": {"median": float(np.median(det)), "p95": float(np.percentile(det, 95))},
        "embed_ms": {"median": float(np.median(emb)), "p95": float(np.percentile(emb, 95))},
        "search_ms": {"median": float(np.median(srch)), "p95": float(np.percentile(srch, 95))},
        "match_view_ms": {"median": float(np.median(exp)), "p95": float(np.percentile(exp, 95))},
        "m1_embed_cpu_ms_single_crop": cpu_ms,
        "detector_val_speed_ms": (
            json.loads((ROOT / "results/metrics/detector_v0_val.json").read_text())["metrics"].get("speed_ms")
            if (ROOT / "results/metrics/detector_v0_val.json").exists()
            else None
        ),
        "live_offline": (
            json.loads((ROOT / "results/metrics/live_v1_latency.json").read_text()).get("offline", {})
            if (ROOT / "results/metrics/live_v1_latency.json").exists()
            else None
        ),
        "note": "median/p95 over runs after 1 warmup; detector runs via ONNX CPU in pipeline (checkpoints/detector_best.onnx); embedding on RTX 3050",
    }
    (ROOT / "results/metrics/latency.json").write_text(json.dumps(out, indent=2, default=str))
    return out


def main() -> None:
    sample = pick_sample()
    out: dict = {}
    out["cli"] = run_cli(sample)
    print("CLI:", out["cli"])
    out["gradio"] = run_gradio(sample)
    print("Gradio:", out["gradio"])
    out["api"] = run_api(sample)
    print("API:", out["api"])
    out["latency"] = latency_profile(sample, 15)
    print(
        "Latency:",
        json.dumps({k: v for k, v in out["latency"].items() if k in ("total_ms", "embed_ms", "detect_ms")}),
    )
    (OUT / "product_smoke.json").write_text(json.dumps(out, indent=2, default=str))


if __name__ == "__main__":
    main()
