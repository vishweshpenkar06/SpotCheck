#!/usr/bin/env python3
"""Detector v0 spike: synthetic clip → YOLO hitbox loop with server-side drawing → MJPEG-style video.

"spike — not citable": proves detector training → capture → drawing → FPS → freeze-identify plumbing early.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from spotcheck.detect.draw import draw_detections  # noqa: E402
from spotcheck.detect.infer import Detector  # noqa: E402
from spotcheck.utils.logging import now_iso  # noqa: E402


def build_synthetic_clip(
    out_path: Path, n_images: int = 24, frames_per_image: int = 12, size: tuple[int, int] = (960, 540)
) -> Path:
    """Pan/zoom synthetic clip from D2 No_ID stills (no real leopard CCTV exists; local demo only)."""
    if out_path.exists():
        return out_path
    df = pd.read_parquet(ROOT / "data/interim/leopards.parquet")
    pool = df[(df["source_dataset"] == "D2") & (df["is_unlabeled"])].sample(
        n=min(n_images, 148), random_state=42
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    W, H = size
    vw = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), 12.0, (W, H))
    for _, r in pool.iterrows():
        with Image.open(ROOT / r["path"]) as im:
            im = im.convert("RGB")
            iw, ih = im.size
            # take a crop window (animal hopefully in frame) and pan/zoom slightly
            base_w = min(iw, int(iw * 0.55))
            base_h = min(ih, int(base_w * H / W))
            cw, ch = min(base_w, iw), min(base_h, ih)
            x0 = (iw - cw) // 2
            y0 = (ih - ch) // 2
            for k in range(frames_per_image):
                f = k / max(1, frames_per_image - 1)
                # zoom in 10% over time, shift 3%
                cw2, ch2 = int(cw * (1 - 0.10 * f)), int(ch * (1 - 0.10 * f))
                x = int(np.clip(x0 + (cw - cw2) / 2 + (0.03 * cw) * (f - 0.5), 0, iw - cw2))
                y = int(np.clip(y0 + (ch - ch2) / 2, 0, ih - ch2))
                crop = im.crop((x, y, x + cw2, y + ch2)).resize((W, H), Image.Resampling.BILINEAR)
                arr = cv2.cvtColor(np.asarray(crop), cv2.COLOR_RGB2BGR)
                cv2.putText(
                    arr,
                    "SYNTHETIC CLIP (LeopardID102 No_ID stills, pan/zoom)",
                    (12, H - 14),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (220, 220, 220),
                    1,
                    cv2.LINE_AA,
                )
                vw.write(arr)
    vw.release()
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=None)
    ap.add_argument("--every", type=int, default=3)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--max-frames", type=int, default=0, help="0 = full clip")
    args = ap.parse_args()
    clip = build_synthetic_clip(ROOT / "results/demo/synthetic_clip.mp4")
    cand = (
        [args.weights]
        if args.weights
        else sorted((ROOT / "checkpoints").glob("detector_*_best.pt"))
        + sorted((ROOT / "checkpoints").glob("detector_*_best.onnx"))
    )
    cand = [c for c in cand if c and Path(c).exists()]
    if not cand:
        print("no detector checkpoint found — train the detector v0 first")
        sys.exit(1)
    det = Detector(cand[0], conf=args.conf)
    cap = cv2.VideoCapture(str(clip))
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 12.0
    out_path = ROOT / "results/demo/spike_live.mp4"
    vw = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (W, H))
    last_dets: list[dict] = []
    last_tick = -1.0
    times = []
    best = {"conf": -1.0, "frame": None, "det": None}
    n = 0
    t0 = time.time()
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        n += 1
        if args.max_frames and n > args.max_frames:
            break
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        now = time.time()
        if n % args.every == 1 or not last_dets:
            t1 = time.perf_counter()
            try:
                last_dets = det.detect(rgb)
            except Exception as e:
                print("detect error:", e)
                last_dets = []
            times.append((time.perf_counter() - t1) * 1000.0)
            last_tick = now
            if last_dets and max(d["conf"] for d in last_dets) > best["conf"]:
                d = max(last_dets, key=lambda x: x["conf"])
                best = {"conf": float(d["conf"]), "frame": rgb.copy(), "det": d, "frame_idx": n}
        held = max(0.0, now - last_tick)
        shown = [{**d, "held": held if n % args.every != 1 else 0.0} for d in last_dets]
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        annotated = draw_detections(rgb, shown, style="live", fps=fps_in, timestamp=ts)
        vw.write(cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR))
        if (
            best["frame"] is not None
            and not (ROOT / "results/demo/spike_live.png").exists()
            and best["frame_idx"] == n
        ):
            Image.fromarray(annotated).save(ROOT / "results/demo/spike_live.png")
    cap.release()
    vw.release()
    elapsed = time.time() - t0
    latency = {
        "frames": n,
        "clip": str(clip.relative_to(ROOT)),
        "annotated": str(out_path.relative_to(ROOT)),
        "detector": str(Path(cand[0]).name),
        "every": args.every,
        "detect_ms_median": float(np.median(times)) if times else None,
        "detect_ms_p95": float(np.percentile(times, 95)) if times else None,
        "loop_fps": float(n / elapsed) if elapsed > 0 else None,
        "n_detections_events": int(sum(1 for t in times if t)),
        "best_conf": best["conf"],
        "timestamp": now_iso(),
        "note": "spike — not citable; synthetic clip from D2 No_ID stills",
    }
    try:
        import torch

        if torch.cuda.is_available():
            latency["peak_vram_mb"] = round(torch.cuda.max_memory_allocated() / 1e6, 1)
    except Exception:
        pass
    # freeze & identify on best frame with M1 (if embeddings cache exists)
    if best["det"] is not None:
        try:
            from spotcheck.models.base import load_embeddings
            from spotcheck.models.frozen import FrozenEmbedder

            emb_file = ROOT / "data/interim/embeddings/M1_D1_crops256.parquet"
            if emb_file.exists():
                x, y, w, h = best["det"]["bbox"]
                mx, my = 0.1 * w, 0.1 * h
                crop = (
                    Image.fromarray(best["frame"])
                    .crop(
                        (
                            int(max(0, x - mx)),
                            int(max(0, y - my)),
                            int(min(W, x + w + mx)),
                            int(min(H, y + h + my)),
                        )
                    )
                    .resize((256, 256))
                )
                f = FrozenEmbedder("M1").embed_images([crop])[0]
                row_ids, embs = load_embeddings(emb_file)
                df = pd.read_parquet(ROOT / "data/interim/leopards.parquet")
                idmap = df.set_index("row_id")["identity"].to_dict()
                sims = embs @ f
                by_id: dict[str, float] = {}
                for rid, s in zip(row_ids, sims, strict=False):
                    ident = idmap.get(rid, "?")
                    if s > by_id.get(ident, -9):
                        by_id[ident] = float(s)
                top = sorted(by_id.items(), key=lambda kv: -kv[1])[:3]
                latency["freeze_identify_top3_M1"] = [{"identity": k, "score": round(v, 4)} for k, v in top]
        except Exception as e:
            latency["freeze_identify_error"] = str(e)[:200]
    (ROOT / "results/metrics/spike_latency.json").write_text(json.dumps(latency, indent=2))
    print(json.dumps(latency, indent=2))


if __name__ == "__main__":
    main()
