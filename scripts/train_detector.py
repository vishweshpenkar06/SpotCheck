#!/usr/bin/env python3
"""Train / evaluate the YOLO leopard detector (v0 spike or final)."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from spotcheck.detect.prepare import build_yolo_dataset  # noqa: E402
from spotcheck.utils.logging import now_iso  # noqa: E402
from spotcheck.utils.results import write_result  # noqa: E402
from spotcheck.utils.runmeta import build_metadata, git_commit  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolo11n.pt", help="yolo11n.pt or yolo26n.pt")
    ap.add_argument("--name", default=None)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resize-to", type=int, default=768)
    ap.add_argument("--no-train", action="store_true", help="only evaluate existing checkpoint")
    ap.add_argument("--weights", default=None, help="existing checkpoint for --no-train")
    args = ap.parse_args()

    yolo_dir = ROOT / "data/interim/yolo"
    if not (yolo_dir / "data.yaml").exists():
        meta = build_yolo_dataset(resize_to=args.resize_to)
        print("yolo dataset built:", meta["counts_images"], meta["counts_boxes"])
    name = args.name or args.model.replace(".pt", "")
    project = str(ROOT / "results/runs/detector")
    best_ckpt = ROOT / f"checkpoints/detector_{name}_best.pt"
    if not args.no_train:
        from ultralytics import YOLO

        model = YOLO(args.model)
        model.train(
            data=str(yolo_dir / "data.yaml"),
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            patience=args.patience,
            seed=args.seed,
            deterministic=True,
            project=project,
            name=name,
            exist_ok=True,
            amp=True,
            plots=False,
            workers=args.workers,
            device=0,
            verbose=True,
            cache=False,
        )
        run_best = Path(model.trainer.best)
        best_ckpt.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(run_best, best_ckpt)
        last_ckpt = Path(model.trainer.last)
        shutil.copy2(last_ckpt, ROOT / f"checkpoints/detector_{name}_last.pt")
    else:
        if args.weights:
            best_ckpt = Path(args.weights)
        if not best_ckpt.exists():
            raise SystemExit(f"checkpoint missing: {best_ckpt}")

    from ultralytics import YOLO

    model = YOLO(str(best_ckpt))
    val = model.val(
        data=str(yolo_dir / "data.yaml"),
        split="val",
        imgsz=args.imgsz,
        batch=args.batch,
        device=0,
        workers=args.workers,
        plots=False,
        verbose=False,
    )
    metrics = {
        "precision": float(val.box.mp),
        "recall": float(val.box.mr),
        "mAP50": float(val.box.map50),
        "mAP50_95": float(val.box.map),
        "speed_ms": {k: float(v) for k, v in (getattr(val, "speed", {}) or {}).items()},
    }
    meta = build_metadata(
        "detector",
        name,
        "D1",
        "val",
        args.seed,
        ROOT / "configs/detector.yaml",
        split_hash="see-split-stats",
        command=" ".join(sys.argv),
        extra={
            "contaminated": False,
            "model": args.model,
            "epochs": args.epochs,
            "imgsz": args.imgsz,
            "checkpoint": str(best_ckpt.relative_to(ROOT)),
        },
    )
    del meta["model"]
    meta["model"] = name
    payload = {
        "meta": meta,
        "metrics": metrics,
        "checkpoint": str(best_ckpt.relative_to(ROOT)),
        "git_commit": git_commit(),
        "timestamp": now_iso(),
    }
    write_result(ROOT / f"results/metrics/detector_{name}_val.json", payload)
    # export ONNX once (best effort)
    try:
        onnx_path = model.export(format="onnx", imgsz=args.imgsz, simplify=True, opset=17)
        shutil.copy2(onnx_path, ROOT / f"checkpoints/detector_{name}_best.onnx")
        print("onnx exported:", onnx_path)
    except Exception as e:
        print("onnx export failed:", e)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
