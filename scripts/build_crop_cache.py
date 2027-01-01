#!/usr/bin/env python3
"""Build resized crop caches: D1 bbox crops (+10% margin), D2 full frames → 256 and 512 px."""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _crop_one(row: dict, root: Path, out_dir: Path, size: int, margin: float) -> tuple[str, bool]:
    out = out_dir / f"{row['row_id']}.jpg"
    if out.exists() and out.stat().st_size > 0:
        return row["row_id"], True
    try:
        with Image.open(root / row["path"]) as im:
            im = im.convert("RGB")
            if row["source_dataset"] == "D1" and row.get("bbox") is not None:
                bbox = row["bbox"]
                if isinstance(bbox, str):
                    bbox = json.loads(bbox)
                x, y, w, h = [float(v) for v in bbox]
                pad_x, pad_y = margin * w, margin * h
                x0 = max(0.0, x - pad_x)
                y0 = max(0.0, y - pad_y)
                x1 = min(float(im.width), x + w + pad_x)
                y1 = min(float(im.height), y + h + pad_y)
                im = im.crop((int(round(x0)), int(round(y0)), int(round(x1)), int(round(y1))))
            im = im.resize((size, size), Image.Resampling.BICUBIC)
            out.parent.mkdir(parents=True, exist_ok=True)
            im.save(out, quality=92)
        return row["row_id"], True
    except Exception:
        return row["row_id"], False


def build(size: int, force: bool = False, workers: int = 8, margin: float = 0.10) -> dict:
    df = pd.read_parquet(ROOT / "data/interim/leopards.parquet")
    out_root = ROOT / f"data/interim/crops{size}"
    if force and out_root.exists():
        import shutil

        shutil.rmtree(out_root)
    rows = df[["row_id", "path", "source_dataset", "bbox"]].to_dict("records")
    out_root.mkdir(parents=True, exist_ok=True)
    ok, failed = 0, []
    with ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(_crop_one, r, ROOT, out_root / r["source_dataset"], size, margin) for r in rows]
        for f in futs:
            rid, good = f.result()
            if good:
                ok += 1
            else:
                failed.append(rid)
    meta = {"size": size, "built": ok, "failed": failed, "total": len(rows), "margin": margin}
    (out_root / "manifest.json").write_text(json.dumps(meta, indent=2))
    print(f"crops{size}: {ok}/{len(rows)} built, {len(failed)} failed")
    return meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", nargs="+", type=int, default=[256, 512])
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    for s in args.sizes:
        build(s, force=args.force, workers=args.workers)


if __name__ == "__main__":
    main()
