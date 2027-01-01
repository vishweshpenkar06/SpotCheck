"""Prepare YOLO-format detection dataset from D1 COCO boxes using the identification splits."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from ..data.splits import load_split

REPO_ROOT = Path(__file__).resolve().parents[3]


def image_split_map(d1: pd.DataFrame, split_seed: int = 42, root: Path = REPO_ROOT) -> dict[str, str]:
    """Assign each raw D1 image to detector train/val/test from the identification split.

    Priority: test (test_known/u_test) > val (val_known) > train (train or excluded-only extras).
    """
    sp = load_split("D1", split_seed, root / "data/splits")
    m = d1.merge(sp[["row_id", "split"]], on="row_id", how="left")
    out: dict[str, str] = {}
    for image_id, grp in m.groupby("image_id"):
        splits = set(grp["split"].dropna().astype(str))
        if splits & {"test_known", "u_test"}:
            out[image_id] = "test"
        elif "val_known" in splits:
            out[image_id] = "val"
        else:
            # train rows + images whose identities were excluded from identity eval (safe extras)
            out[image_id] = "train"
    return out


def build_yolo_dataset(
    split_seed: int = 42,
    out_dir: str | Path | None = None,
    root: Path = REPO_ROOT,
    resize_to: int | None = 768,
) -> dict[str, Any]:
    out = Path(out_dir) if out_dir else root / "data/interim/yolo"
    df = pd.read_parquet(root / "data/interim/leopards.parquet")
    d1 = df[df["source_dataset"] == "D1"].copy()
    imap = image_split_map(d1, split_seed, root)
    for sp in ["train", "val", "test"]:
        (out / "images" / sp).mkdir(parents=True, exist_ok=True)
        (out / "labels" / sp).mkdir(parents=True, exist_ok=True)

    from concurrent.futures import ThreadPoolExecutor

    counts = {"train": 0, "val": 0, "test": 0}
    boxes_total = {"train": 0, "val": 0, "test": 0}
    manifest_rows = []
    img_tasks = []

    def _copy_resize(src_path, dest_path, resize):
        if dest_path.exists():
            return True
        if resize:
            from PIL import Image

            try:
                with Image.open(src_path) as im:
                    im = im.convert("RGB")
                    im.thumbnail((resize, resize), Image.Resampling.LANCZOS)
                    im.save(dest_path, quality=90)
                return True
            except Exception:
                return False
        try:
            os.symlink(src_path.resolve(), dest_path)
        except FileExistsError:
            pass
        except OSError:
            from shutil import copy2

            copy2(src_path, dest_path)
        return True

    for image_id, grp in d1.groupby("image_id"):
        sp = imap[image_id]
        src = root / grp["path"].iloc[0]
        w = float(grp["width"].iloc[0])
        h = float(grp["height"].iloc[0])
        if w <= 0 or h <= 0:
            continue
        lines = []
        for _, r in grp.iterrows():
            bbox = r["bbox"]
            if bbox is None or (isinstance(bbox, float) and pd.isna(bbox)):
                continue
            x, y, bw, bh = [float(v) for v in bbox]
            if bw <= 1 or bh <= 1:
                continue
            cx = (x + bw / 2.0) / w
            cy = (y + bh / 2.0) / h
            nw = bw / w
            nh = bh / h
            cx = float(min(max(cx, 0.0), 1.0))
            cy = float(min(max(cy, 0.0), 1.0))
            nw = float(min(max(nw, 0.0), 1.0))
            nh = float(min(max(nh, 0.0), 1.0))
            if nw <= 0 or nh <= 0:
                continue
            lines.append(f"0 {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
        if not lines:
            continue
        fname = image_id.split(":", 1)[1].replace("/", "__")
        stem = Path(fname).stem
        link_img = out / "images" / sp / fname
        label_path = out / "labels" / sp / f"{stem}.txt"
        label_path.write_text("\n".join(lines) + "\n")
        img_tasks.append((src, link_img, resize_to))
        counts[sp] += 1
        boxes_total[sp] += len(lines)
        manifest_rows.append({"image_id": image_id, "split": sp, "file": fname, "n_boxes": len(lines)})

    with ThreadPoolExecutor(8) as ex:
        list(ex.map(lambda t: _copy_resize(t[0], t[1], t[2]), img_tasks))

    data_yaml = {
        "path": str(out.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {0: "leopard"},
    }
    (out / "data.yaml").write_text(yaml.safe_dump(data_yaml, sort_keys=False))
    meta = {
        "counts_images": counts,
        "counts_boxes": boxes_total,
        "data_yaml": str(out / "data.yaml"),
        "split_seed": split_seed,
        "rows": manifest_rows,
    }
    (out / "manifest.json").write_text(json.dumps(meta, indent=2))
    return meta
