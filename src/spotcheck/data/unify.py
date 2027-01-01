"""Build the unified dataframe: raw loaders + readability check + day/night heuristic."""

from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from ..utils.config import load_yaml
from ..utils.logging import get_logger
from .loaders import load_all, project_root

log = get_logger("spotcheck.data.unify")

PARQUET_PATH = "data/interim/leopards.parquet"


def image_stats(path: str | Path) -> dict:
    """Readability + simple luminance/saturation stats on a 64x64 thumbnail."""
    try:
        with Image.open(path) as im:
            im.draft("RGB", (128, 128))
            im = im.convert("RGB")
            w, h = im.size
            arr = np.asarray(im.resize((64, 64)), dtype=np.float32) / 255.0
        lum = float((0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]).mean() * 255.0)
        hsv = _rgb_to_hsv(arr)
        sat = float(hsv[..., 1].mean() * 255.0)
        return {"readable": True, "img_w": w, "img_h": h, "luminance": lum, "saturation": sat}
    except Exception as e:  # unreadable / corrupt
        return {"readable": False, "error": str(e)[:200], "img_w": 0, "img_h": 0, "luminance": None, "saturation": None}


def _rgb_to_hsv(rgb: np.ndarray) -> np.ndarray:
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mx = rgb.max(axis=-1)
    mn = rgb.min(axis=-1)
    diff = mx - mn
    s = np.where(mx > 0, diff / np.maximum(mx, 1e-6), 0.0)
    return np.stack([mx, s, mx], axis=-1)


def day_night_guess(luminance: float, saturation: float, lum_thr: float = 60.0, sat_thr: float = 25.0) -> str:
    """Heuristic: dark or nearly grey images are likely night / IR frames."""
    if luminance is None:
        return "unknown"
    return "night_or_ir" if (luminance < lum_thr or saturation < sat_thr) else "day"


def build_unified(force: bool = False, workers: int = 8) -> pd.DataFrame:
    root = project_root()
    out_path = root / PARQUET_PATH
    eda_dir = root / "results/eda"
    eda_dir.mkdir(parents=True, exist_ok=True)
    if out_path.exists() and not force:
        return pd.read_parquet(out_path)

    cfg = load_yaml(root / "configs/data.yaml")
    dn = cfg.get("day_night", {})
    df = load_all()
    log.info("raw rows: %d", len(df))

    def _stats(p: str) -> dict:
        return image_stats(root / p)

    with ThreadPoolExecutor(workers) as ex:
        stats = list(ex.map(_stats, df["path"].tolist()))
    sdf = pd.DataFrame(stats)
    corrupt = df.loc[~sdf["readable"].to_numpy(), ["row_id", "image_id", "path", "source_dataset"]].to_dict("records")
    with open(eda_dir / "corrupt_files.json", "w") as f:
        json.dump(corrupt, f, indent=2)

    df = df[sdf["readable"].to_numpy()].reset_index(drop=True)
    sdf = sdf[sdf["readable"].to_numpy()].reset_index(drop=True)
    df["width"] = np.maximum(df["width"].to_numpy(), sdf["img_w"].to_numpy())
    df["height"] = np.maximum(df["height"].to_numpy(), sdf["img_h"].to_numpy())
    df["luminance"] = sdf["luminance"].to_numpy().round(2)
    df["saturation"] = sdf["saturation"].to_numpy().round(2)
    df["day_night_guess"] = [
        day_night_guess(l, s, dn.get("luminance_threshold", 60.0), dn.get("saturation_threshold", 25.0))
        for l, s in zip(df["luminance"], df["saturation"])
    ]
    # drop helper keys not needed downstream (keep coco ids for detector/traceability)
    cols = [
        "row_id", "image_id", "path", "identity", "viewpoint", "bbox", "timestamp", "source_dataset",
        "is_unlabeled", "width", "height", "luminance", "saturation", "day_night_guess", "camera",
        "time_split", "coco_ann_id", "coco_image_id",
    ]
    df = df[cols]
    df.to_parquet(out_path, index=False)
    stats_out = {
        "rows": int(len(df)),
        "unreadable": len(corrupt),
        "by_dataset": {k: int(v) for k, v in df.groupby("source_dataset").size().items()},
    }
    with open(eda_dir / "unify_stats.json", "w") as f:
        json.dump(stats_out, f, indent=2)
    log.info("unified rows: %d, unreadable dropped: %d", len(df), len(corrupt))
    return df


if __name__ == "__main__":  # pragma: no cover
    build_unified(force=True)
