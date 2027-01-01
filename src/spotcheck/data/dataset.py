"""Helpers to load split-annotated catalogue rows and crop-cache images."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd
from PIL import Image

from .splits import load_split

REPO_ROOT = Path(__file__).resolve().parents[3]

VAL_SPLITS = ["val_known", "u_val"]
TEST_SPLITS = ["test_known", "u_test"]
TRAIN_SPLITS = ["train"]


def load_dataset(dataset: str, seed: int = 42, root: Path = REPO_ROOT) -> pd.DataFrame:
    """Unified catalogue merged with a split assignment (adds `split`, `split_partition`, `is_val`)."""
    df = pd.read_parquet(root / "data/interim/leopards.parquet")
    df = df[df["source_dataset"] == dataset].copy()
    sp = load_split(dataset, seed, root / "data/splits")
    df = df.merge(sp[["row_id", "split"]], on="row_id", how="left")
    df["identity"] = df["identity"].astype(str)
    df["is_unknown"] = df["split"].isin(["u_val", "u_test"])
    return df


def rows_for_phase(df: pd.DataFrame, phase: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (gallery_df, query_df) for phase in {val, test}."""
    gallery = df[df["split"] == "train"].reset_index(drop=True)
    if phase == "val":
        query = df[df["split"].isin(VAL_SPLITS)].reset_index(drop=True)
    elif phase == "test":
        query = df[df["split"].isin(TEST_SPLITS)].reset_index(drop=True)
    else:
        raise ValueError(phase)
    return gallery, query


def crop_path(row: pd.Series, size: int = 256, root: Path = REPO_ROOT) -> Path:
    p = root / f"data/interim/crops{size}" / row["source_dataset"] / f"{row['row_id']}.jpg"
    if p.exists():
        return p
    return root / row["path"]


def load_crop(row: pd.Series, size: int = 256, root: Path = REPO_ROOT) -> Image.Image:
    with Image.open(crop_path(row, size, root)) as im:
        return im.convert("RGB").copy()


def load_crops(rows: pd.DataFrame, size: int = 256, root: Path = REPO_ROOT) -> list[Image.Image]:
    return [load_crop(r, size, root) for _, r in rows.iterrows()]
