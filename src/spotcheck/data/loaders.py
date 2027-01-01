"""Raw dataset loaders for LeopardID2022 (D1, LILA COCO JSON) and LeopardID102 (D2, HF zip)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]

D1_ROOT = "data/raw/LeopardID2022"
D1_JSON = "leopard.coco/annotations/instances_train2022.json"
D1_IMAGES = "leopard.coco/images/train2022"
D2_ROOT = "data/raw/LeopardID102"
D2_DIR = "LeopardID102"

DATE_RE = re.compile(r"(\d{4}-\d{2}-\d{2})_(\d{2}-\d{2}-\d{2})")
CAM_RE = re.compile(r"(CAM[^_]*)")
CAM_PREFIX_RE = re.compile(r"(CAM\d+)")
IMG_EXTS = {".jpg", ".jpeg", ".png"}


def project_root() -> Path:
    return REPO_ROOT


def _rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO_ROOT.resolve()))
    except Exception:
        return str(path)


# --------------------------------------------------------------------------- D1
def load_d1(root: str | Path | None = None) -> pd.DataFrame:
    """Load LeopardID2022 raw COCO annotations into one row per sighting (annotation).

    Columns: row_id, image_id, path, identity, viewpoint, bbox, timestamp, source_dataset,
    is_unlabeled, width, height, camera. `identity == "____"` (unidentified animal on a frame
    that also has a known animal) is mapped to "unknown" and flagged is_unlabeled.
    """
    root = Path(root) if root else REPO_ROOT / D1_ROOT
    json_path = root / D1_JSON
    img_dir = root / D1_IMAGES
    if not json_path.exists():
        raise FileNotFoundError(f"D1 annotations not found: {json_path}")
    with open(json_path) as f:
        coco = json.load(f)
    images = {int(im["id"]): im for im in coco["images"]}
    rows = []
    for ann in coco["annotations"]:
        im = images[int(ann["image_id"])]
        raw_name = str(ann.get("name", "unknown"))
        is_unlabeled = raw_name == "____"
        identity = "unknown" if is_unlabeled else raw_name
        fname = im["file_name"]
        rows.append(
            {
                "row_id": f"D1_{int(ann['id']):06d}",
                "image_id": f"D1:{fname}",
                "path": _rel(img_dir / fname),
                "identity": identity,
                "viewpoint": ann.get("viewpoint"),
                "bbox": [float(v) for v in ann["bbox"]],
                "timestamp": None,
                "source_dataset": "D1",
                "is_unlabeled": bool(is_unlabeled),
                "width": int(im.get("width") or 0),
                "height": int(im.get("height") or 0),
                "camera": None,
                "coco_ann_id": int(ann["id"]),
                "coco_image_id": int(ann["image_id"]),
            }
        )
    df = pd.DataFrame(rows).sort_values("row_id").reset_index(drop=True)
    return df


# --------------------------------------------------------------------------- D2
def _parse_d2_filename(name: str) -> dict:
    stem = Path(name).stem
    out: dict = {"timestamp": None, "camera": None}
    m = CAM_PREFIX_RE.search(stem) or CAM_RE.search(stem)
    if m:
        out["camera"] = m.group(1)
    m = DATE_RE.search(stem)
    if m:
        out["timestamp"] = f"{m.group(1)} {m.group(2).replace('-', ':')}"
    return out


def _d2_time_split(df: pd.DataFrame) -> pd.Series:
    """Library time-aware split (wildlife_datasets TimeProportionSplit, ratio 0.8, skip unknown).

    Falls back to an identical local implementation if the library is unavailable.
    """
    out = pd.Series([None] * len(df), index=df.index, dtype=object)
    labeled = df[(df["identity"] != "unknown") & df["timestamp"].notna()].copy()
    if labeled.empty:
        return out
    labeled["date"] = pd.to_datetime(labeled["timestamp"]).dt.date
    try:
        from wildlife_datasets.splits import TimeProportionSplit

        sp = TimeProportionSplit(ratio=0.8, identity_skip="unknown")
        idx_train, idx_test = sp.split(labeled)[0]
        idx_train = list(idx_train)
        idx_test = list(idx_test)
    except Exception:
        idx_train, idx_test = [], []
        for _, grp in labeled.groupby("identity"):
            dates = sorted(grp["date"].unique())
            n = len(dates)
            if n > 1:
                k = min(n - 1, max(1, int(round(0.8 * n))))
                tr, te = set(dates[:k]), set(dates[k:])
                for ix, d in grp["date"].items():
                    (idx_train if d in tr else idx_test).append(ix)
            else:
                idx_train += list(grp.index)
    out.loc[idx_train] = "train"
    out.loc[idx_test] = "test"
    return out


def load_d2(root: str | Path | None = None) -> pd.DataFrame:
    """Load LeopardID102 from the extracted HF archive (recursive; No_ID → unknown)."""
    root = Path(root) if root else REPO_ROOT / D2_ROOT
    img_root = root / D2_DIR if (root / D2_DIR).is_dir() else root
    if not img_root.exists():
        raise FileNotFoundError(f"D2 directory not found: {img_root}")
    files = []
    for p in sorted(img_root.rglob("*")):
        if p.is_file() and p.suffix.lower() in IMG_EXTS:
            files.append(p)
    rows = []
    for i, p in enumerate(files):
        rel = p.relative_to(img_root)
        folder = rel.parts[0]
        is_unlabeled = folder == "No_ID"
        meta = _parse_d2_filename(p.name)
        rows.append(
            {
                "row_id": f"D2_{i:05d}",
                "image_id": f"D2:{rel.as_posix()}",
                "path": _rel(p),
                "identity": "unknown" if is_unlabeled else folder,
                "viewpoint": None,
                "bbox": None,
                "timestamp": meta["timestamp"],
                "source_dataset": "D2",
                "is_unlabeled": bool(is_unlabeled),
                "width": 0,
                "height": 0,
                "camera": meta["camera"],
                "coco_ann_id": None,
                "coco_image_id": None,
            }
        )
    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError(f"No images found under {img_root}")
    # D2 is multi-frame camera trap: some filenames repeat? keep all rows; duplicate path keys checked in EDA
    df["time_split"] = _d2_time_split(df)
    return df.reset_index(drop=True)


def load_all(unlabeled_rows: bool = True) -> pd.DataFrame:
    """Concatenate D1 and D2 raw catalogues (without day/night metadata)."""
    d1 = load_d1()
    d2 = load_d2()
    d2["time_split"] = d2["time_split"].astype(object)
    d2["coco_ann_id"] = None
    d2["coco_image_id"] = None
    df = pd.concat([d1, d2], ignore_index=True)
    df["camera"] = df["camera"].astype(object)
    if not unlabeled_rows:
        df = df[~df["is_unlabeled"]].reset_index(drop=True)
    return df
