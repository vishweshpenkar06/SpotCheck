import json
from pathlib import Path

import pandas as pd
import pytest

from spotcheck.data.loaders import load_d1, load_d2

ROOT = Path(__file__).resolve().parents[1]
PARQUET = ROOT / "data/interim/leopards.parquet"


def test_load_d1_synthetic(tmp_path):
    ann = tmp_path / "leopard.coco/annotations"
    ann.mkdir(parents=True)
    coco = {
        "images": [
            {"id": 1, "file_name": "a.jpg", "width": 800, "height": 600, "date_captured": None},
            {"id": 2, "file_name": "b.jpg", "width": 800, "height": 600, "date_captured": None},
        ],
        "annotations": [
            {"id": 1, "image_id": 1, "name": "idA", "bbox": [10, 20, 100, 50], "viewpoint": "left"},
            {"id": 2, "image_id": 2, "name": "____", "bbox": [1, 2, 3, 4], "viewpoint": None},
            {"id": 3, "image_id": 2, "name": "idB", "bbox": [5, 6, 7, 8], "viewpoint": "right"},
        ],
        "categories": [{"id": 0, "name": "leopard"}],
        "licenses": [{"name": "test"}],
    }
    (ann / "instances_train2022.json").write_text(json.dumps(coco))
    df = load_d1(tmp_path)
    assert len(df) == 3
    assert df["identity"].tolist() == ["idA", "unknown", "idB"] or set(df["identity"]) == {"idA", "unknown", "idB"}
    assert int(df["is_unlabeled"].sum()) == 1
    assert df.loc[df["identity"] == "idA", "bbox"].iloc[0] == [10.0, 20.0, 100.0, 50.0]
    assert df["timestamp"].isna().all()
    assert df["image_id"].nunique() == 2


def test_load_d2_synthetic(tmp_path):
    root = tmp_path / "LeopardID102"
    (root / "Lp0001").mkdir(parents=True)
    (root / "No_ID/sub").mkdir(parents=True)
    f1 = "CTS2021_CAM51-J08-1105_2021-05-03_23-31-32_I__00001.JPG"
    f2 = "CTS2021_CAM51-J08-1105_2021-05-04_01-31-32_I__00002.JPG"
    f3 = "CTS2021_CAM51-J08-1105_2021-05-03_23-31-32_I__00003.JPG"
    for p in [root / "Lp0001" / f1, root / "Lp0001" / f2, root / "No_ID" / f3, root / "No_ID/sub" / f1]:
        p.write_bytes(b"")
    df = load_d2(tmp_path)
    assert len(df) == 4
    assert int(df["is_unlabeled"].sum()) == 2
    assert set(df.loc[~df["is_unlabeled"], "identity"]) == {"Lp0001"}
    r = df[df["path"].str.contains("Lp0001")].iloc[0]
    assert r["camera"] == "CAM51"
    assert r["timestamp"].startswith("2021-05-")
    labeled = df[~df["is_unlabeled"]]
    assert set(labeled["time_split"]) <= {"train", "test"}


@pytest.mark.realdata
@pytest.mark.skipif(not PARQUET.exists(), reason="real datasets not downloaded")
def test_real_unified_counts():
    df = pd.read_parquet(PARQUET)
    d1 = df[df["source_dataset"] == "D1"]
    d2 = df[df["source_dataset"] == "D2"]
    assert d1["image_id"].nunique() == 6795
    assert len(d1) == 6825
    assert (~d1["is_unlabeled"]).sum() == 6806
    assert d1["is_unlabeled"].sum() == 19
    assert d1["identity"].nunique() == 431  # 430 known + unknown
    assert int(d1["timestamp"].notna().sum()) == 0
    assert len(d2) == 865
    assert d2["is_unlabeled"].sum() == 148
    assert d2["identity"].nunique() == 102  # 101 known + unknown
    assert (d2["bbox"].isna()).all()
    for col in ["row_id", "image_id", "path", "identity", "viewpoint", "bbox", "timestamp", "source_dataset",
                "is_unlabeled", "width", "height", "day_night_guess"]:
        assert col in df.columns
