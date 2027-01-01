from pathlib import Path

import pandas as pd

from spotcheck.detect.prepare import build_yolo_dataset


def _write_tiny_dataset(root: Path):
    (root / "data/interim").mkdir(parents=True, exist_ok=True)
    (root / "data/splits").mkdir(parents=True, exist_ok=True)
    img_dir = root / "imgs"
    img_dir.mkdir(exist_ok=True)
    from PIL import Image

    Image.new("RGB", (200, 100), (50, 60, 70)).save(img_dir / "a.jpg")
    Image.new("RGB", (200, 100), (50, 60, 70)).save(img_dir / "b.jpg")
    Image.new("RGB", (200, 100), (50, 60, 70)).save(img_dir / "c.jpg")
    rows = [
        {"row_id": "D1_1", "image_id": "D1:a.jpg", "path": str(img_dir / "a.jpg"), "identity": "idA", "viewpoint": "left", "bbox": [20.0, 10.0, 100.0, 80.0], "timestamp": None, "source_dataset": "D1", "is_unlabeled": False, "width": 200, "height": 100, "day_night_guess": "day", "camera": None, "time_split": None},
        {"row_id": "D1_2", "image_id": "D1:b.jpg", "path": str(img_dir / "b.jpg"), "identity": "idB", "viewpoint": "left", "bbox": [0.0, 0.0, 50.0, 50.0], "timestamp": None, "source_dataset": "D1", "is_unlabeled": True, "width": 200, "height": 100, "day_night_guess": "day", "camera": None, "time_split": None},
        {"row_id": "D1_3", "image_id": "D1:c.jpg", "path": str(img_dir / "c.jpg"), "identity": "idC", "viewpoint": "left", "bbox": [50.0, 25.0, 100.0, 50.0], "timestamp": None, "source_dataset": "D1", "is_unlabeled": False, "width": 200, "height": 100, "day_night_guess": "day", "camera": None, "time_split": None},
    ]
    pd.DataFrame(rows).to_parquet(root / "data/interim/leopards.parquet", index=False)
    sp = pd.DataFrame(
        [
            {"row_id": "D1_1", "image_id": "D1:a.jpg", "identity": "idA", "source_dataset": "D1", "split": "train"},
            {"row_id": "D1_2", "image_id": "D1:b.jpg", "identity": "idB", "source_dataset": "D1", "split": "val_known"},
            {"row_id": "D1_3", "image_id": "D1:c.jpg", "identity": "idC", "source_dataset": "D1", "split": "test_known"},
        ]
    )
    sp.to_csv(root / "data/splits/D1_seed42.csv", index=False)


def test_build_yolo_dataset_normalization(tmp_path):
    _write_tiny_dataset(tmp_path)
    meta = build_yolo_dataset(split_seed=42, out_dir=tmp_path / "yolo", root=tmp_path, resize_to=None)
    assert meta["counts_images"] == {"train": 1, "val": 1, "test": 1}
    assert meta["counts_boxes"] == {"train": 1, "val": 1, "test": 1}
    label = (tmp_path / "yolo/labels/train").glob("*.txt")
    files = list(label)
    assert len(files) == 1
    parts = files[0].read_text().split()
    assert parts[0] == "0"
    cx, cy, w, h = map(float, parts[1:])
    # bbox [20,10,100,80] on 200x100 -> cx=(20+50)/200=.35, cy=(10+40)/100=.5, w=.5, h=.8
    assert abs(cx - 0.35) < 1e-4 and abs(cy - 0.5) < 1e-4 and abs(w - 0.5) < 1e-4 and abs(h - 0.8) < 1e-4
    data_yaml = (tmp_path / "yolo/data.yaml").read_text()
    assert "leopard" in data_yaml
    # image file copied/symlinked into split dir
    assert (tmp_path / "yolo/images/train/a.jpg").exists()
