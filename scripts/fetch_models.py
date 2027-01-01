#!/usr/bin/env python3
"""Pre-fetch public model weights (HF cache) for a fresh clone; checks local checkpoints."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main() -> None:
    from spotcheck.models.frozen import FrozenEmbedder

    for key in ["M1", "M2"]:
        e = FrozenEmbedder(key)
        print(f"{key}: loaded ({e.input_size_note}, dim={e.dim})")
    ck = ROOT / "checkpoints"
    for name in ["detector_best.pt", "detector_best.onnx", "m3_degrade_aug_seed42.pt", "m3_no_aug_seed42.pt"]:
        p = ck / name
        print(
            f"checkpoint {name}: {'OK' if p.exists() else 'MISSING (copy from local artifacts / release asset)'}"
        )
    print(
        "Calibration: configs/calibration.json",
        "OK" if (ROOT / "configs/calibration.json").exists() else "MISSING",
    )
    print(
        "Data: data/interim/leopards.parquet",
        "OK" if (ROOT / "data/interim/leopards.parquet").exists() else "MISSING — run `make data`",
    )


if __name__ == "__main__":
    main()
