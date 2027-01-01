#!/usr/bin/env python3
"""Download D1 (LeopardID2022, LILA) and D2 (LeopardID102, Hugging Face) — free, resumable.

Usage: python scripts/download_data.py [--d1] [--d2]
Existing files / extracted folders are kept.
"""

from __future__ import annotations

import argparse
import subprocess
import tarfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
D1_URL = "https://lilawildlife.blob.core.windows.net/lila-wildlife/wild-me/leopard.coco.tar.gz"
D1_MIRRORS = [
    "https://storage.googleapis.com/public-datasets-lila/wild-me/leopard.coco.tar.gz",
    "http://us-west-2.opendata.source.coop.s3.amazonaws.com/agentmorris/lila-wildlife/wild-me/leopard.coco.tar.gz",
]
D2_URL = "https://huggingface.co/datasets/WildCAT-Datasets/LeopardID102/resolve/main/LeopardID102.zip"


def curl(url: str, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["curl", "-sL", "-C", "-", "-o", str(out), url]
    print("+", " ".join(cmd))
    subprocess.run(cmd, check=True)


def download_d1() -> None:
    raw = ROOT / "data/raw/LeopardID2022"
    archive = raw / "leopard.coco.tar.gz"
    marker = raw / "leopard.coco/annotations/instances_train2022.json"
    if marker.exists():
        print("D1 already extracted")
        return
    if not archive.exists() or archive.stat().st_size < 2_000_000_000:
        curl(D1_URL, archive)
    with tarfile.open(archive, "r:gz") as tf:
        tf.extractall(raw, filter="data")
    if not marker.exists():
        raise RuntimeError("D1 extraction incomplete")
    print("D1 ready", marker)


def download_d2() -> None:
    raw = ROOT / "data/raw/LeopardID102"
    zpath = raw / "LeopardID102.zip"
    marker = raw / "LeopardID102"
    if marker.is_dir() and any(marker.rglob("*.JPG")):
        print("D2 already extracted")
        return
    if not zpath.exists() or zpath.stat().st_size < 800_000_000:
        curl(D2_URL, zpath)
    raw.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zpath) as zf:
        zf.extractall(raw)
    print("D2 ready", marker)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--d1", action="store_true")
    ap.add_argument("--d2", action="store_true")
    args = ap.parse_args()
    do1 = args.d1 or not (args.d1 or args.d2)
    do2 = args.d2 or not (args.d1 or args.d2)
    if do1:
        download_d1()
    if do2:
        download_d2()


if __name__ == "__main__":
    main()
