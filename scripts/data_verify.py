#!/usr/bin/env python3
"""Write / verify data/manifests/MANIFEST.sha256 (raw archives, annotations, image index digest)."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAN_DIR = ROOT / "data/manifests"
MAN_DIR.mkdir(parents=True, exist_ok=True)

TARGETS = [
    "data/raw/LeopardID2022/leopard.coco.tar.gz",
    "data/raw/LeopardID2022/leopard.coco/annotations/instances_train2022.json",
    "data/raw/LeopardID102/LeopardID102.zip",
]
INDEX_DIRS = {
    "D1_images": ("data/raw/LeopardID2022/leopard.coco/images/train2022", (".jpg", ".jpeg", ".png")),
    "D2_images": ("data/raw/LeopardID102/LeopardID102", (".jpg", ".jpeg", ".png")),
}


def sha256_file(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def index_digest(rel_dir: str, exts: tuple[str, ...]) -> tuple[str, int]:
    base = ROOT / rel_dir
    entries = []
    if base.exists():
        for p in sorted(base.rglob("*")):
            if p.is_file() and p.suffix.lower() in exts:
                entries.append(f"{p.relative_to(ROOT).as_posix()}|{p.stat().st_size}")
    h = hashlib.sha256("\n".join(entries).encode()).hexdigest()
    return h, len(entries)


def compute() -> dict[str, str]:
    out: dict[str, str] = {}
    for rel in TARGETS:
        p = ROOT / rel
        if p.exists():
            out[rel] = sha256_file(p)
    for name, (rel_dir, exts) in INDEX_DIRS.items():
        digest, n = index_digest(rel_dir, exts)
        out[f"INDEX:{name}:count={n}"] = digest
    return out


def write_manifest() -> None:
    values = compute()
    payload = []
    for k, v in values.items():
        payload.append(f"{v}  {k}")
    (MAN_DIR / "MANIFEST.sha256").write_text("\n".join(payload) + "\n")
    (MAN_DIR / "manifest_meta.json").write_text(
        json.dumps({"note": "INDEX entries are sha256 over sorted 'path|size' lines; archives hashed in full", "entries": values}, indent=2)
    )
    print(f"manifest written: {len(values)} entries")


def verify_manifest() -> bool:
    man = MAN_DIR / "MANIFEST.sha256"
    if not man.exists():
        print("manifest missing")
        return False
    expected = {}
    for line in man.read_text().splitlines():
        if not line.strip():
            continue
        h, k = line.split("  ", 1)
        expected[k] = h
    actual = compute()
    ok = True
    for k, h in expected.items():
        if k.startswith("INDEX:"):
            if actual.get(k) != h:
                print(f"MISMATCH {k}")
                ok = False
        else:
            if actual.get(k) != h:
                print(f"MISMATCH {k}")
                ok = False
    for k in actual:
        if k not in expected:
            print(f"NEW-ENTRY {k}")
    print("MANIFEST OK" if ok else "MANIFEST FAILED")
    return ok


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    if args.verify:
        sys.exit(0 if verify_manifest() else 1)
    write_manifest()


if __name__ == "__main__":
    main()
