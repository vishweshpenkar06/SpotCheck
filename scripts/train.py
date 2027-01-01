#!/usr/bin/env python3
"""Fine-tune M3 (MegaDescriptor-T + ArcFace, ± degrade_aug). Usage: python scripts/train.py --config configs/train/degrade_aug.yaml"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from spotcheck.train.loop import train  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--max-minutes", type=float, default=None)
    args = ap.parse_args()
    m = train(args.config, epochs_override=args.epochs, seed_override=args.seed, max_minutes=args.max_minutes)
    print(json.dumps(m, indent=2, default=str))


if __name__ == "__main__":
    main()
