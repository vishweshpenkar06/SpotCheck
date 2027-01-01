#!/usr/bin/env python3
"""Regenerate docs/RESULTS.md from results/metrics/*.json."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from spotcheck.eval.report import main  # noqa: E402

if __name__ == "__main__":
    main()
