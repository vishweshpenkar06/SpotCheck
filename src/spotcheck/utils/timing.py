"""Timing helper."""

from __future__ import annotations

import time
from contextlib import contextmanager


@contextmanager
def Timer():
    t0 = time.perf_counter()
    out = {"seconds": 0.0}
    try:
        yield out
    finally:
        out["seconds"] = time.perf_counter() - t0
