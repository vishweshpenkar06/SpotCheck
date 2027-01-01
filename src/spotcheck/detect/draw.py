"""Server-side hitbox renderer (shared by live screen, frozen review and evidence clips).

Visual spec (Sprint 6): live = cyan, match candidate = green + MATCH, UNKNOWN = amber + ?, keyline
2 px dark; rectangle + corner ticks; label pill; top-left telemetry; stale/held boxes dim dashed;
low-confidence dashed + "low"; tiny boxes corner brackets + "small"; max 5 boxes.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

COLORS_BGR = {
    "live": (238, 211, 34),  # #22D3EE cyan (BGR)
    "match": (153, 211, 52),  # #34D399 green
    "unknown": (36, 191, 251),  # #FBBF24 amber
    "low": (184, 163, 148),
}
KEYLINE = (20, 15, 11)  # #0B0F14
PILL_BG = (20, 15, 11)
PILL_TEXT = (252, 250, 248)  # #F8FAFC


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def _dashed_rect(
    img: np.ndarray,
    p1: tuple[int, int],
    p2: tuple[int, int],
    color: tuple[int, int, int],
    thickness: int,
    dash: int = 12,
) -> None:
    x1, y1 = p1
    x2, y2 = p2
    for x in range(x1, x2, dash * 2):
        cv2.line(img, (x, y1), (min(x + dash, x2), y1), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x, y2), (min(x + dash, x2), y2), color, thickness, cv2.LINE_AA)
    for y in range(y1, y2, dash * 2):
        cv2.line(img, (x1, y), (x1, min(y + dash, y2)), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x2, y), (x2, min(y + dash, y2)), color, thickness, cv2.LINE_AA)


def _pill(
    img: np.ndarray,
    text: str,
    org: tuple[int, int],
    font_scale: float = 0.55,
    thickness: int = 1,
    text_color=PILL_TEXT,
    bg=PILL_BG,
    alpha: float = 0.85,
) -> tuple[int, int, int, int]:
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
    pad = 6
    x = int(_clamp(org[0], 0, max(0, img.shape[1] - tw - 2 * pad - 1)))
    y = int(_clamp(org[1], th + 2 * pad + 1, img.shape[0] - 1))
    x0, y0, x1, y1 = x, y - th - 2 * pad, x + tw + 2 * pad, y
    overlay = img.copy()
    cv2.rectangle(overlay, (x0, y0), (x1, y1), bg, -1)
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)
    cv2.putText(
        img,
        text,
        (x + pad, y - pad),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        text_color,
        thickness,
        cv2.LINE_AA,
    )
    return x0, y0, x1, y1


def draw_detections(
    frame_rgb: np.ndarray,
    dets: list[dict[str, Any]],
    style: str = "live",
    fps: float | None = None,
    timestamp: str | None = None,
    max_boxes: int = 5,
    numbered: bool = False,
) -> np.ndarray:
    """Draw detection hitboxes on an RGB frame; returns a new RGB uint8 image."""
    img = cv2.cvtColor(np.asarray(frame_rgb, dtype=np.uint8).copy(), cv2.COLOR_RGB2BGR)
    H, W = img.shape[:2]
    dets = sorted(dets, key=lambda d: -float(d.get("conf", 0.0)))[:max_boxes]
    # telemetry top-left (kept clear of labels: labels avoid the telemetry strip)
    if fps is not None or timestamp is not None:
        parts = []
        if timestamp:
            parts.append(str(timestamp))
        if fps is not None:
            parts.append(f"{fps:.1f} FPS")
        _pill(img, " · ".join(parts), (8, 26), font_scale=0.48, thickness=1)

    for i, d in enumerate(dets):
        x, y, w, h = [float(v) for v in d["bbox"]]
        conf = float(d.get("conf", 0.0))
        state = d.get("state", style)
        held = float(d.get("held", 0.0) or 0.0)
        short = min(w, h)
        area_frac = (w * h) / max(1.0, float(W * H))
        tiny = short < 32 or area_frac < 0.02
        low = conf < 0.35
        color = COLORS_BGR.get(state, COLORS_BGR["live"])
        if low and state == "live":
            color = COLORS_BGR["low"]
        x1, y1, x2, y2 = int(round(x)), int(round(y)), int(round(x + w)), int(round(y + h))
        x1, x2 = max(0, min(W - 1, x1)), max(0, min(W - 1, x2))
        y1, y2 = max(0, min(H - 1, y1)), max(0, min(H - 1, y2))
        stroke = int(round(_clamp(0.02 * short, 2, 5)))
        tick = int(round(_clamp(0.2 * short, 10, 32)))
        col = color
        if held > 0:
            col = tuple(int(c * 0.55) for c in color)

        if held > 0:
            # stale/held: only dim dashed corner ticks
            _dashed_rect(img, (x1, y1), (x2, y2), col, 2, dash=8)
        elif tiny:
            # corner brackets only
            for cx, cy, dx, dy in [(x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)]:
                cv2.line(img, (cx, cy), (cx + dx * tick, cy), KEYLINE, stroke + 2, cv2.LINE_AA)
                cv2.line(img, (cx, cy), (cx, cy + dy * tick), KEYLINE, stroke + 2, cv2.LINE_AA)
                cv2.line(img, (cx, cy), (cx + dx * tick, cy), col, stroke, cv2.LINE_AA)
                cv2.line(img, (cx, cy), (cx, cy + dy * tick), col, stroke, cv2.LINE_AA)
        else:
            if low:
                _dashed_rect(img, (x1, y1), (x2, y2), KEYLINE, stroke + 2, dash=10)
                _dashed_rect(img, (x1, y1), (x2, y2), col, stroke, dash=10)
            else:
                cv2.rectangle(img, (x1, y1), (x2, y2), KEYLINE, stroke + 2, cv2.LINE_AA)
                cv2.rectangle(img, (x1, y1), (x2, y2), col, stroke, cv2.LINE_AA)
            # corner ticks
            for cx, cy, dx, dy in [(x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)]:
                cv2.line(img, (cx, cy), (cx + dx * tick, cy), KEYLINE, stroke + 2, cv2.LINE_AA)
                cv2.line(img, (cx, cy), (cx, cy + dy * tick), KEYLINE, stroke + 2, cv2.LINE_AA)
                cv2.line(img, (cx, cy), (cx + dx * tick, cy), col, stroke, cv2.LINE_AA)
                cv2.line(img, (cx, cy), (cx, cy + dy * tick), col, stroke, cv2.LINE_AA)

        # label
        prefix = f"#{i + 1} " if numbered and len(dets) > 1 else ""
        label = f"{prefix}{d.get('label', 'Leopard')} {conf:.2f}"
        if state == "match":
            label += "  MATCH"
        elif state == "unknown":
            label += "  ?"
        if held > 0:
            label += f" · held {held:.1f}s"
        if low and state != "unknown":
            label += " low"
        if tiny:
            label += " small"
        font_scale = 0.55
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
        # try above box; if not enough room, below; avoid telemetry strip at top-left
        ty = y1 - 6
        if ty - th - 12 < 34:
            ty = min(H - 4, y2 + th + 14)
        tx = x1
        if ty < th + 16:
            tx = min(W - tw - 16, max(tx, int(W * 0.25)))
        _pill(img, label, (tx, ty), font_scale=font_scale, thickness=1)

    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
