"""Match view: side-by-side query + matched gallery crop with keypoint match lines and caption."""

from __future__ import annotations

import base64
import io

import cv2
import numpy as np
from PIL import Image

CAPTION = "Supports expert review. Not proof of identity."


def _to_rgb(img: Image.Image | np.ndarray) -> np.ndarray:
    if isinstance(img, Image.Image):
        return np.asarray(img.convert("RGB"), dtype=np.uint8)
    arr = np.asarray(img)
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=-1)
    return arr[..., :3].astype(np.uint8)


def make_match_view(
    query_img: Image.Image | np.ndarray,
    gallery_img: Image.Image | np.ndarray,
    matches: list[tuple[tuple[float, float], tuple[float, float]]] | None = None,
    panel: int = 384,
    label_query: str = "Query",
    label_gallery: str = "Gallery match",
    caption: str = CAPTION,
) -> Image.Image:
    """Render side-by-side images with match lines (coordinates already in image pixel space)."""
    q = _to_rgb(query_img)
    g = _to_rgb(gallery_img)
    hq, wq = q.shape[:2]
    hg, wg = g.shape[:2]
    # resize to panels preserving aspect via pad
    qr = np.asarray(Image.fromarray(q).resize((panel, panel), Image.Resampling.BILINEAR))
    gr = np.asarray(Image.fromarray(g).resize((panel, panel), Image.Resampling.BILINEAR))
    canvas = np.zeros((panel + 44, panel * 2 + 8, 3), dtype=np.uint8)
    canvas[:panel, :panel] = qr
    canvas[:panel, panel + 8 :] = gr
    canvas[panel:, :] = (11, 15, 20)
    canvas = cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR)
    if matches:
        sx_q, sy_q = panel / max(1, wq), panel / max(1, hq)
        sx_g, sy_g = panel / max(1, wg), panel / max(1, hg)
        for (qy, qx), (gy, gx) in [(m[0], m[1]) for m in matches][:200]:
            p1 = (int(qx * sx_q), int(qy * sy_q))
            p2 = (int(gx * sx_g) + panel + 8, int(gy * sy_g))
            cv2.line(canvas, p1, p2, (52, 211, 153), 1, cv2.LINE_AA)
        for (qy, qx), (gy, gx) in [(m[0], m[1]) for m in matches][:200]:
            cv2.circle(canvas, (int(qx * sx_q), int(qy * sy_q)), 2, (251, 191, 36), -1, cv2.LINE_AA)
            cv2.circle(
                canvas, (int(gx * sx_g) + panel + 8, int(gy * sy_g)), 2, (251, 191, 36), -1, cv2.LINE_AA
            )
    cv2.putText(
        canvas, label_query[:44], (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA
    )
    cv2.putText(
        canvas,
        label_gallery[:44],
        (panel + 16, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas, caption, (10, panel + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (248, 250, 252), 1, cv2.LINE_AA
    )
    return Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))


def png_base64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")
