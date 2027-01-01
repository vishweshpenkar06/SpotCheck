"""Detector inference wrapper: YOLO (.pt) or ONNX via onnxruntime."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[3]


def _to_bgr(image: np.ndarray | Image.Image | str | Path) -> np.ndarray:
    if isinstance(image, (str, Path)):
        import cv2

        bgr = cv2.imread(str(image))
        if bgr is None:
            raise ValueError(f"cannot read image {image}")
        return bgr
    if isinstance(image, Image.Image):
        image = np.asarray(image.convert("RGB"))
    arr = np.asarray(image)
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=-1)
    return arr[..., ::-1].copy() if arr.shape[-1] == 3 else arr


class Detector:
    """Unified detector API. Returns list of {bbox:[x,y,w,h], conf, label} in image pixels."""

    def __init__(
        self,
        weights: str | Path | None = None,
        conf: float = 0.25,
        iou: float = 0.7,
        imgsz: int = 640,
        device: str | None = None,
    ):
        root = REPO_ROOT
        self.weights = Path(weights) if weights else root / "checkpoints/detector_best.pt"
        self.conf = conf
        self.iou = iou
        self.imgsz = imgsz
        self.device = device or ("cuda" if _cuda_available() else "cpu")
        self.kind = "ultralytics"
        self.model = None
        if not self.weights.exists():
            alt = root / "checkpoints/detector_best.onnx"
            if alt.exists():
                self.weights = alt
            else:
                raise FileNotFoundError(f"detector weights not found: {self.weights}")
        if self.weights.suffix == ".onnx":
            import onnxruntime as ort

            providers = (
                ["CUDAExecutionProvider", "CPUExecutionProvider"]
                if self.device.startswith("cuda")
                else ["CPUExecutionProvider"]
            )
            self.session = ort.InferenceSession(str(self.weights), providers=providers)
            self.kind = "onnx"
        else:
            from ultralytics import YOLO

            self.model = YOLO(str(self.weights))

    def detect(self, image: np.ndarray | Image.Image | str | Path) -> list[dict[str, Any]]:
        bgr = _to_bgr(image)
        if self.kind == "onnx":
            return self._detect_onnx(bgr)
        res = self.model.predict(
            bgr, conf=self.conf, iou=self.iou, imgsz=self.imgsz, device=self.device, verbose=False
        )[0]
        out = []
        if res.boxes is None:
            return out
        xyxy = res.boxes.xyxy.cpu().numpy()
        confs = res.boxes.conf.cpu().numpy()
        cls = res.boxes.cls.cpu().numpy().astype(int)
        names = res.names
        for (x1, y1, x2, y2), c, k in zip(xyxy, confs, cls, strict=False):
            out.append(
                {
                    "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                    "conf": float(c),
                    "label": str(names.get(int(k), "leopard")),
                }
            )
        return out

    def _detect_onnx(self, bgr: np.ndarray) -> list[dict[str, Any]]:
        # minimal YOLO v8/11 ONNX postprocess (output shape [1, 4+nc, N] or [1, N, 4+nc])
        h0, w0 = bgr.shape[:2]
        import cv2

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        scale = min(self.imgsz / h0, self.imgsz / w0)
        nh, nw = int(round(h0 * scale)), int(round(w0 * scale))
        resized = cv2.resize(rgb, (nw, nh))
        canvas = np.full((self.imgsz, self.imgsz, 3), 114, dtype=np.uint8)
        canvas[:nh, :nw] = resized
        x = (canvas.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
        inp = self.session.get_inputs()[0]
        out = self.session.run(None, {inp.name: x})[0]
        pred = np.squeeze(out, axis=0)
        if pred.shape[0] < pred.shape[1]:  # [4+nc, N] -> [N, 4+nc]
            pred = pred.T
        boxes = pred[:, :4]
        scores = pred[:, 4:].max(axis=1) if pred.shape[1] > 4 else np.zeros(len(pred))
        keep = scores >= self.conf
        boxes, scores = boxes[keep], scores[keep]
        if len(boxes) == 0:
            return []
        # xywh center -> xyxy in letterboxed coords
        x1 = boxes[:, 0] - boxes[:, 2] / 2
        y1 = boxes[:, 1] - boxes[:, 3] / 2
        x2 = boxes[:, 0] + boxes[:, 2] / 2
        y2 = boxes[:, 1] + boxes[:, 3] / 2
        idxs = _nms(np.stack([x1, y1, x2, y2], 1), scores, self.iou)
        out = []
        for i in idxs[:300]:
            a, b, c, d = x1[i] / scale, y1[i] / scale, x2[i] / scale, y2[i] / scale
            out.append(
                {
                    "bbox": [float(a), float(b), float(c - a), float(d - b)],
                    "conf": float(scores[i]),
                    "label": "leopard",
                }
            )
        return out


def _nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float) -> list[int]:
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1).clip(0) * (y2 - y1).clip(0)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(int(i))
        xx1, yy1 = np.maximum(x1[i], x1[order[1:]]), np.maximum(y1[i], y1[order[1:]])
        xx2, yy2 = np.minimum(x2[i], x2[order[1:]]), np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)
        order = order[1:][iou <= iou_thr]
    return keep


def _cuda_available() -> bool:
    try:
        import torch

        return torch.cuda.is_available()
    except Exception:
        return False
