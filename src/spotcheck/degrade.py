"""CCTV-like degradation module: 9 deterministic, seedable transforms × severity 1–5.

Parameters are frozen in `configs/degrade.yaml` (protocol-freeze-v1). Applied to animal crops
for identity evaluation and to full images for detector degradation tests.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

TRANSFORMS = [
    "ir_night",
    "motion_blur",
    "defocus_blur",
    "low_res",
    "jpeg",
    "low_light",
    "occlusion",
    "partial_crop",
    "cctv_preset",
]

_DEFAULT_CFG: dict[str, Any] | None = None


def default_cfg() -> dict[str, Any]:
    global _DEFAULT_CFG
    if _DEFAULT_CFG is None:
        import yaml

        root = Path(__file__).resolve().parents[2]
        with open(root / "configs/degrade.yaml") as f:
            _DEFAULT_CFG = yaml.safe_load(f)
    return _DEFAULT_CFG


def _to_np(img: Image.Image | np.ndarray) -> np.ndarray:
    if isinstance(img, Image.Image):
        return np.asarray(img.convert("RGB"), dtype=np.uint8).copy()
    arr = np.asarray(img)
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=-1)
    if arr.shape[-1] == 4:
        arr = arr[..., :3]
    return arr.astype(np.uint8).copy()


def _to_pil(arr: np.ndarray) -> Image.Image:
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")


def _idx(severity: int) -> int:
    return int(np.clip(severity, 1, 5) - 1)


def _psnr_like_noise(shape: tuple[int, int], rng: np.random.Generator, sigma_px: float) -> np.ndarray:
    return rng.normal(0.0, sigma_px, size=shape).astype(np.float32)


def _vignette(shape: tuple[int, int], strength: float) -> np.ndarray:
    h, w = shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    r2 = ((xx - cx) / max(cx, 1)) ** 2 + ((yy - cy) / max(cy, 1)) ** 2
    r2 = np.clip(r2 / 2.0, 0.0, 1.0)
    return 1.0 - strength * r2


def apply_degrade(
    img: Image.Image | np.ndarray,
    transform: str,
    severity: int,
    seed: int = 0,
    cfg: dict[str, Any] | None = None,
) -> Image.Image:
    """Apply one degradation transform at severity 1–5; deterministic given (transform, severity, seed)."""
    cfg = cfg or default_cfg()
    a = _to_np(img)
    h, w = a.shape[:2]
    rng = np.random.default_rng(seed)
    i = _idx(severity)
    t = cfg["transforms"]

    if transform == "ir_night":
        p = t["ir_night"]
        gray = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY).astype(np.float32)
        gray = (gray - 128.0) * float(p["contrast"][i]) + 128.0
        gray = gray + rng.normal(0.0, float(p["noise_sigma"][i]) * 255.0, size=(h, w)).astype(np.float32)
        gray = gray * _vignette((h, w), float(p["vignette"][i]))
        out = np.stack([gray] * 3, axis=-1)

    elif transform == "motion_blur":
        L = int(t["motion_blur"]["kernel_length"][i])
        angle = float(rng.uniform(0, 180))
        k = np.zeros((L, L), dtype=np.float32)
        c = (L - 1) / 2.0
        rad = np.deg2rad(angle)
        dx, dy = np.cos(rad), np.sin(rad)
        for s in np.linspace(-c, c, 2 * L + 1):
            x = int(round(c + s * dx))
            y = int(round(c + s * dy))
            if 0 <= x < L and 0 <= y < L:
                k[y, x] = 1.0
        k /= max(k.sum(), 1e-6)
        out = cv2.filter2D(a, -1, k, borderType=cv2.BORDER_REFLECT)

    elif transform == "defocus_blur":
        sigma = float(t["defocus_blur"]["sigma"][i])
        ksize = int(2 * round(3 * sigma) + 1)
        out = cv2.GaussianBlur(a, (ksize, ksize), sigmaX=sigma)

    elif transform == "low_res":
        f = int(t["low_res"]["downscale"][i])
        small = cv2.resize(a, (max(1, w // f), max(1, h // f)), interpolation=cv2.INTER_AREA)
        out = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)

    elif transform == "jpeg":
        q = int(t["jpeg"]["quality"][i])
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(a, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), q])
        out = cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB) if ok else a

    elif transform == "low_light":
        p = t["low_light"]
        af = a.astype(np.float32) / 255.0
        af = np.power(np.clip(af, 0, 1), float(p["gamma"][i]))
        af = af * 255.0 + rng.normal(0.0, float(p["noise_sigma"][i]) * 255.0, size=af.shape).astype(
            np.float32
        )
        out = af

    elif transform == "occlusion":
        frac = float(t["occlusion"]["area_fraction"][i])
        out = a.astype(np.float32)
        # one rectangle whose area is `frac` of the image, random placement
        aspect = rng.uniform(0.5, 2.0)
        rh = int(np.clip(np.sqrt(frac * h * w / aspect), 1, h))
        rw = int(np.clip(np.sqrt(frac * h * w * aspect), 1, w))
        y0 = int(rng.integers(0, max(1, h - rh + 1)))
        x0 = int(rng.integers(0, max(1, w - rw + 1)))
        out[y0 : y0 + rh, x0 : x0 + rw, :] = 20.0
        out = out

    elif transform == "partial_crop":
        keep = float(t["partial_crop"]["keep_fraction"][i])
        cw = max(1, int(round(w * keep)))
        side = rng.integers(0, 2)
        x0 = 0 if side == 0 else w - cw
        crop = a[:, x0 : x0 + cw]
        out = cv2.resize(crop, (w, h), interpolation=cv2.INTER_CUBIC)

    elif transform == "cctv_preset":
        # sequential composition of ir_night, motion_blur, low_res, jpeg at the same severity
        cur: Any = img
        for k, comp in enumerate(t["cctv_preset"]["components"]):
            cur = apply_degrade(cur, comp, severity, seed=seed + 17 * (k + 1), cfg=cfg)
        return cur.convert("RGB")

    else:
        raise ValueError(f"Unknown transform: {transform}")

    return _to_pil(out)


def degrade_many(
    img: Image.Image | np.ndarray, transforms: list[str], severity: int, seed: int = 0
) -> dict[str, Image.Image]:
    return {t: apply_degrade(img, t, severity, seed=seed) for t in transforms}
