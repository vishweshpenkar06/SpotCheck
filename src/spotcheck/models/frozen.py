"""Frozen embedders: M1 MegaDescriptor-T-224 and M2 DINOv2 ViT-S/14 via timm."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from PIL import Image
from torchvision import transforms as T

from .base import l2_normalize

MODEL_SPECS = {
    "M1": {
        "timm_name": "hf-hub:BVRA/MegaDescriptor-T-224",
        "norm_mean": (0.5, 0.5, 0.5),
        "norm_std": (0.5, 0.5, 0.5),
        "default_batch": 32,
    },
    "M2": {
        "timm_name": "vit_small_patch14_dinov2.lvd142m",
        "norm_mean": (0.485, 0.456, 0.406),
        "norm_std": (0.229, 0.224, 0.225),
        "default_batch": 8,
    },
}


def build_transform(model_key: str, img_size: int = 224) -> T.Compose:
    spec = MODEL_SPECS[model_key]
    return T.Compose(
        [
            T.Resize((img_size, img_size)),
            T.ToTensor(),
            T.Normalize(spec["norm_mean"], spec["norm_std"]),
        ]
    )


class FrozenEmbedder:
    """Thin wrapper around a timm backbone returning L2-normalised embeddings."""

    def __init__(
        self, model_key: str, device: str | None = None, img_size: int = 224, batch_size: int | None = None
    ):
        import timm

        if model_key not in MODEL_SPECS:
            raise ValueError(f"unknown frozen model {model_key}")
        self.model_key = model_key
        self.spec = MODEL_SPECS[model_key]
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.img_size = img_size
        self.batch_size = batch_size or self.spec["default_batch"]
        kwargs: dict = {"pretrained": True}
        if model_key == "M1":
            kwargs["num_classes"] = 0
        elif model_key == "M2":
            # DINOv2 timm config is fixed 518; try img_size=224 to keep compute light at parity with M1.
            try:
                model = timm.create_model(
                    self.spec["timm_name"], pretrained=True, num_classes=0, img_size=img_size
                )
                self.model = model.to(self.device).eval()
                self.input_size_note = f"img_size={img_size}"
            except Exception:
                model = timm.create_model(self.spec["timm_name"], pretrained=True, num_classes=0)
                self.model = model.to(self.device).eval()
                self.img_size = 518
                self.input_size_note = "native 518 (img_size override unsupported)"
            self.transform = build_transform(model_key, self.img_size)
            return
        self.model = timm.create_model(self.spec["timm_name"], **kwargs).to(self.device).eval()
        self.input_size_note = f"img_size={img_size}"
        self.transform = build_transform(model_key, img_size)

    @property
    def dim(self) -> int:
        with torch.no_grad():
            x = torch.zeros(1, 3, self.img_size, self.img_size, device=self.device)
            return int(self.model(x).shape[1])

    @torch.no_grad()
    def embed_images(self, images: Sequence[Image.Image]) -> np.ndarray:
        out = []
        use_amp = self.device.startswith("cuda")
        for i in range(0, len(images), self.batch_size):
            batch = images[i : i + self.batch_size]
            x = torch.stack([self.transform(im.convert("RGB")) for im in batch]).to(self.device)
            with torch.autocast(device_type=self.device.split(":")[0], enabled=use_amp, dtype=torch.float16):
                f = self.model(x)
            out.append(f.float().cpu().numpy())
        if not out:
            return np.zeros((0, self.dim), dtype=np.float32)
        return l2_normalize(np.concatenate(out, axis=0))

    @torch.no_grad()
    def embed_paths(self, paths: Sequence[str | Path]) -> np.ndarray:
        out = []
        for i in range(0, len(paths), self.batch_size):
            batch = []
            for p in paths[i : i + self.batch_size]:
                with Image.open(p) as im:
                    batch.append(im.convert("RGB").copy())
            out.append(self.embed_images(batch))
        if not out:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.concatenate(out, axis=0)
