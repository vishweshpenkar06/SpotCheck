"""Training augmentations: no_aug vs degrade_aug (no horizontal flip — flank identity!)."""

from __future__ import annotations

from typing import Callable

import numpy as np
import torch
from PIL import Image
from torchvision import transforms as T

from ..degrade import apply_degrade

DEGRADE_TRAIN_TRANSFORMS = [
    "ir_night",
    "motion_blur",
    "defocus_blur",
    "low_res",
    "jpeg",
    "low_light",
    "occlusion",
    "partial_crop",
]


def _base_transform() -> T.Compose:
    return T.Compose(
        [
            T.RandomResizedCrop(224, scale=(0.8, 1.0)),
            T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02),
            T.RandomRotation(degrees=7),
            T.ToTensor(),
            T.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ]
    )


def make_augment(kind: str, seed: int = 0) -> Callable[[Image.Image], "torch.Tensor"]:
    """Return a callable PIL.Image -> normalized tensor for augmentation `kind` in {no_aug, degrade_aug}."""
    base = _base_transform()
    rng = np.random.default_rng(seed)

    def no_aug(img: Image.Image):
        return base(img)

    def degrade_aug(img: Image.Image):
        im = img
        if rng.random() < 0.7:
            n = int(rng.integers(1, 3))
            choices = list(rng.choice(DEGRADE_TRAIN_TRANSFORMS, size=n, replace=False))
            for t in choices:
                sev = int(rng.integers(1, 5))
                s = int(rng.integers(0, 2**31 - 1))
                im = apply_degrade(im, str(t), sev, seed=s)
        return base(im)

    if kind == "no_aug":
        return no_aug
    if kind == "degrade_aug":
        return degrade_aug
    raise ValueError(f"unknown augmentation kind: {kind}")
