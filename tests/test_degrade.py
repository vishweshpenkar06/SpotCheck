import numpy as np
import pytest
from PIL import Image

from spotcheck.degrade import TRANSFORMS, apply_degrade, default_cfg


def synth_image(seed: int = 0, size: int = 128) -> Image.Image:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    img = np.zeros((size, size, 3), dtype=np.float32)
    img[..., 0] = 120 + 80 * np.sin(xx / 7.0) * np.cos(yy / 11.0)
    img[..., 1] = 110 + 70 * np.cos(xx / 5.0) * np.sin(yy / 9.0)
    img[..., 2] = 100 + 60 * np.sin((xx + yy) / 13.0)
    img += rng.normal(0, 8, size=img.shape)
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    if mse == 0:
        return 100.0
    return float(10 * np.log10(255.0**2 / mse))


def test_shape_dtype_preserved_all_transforms():
    img = synth_image(1)
    for t in TRANSFORMS:
        for sev in [1, 3, 5]:
            out = apply_degrade(img, t, sev, seed=0)
            assert out.size == img.size
            assert out.mode == "RGB"


def test_determinism_same_seed():
    img = synth_image(2)
    for t in TRANSFORMS:
        a = np.asarray(apply_degrade(img, t, 3, seed=5))
        b = np.asarray(apply_degrade(img, t, 3, seed=5))
        assert np.array_equal(a, b), t


def test_different_seed_changes_stochastic_transforms():
    img = synth_image(3)
    for t in ["ir_night", "motion_blur", "low_light", "occlusion", "partial_crop", "cctv_preset"]:
        a = np.asarray(apply_degrade(img, t, 3, seed=1))
        b = np.asarray(apply_degrade(img, t, 3, seed=999))
        assert not np.array_equal(a, b), t


@pytest.mark.parametrize(
    "transform",
    ["ir_night", "motion_blur", "defocus_blur", "low_res", "jpeg", "low_light", "cctv_preset"],
)
def test_quality_proxy_monotonic_psnr(transform):
    imgs = [synth_image(s, 160) for s in range(4)]
    means = []
    for sev in [1, 2, 3, 4, 5]:
        vals = []
        for k, im in enumerate(imgs):
            out = np.asarray(apply_degrade(im, transform, sev, seed=100 + k))
            vals.append(psnr(np.asarray(im), out))
        means.append(float(np.mean(vals)))
    # allow tiny non-monotonic jitter for random-angle blurs
    for prev, nxt in zip(means[:-1], means[1:], strict=False):
        assert nxt <= prev + 0.35, (transform, means)


def test_occlusion_and_partial_crop_retained_fraction_monotonic():
    cfg = default_cfg()
    occ = cfg["transforms"]["occlusion"]["area_fraction"]
    crop = cfg["transforms"]["partial_crop"]["keep_fraction"]
    assert all(a < b for a, b in zip(occ, occ[1:], strict=False))
    assert all(a > b for a, b in zip(crop, crop[1:], strict=False))
    img = synth_image(4)
    # larger occlusion changes more pixels
    diffs = []
    for sev in [1, 3, 5]:
        out = np.asarray(apply_degrade(img, "occlusion", sev, seed=7))
        diffs.append(float((np.abs(out.astype(float) - np.asarray(img).astype(float)) > 1).mean()))
    assert diffs[0] < diffs[1] < diffs[2]
