import base64
import io

import numpy as np
from PIL import Image

from spotcheck.explain.match_view import CAPTION, make_match_view, png_base64


def test_match_view_render_with_matches():
    q = Image.fromarray(np.random.default_rng(0).integers(0, 255, (200, 200, 3), dtype=np.uint8))
    g = Image.fromarray(np.random.default_rng(1).integers(0, 255, (160, 260, 3), dtype=np.uint8))
    matches = [((10, 20), (30, 40)), ((50, 60), (70, 80)), ((100, 110), (120, 130))]
    out = make_match_view(q, g, matches, label_gallery="Gallery: L-01 (0.82)")
    assert isinstance(out, Image.Image)
    w, h = out.size
    assert w > h
    # caption strip is dark
    arr = np.asarray(out)
    assert arr[-5:, :, :].mean() < 80
    # round-trip base64
    b = png_base64(out)
    im2 = Image.open(io.BytesIO(base64.b64decode(b)))
    assert im2.size == out.size


def test_match_view_without_matches():
    q = Image.new("RGB", (100, 100), (90, 90, 90))
    out = make_match_view(q, q, None)
    assert out.size[0] > out.size[1]
    assert CAPTION == "Supports expert review. Not proof of identity."
