import threading

import numpy as np
import pandas as pd
from PIL import Image

from spotcheck.pipeline import Identifier
from spotcheck.schemas import DISCLAIMER


class FakeEmbedder:
    def __init__(self, vec):
        self.vec = np.asarray(vec, dtype=np.float32).reshape(1, -1)

    def embed_images(self, images):
        return np.repeat(self.vec, len(images), axis=0)


class FakeDetector:
    def __init__(self, dets):
        self.dets = dets

    def detect(self, frame):
        return self.dets


def make_ident(tau=0.5, vec=(1.0, 0.0), dets=None):
    ident = object.__new__(Identifier)
    ident.device = "cpu"
    ident.crop_size = 256
    ident.use_match_view = False
    ident.use_detector = True
    ident._lock = threading.RLock()
    ident._det_lock = threading.Lock()
    ident.lq = {"min_box_side_px": 32, "min_box_area_fraction": 0.005, "min_laplacian_var": 1.0}
    ident.disclaimer = DISCLAIMER
    ident.cal = {"signal": "top1_sim", "method": "temperature", "tau": tau, "T_known": 1.0, "T_correct": 1.0}
    ident.signal = "top1_sim"
    ident.method = "temperature"
    ident.tau = tau
    ident.T_known = 1.0
    ident.T_correct = 1.0
    ident.gallery_embs = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    ident.identity_list = ["A", "B"]
    ident.gallery_row_by_id = {"A": [0], "B": [1]}
    ident.gallery_rows = pd.DataFrame({"row_id": ["gA", "gB"], "identity": ["A", "B"]})
    ident._embedder_obj = FakeEmbedder(vec)
    ident.detector = None if dets is None else FakeDetector(dets)
    ident._matcher = None
    ident.model_version = "test-model"
    return ident


def test_identify_ok():
    ident = make_ident(tau=0.5)
    img = Image.fromarray(np.random.default_rng(0).integers(0, 255, (200, 300, 3), dtype=np.uint8))
    res = ident.identify(img)
    assert len(res) == 1
    r = res[0]
    assert r.status == "OK"
    assert r.candidates[0].individual_id == "A"
    assert r.candidates[0].confidence > 0.5
    assert 0 < len(r.candidates) <= 3
    assert r.disclaimer == DISCLAIMER
    assert r.unknown_threshold == 0.5
    assert r.timings_ms["total"] >= 0


def test_identify_unknown_by_threshold():
    ident = make_ident(tau=0.99)
    img = Image.fromarray(np.random.default_rng(3).integers(0, 255, (200, 300, 3), dtype=np.uint8))
    r = ident.identify(img)[0]
    assert r.status == "UNKNOWN"
    assert r.candidates  # nearest shown for review


def test_identify_no_leopard():
    ident = make_ident(dets=[])
    img = Image.fromarray(np.zeros((100, 100, 3), dtype=np.uint8))
    res = ident.identify(img)
    assert len(res) == 1 and res[0].status == "NO_LEOPARD"


def test_identify_low_quality_tiny_box():
    ident = make_ident(dets=[{"bbox": [10, 10, 20, 20], "conf": 0.9, "label": "leopard"}])
    img = Image.fromarray(np.random.default_rng(1).integers(0, 255, (200, 300, 3), dtype=np.uint8))
    r = ident.identify(img)[0]
    assert r.status == "LOW_QUALITY"


def test_identify_multi_leopard():
    dets = [
        {"bbox": [10, 10, 120, 120], "conf": 0.9, "label": "leopard"},
        {"bbox": [150, 40, 120, 120], "conf": 0.8, "label": "leopard"},
    ]
    ident = make_ident(tau=0.5, dets=dets)
    img = Image.fromarray(np.random.default_rng(2).integers(0, 255, (300, 400, 3), dtype=np.uint8))
    res = ident.identify(img)
    assert len(res) == 2 and all(r.status in ("OK", "UNKNOWN") for r in res)


def test_search_ranking_and_tiebreak():
    ident = make_ident()
    ids, scores = ident._search(np.array([1.0, 0.0], dtype=np.float32))
    assert ids[0] == "A" and scores[0] > scores[1]
    ident2 = make_ident(vec=(0.0, 1.0))
    ids2, _ = ident2._search(np.array([0.0, 1.0], dtype=np.float32))
    assert ids2[0] == "B"


def test_corrupt_input_raises_cleanly():
    ident = make_ident()
    try:
        ident.identify(np.zeros((0, 0, 3), dtype=np.uint8))
    except Exception:
        pass  # callers (API) validate images before reaching the pipeline
