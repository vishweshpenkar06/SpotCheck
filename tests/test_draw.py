import numpy as np

from spotcheck.detect.draw import draw_detections


def _frame(w=640, h=480):
    return np.full((h, w, 3), 40, dtype=np.uint8)


def _det(x=200, y=150, w=120, h=80, conf=0.87, **kw):
    return {"bbox": [x, y, w, h], "conf": conf, "label": "Leopard", **kw}


def test_draw_empty_and_telemetry():
    f = _frame()
    out = draw_detections(f, [], fps=12.4, timestamp="2027-01-01 10:00:00")
    assert out.shape == f.shape and out.dtype == np.uint8
    assert not np.array_equal(out, f)


def test_draw_single_box_changes_pixels():
    f = _frame()
    out = draw_detections(f, [_det()], numbered=True)
    assert out.shape == f.shape
    assert not np.array_equal(out, f)
    # border region around the box should contain non-background pixels
    assert (out[148:153, 198:322] != 40).any()


def test_draw_all_states_and_edge_cases():
    f = _frame(960, 540)
    dets = [
        _det(state="live"),
        _det(x=10, y=10, w=20, h=16, conf=0.9),  # tiny box
        _det(x=400, y=300, w=150, h=100, conf=0.2),  # low confidence
        _det(x=600, y=100, w=100, h=90, conf=0.9, held=0.4),
        _det(x=700, y=300, w=120, h=100, conf=0.8, state="match"),
        _det(x=50, y=300, w=120, h=100, conf=0.8, state="unknown"),
        _det(x=300, y=50, w=120, h=100, conf=0.8),  # 7th -> capped at 5
    ]
    out = draw_detections(f, dets, fps=15.0, timestamp="2027-01-01 10:00:00", max_boxes=5)
    assert out.shape == f.shape and out.dtype == np.uint8


def test_draw_does_not_mutate_input():
    f = _frame()
    f0 = f.copy()
    draw_detections(f, [_det()])
    assert np.array_equal(f, f0)
