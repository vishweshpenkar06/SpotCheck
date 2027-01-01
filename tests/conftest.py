import io

import numpy as np
from PIL import Image


class FakeDetector:
    def __init__(self, dets=None):
        self.dets = (
            dets if dets is not None else [{"bbox": [50, 50, 90, 80], "conf": 0.9, "label": "leopard"}]
        )

    def detect(self, frame):
        return self.dets


class FakeIdentifier:
    def __init__(self, status="OK"):
        from spotcheck.schemas import Candidate, LeopardResult

        self.status = status
        self.detector = FakeDetector()
        self.model_version = "fake-v1"
        self.cal = {"tau": 0.5}
        self._Result = LeopardResult
        self._Candidate = Candidate

    def identify(self, image):
        if self.status == "OK":
            return [
                self._Result(
                    status="OK",
                    candidates=[
                        self._Candidate(individual_id="L-001", score=0.81, confidence=0.93),
                        self._Candidate(individual_id="L-002", score=0.6, confidence=0.4),
                    ],
                    unknown_threshold=0.5,
                    crop_bbox=[50, 50, 90, 80],
                    timings_ms={"total": 12.0},
                    model_version=self.model_version,
                )
            ]
        return [
            self._Result(
                status=self.status,
                unknown_threshold=0.5,
                timings_ms={"total": 5.0},
                model_version=self.model_version,
                message="nearest matches shown for review only",
            )
        ]


class FakeCapture:
    """Deterministic fake OpenCV capture for headless live-screen tests."""

    def __init__(self, value=None, fail=False):
        self.value = value
        self.fail = fail
        self.released = False
        self.i = 0

    def set(self, prop, val):
        return True

    def read(self):
        if self.fail:
            return False, None
        self.i += 1
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        frame[:, :, 1] = 80
        # moving bright square so annotated frames change over time
        x = 20 + (self.i * 7) % 200
        frame[80:160, x : x + 60] = (200, 200, 200)
        return True, frame

    def release(self):
        self.released = True


def png_bytes(size=(300, 220), color=(120, 130, 140)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


def make_app(tmp_path, status="OK", fail_capture=False, wait_s=2.0):
    from spotcheck.api import create_app
    from spotcheck.serve.live import LiveStreamManager

    ident = FakeIdentifier(status=status)
    captures = []

    def factory(value):
        c = FakeCapture(value, fail=fail_capture)
        captures.append(c)
        return c

    mgr = LiveStreamManager(
        identify_fn=ident.identify,
        detector=ident.detector,
        upload_dir=tmp_path / "uploads",
        out_dir=tmp_path / "outputs",
        capture_factory=factory,
        detect_budget_s=0.05,
        max_stream_seconds=60,
    )
    app = create_app(
        identifier=ident, manager=mgr, upload_dir=tmp_path / "uploads", out_dir=tmp_path / "outputs"
    )
    return app, ident, mgr, captures
