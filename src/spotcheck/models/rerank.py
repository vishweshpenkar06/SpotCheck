"""M4 local-feature re-ranking: local matcher (kornia LightGlue/LoFTR if available, else SIFT) + rerank."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from .sift import SiftMatcher

_GL = None
_GL_KIND = None


def resolve_matcher(backend: str = "auto", device: str = "cuda") -> str:
    """Return the matcher backend that is actually usable in this environment."""
    global _GL, _GL_KIND
    if backend == "sift":
        return "sift"
    if _GL is not None:
        return _GL_KIND
    try:
        import kornia.feature as KF
        import torch

        dev = device if torch.cuda.is_available() else "cpu"
        # LightGlue with ALIKED or DISK local features; weights are downloaded on first use
        extractor = KF.DISK.from_pretrained("depth").to(dev).eval()
        matcher = KF.LightGlue("disk").to(dev).eval()
        _GL = {"extractor": extractor, "matcher": matcher, "device": dev}
        _GL_KIND = "kornia_lightglue_disk"
        return _GL_KIND
    except Exception:
        _GL_KIND = "sift"
        return _GL_KIND


class LocalMatcher:
    """Unified local matcher API: score in [0,1], optional keypoint matches for the match view."""

    def __init__(
        self, backend: str = "auto", nfeatures: int = 2000, max_dim: int = 512, device: str = "cuda"
    ):
        self.backend = resolve_matcher(backend, device)
        self.sift = SiftMatcher(nfeatures=nfeatures, ratio=0.75, ransac_reproj=4.0, max_dim=max_dim)
        self.max_dim = max_dim

    def _resize(self, rgb: np.ndarray) -> np.ndarray:
        h, w = rgb.shape[:2]
        s = self.max_dim / max(h, w)
        if s < 1.0:
            return cv2.resize(rgb, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        return rgb

    def match(self, q_rgb: np.ndarray, g_rgb: np.ndarray) -> dict[str, Any]:
        q_rgb = self._resize(np.asarray(q_rgb, dtype=np.uint8))
        g_rgb = self._resize(np.asarray(g_rgb, dtype=np.uint8))
        if self.backend == "kornia_lightglue_disk":
            try:
                return self._match_kornia(q_rgb, g_rgb)
            except Exception:
                pass
        return self._match_sift(q_rgb, g_rgb)

    def _match_sift(self, q_rgb: np.ndarray, g_rgb: np.ndarray) -> dict[str, Any]:
        pq, dq = self.sift.features(q_rgb)
        pg, dg = self.sift.features(g_rgb)
        if len(dq) < 4 or len(dg) < 4:
            return {"score": 0.0, "matches": []}
        try:
            mm = self.sift.bf.knnMatch(dq, dg, k=2)
        except cv2.error:
            return {"score": 0.0, "matches": []}
        good = [m for x in mm if len(x) == 2 for m, n in [x] if m.distance < self.sift.ratio * n.distance]
        if len(good) < 4:
            return {"score": 0.0, "matches": []}
        src = np.float32([pq[m.queryIdx] for m in good]).reshape(-1, 1, 2)
        dst = np.float32([pg[m.trainIdx] for m in good]).reshape(-1, 1, 2)
        try:
            H, mask = cv2.findHomography(src, dst, cv2.RANSAC, self.sift.ransac_reproj)
        except cv2.error:
            return {"score": 0.0, "matches": []}
        if mask is None:
            return {"score": 0.0, "matches": []}
        inl = mask.ravel().astype(bool)
        pairs = [
            (tuple(map(float, pq[m.queryIdx])), tuple(map(float, pg[m.trainIdx])))
            for m, ok in zip(good, inl, strict=False)
            if ok
        ]
        score = float(inl.sum() / max(1, min(len(pq), len(pg))))
        return {"score": score, "matches": pairs}

    def _match_kornia(self, q_rgb: np.ndarray, g_rgb: np.ndarray) -> dict[str, Any]:
        import torch

        ctx = _GL
        dev = ctx["device"]
        ext, mt = ctx["extractor"], ctx["matcher"]

        def feats(rgb):
            t = torch.from_numpy(rgb).permute(2, 0, 1).float().unsqueeze(0).to(dev) / 255.0
            with torch.no_grad():
                f = ext(t, 1024, pad_if_not_divisible=True)[0]
            return f.keypoints.to(dev), f.descriptors.to(dev)

        k1, d1 = feats(q_rgb)
        k2, d2 = feats(g_rgb)
        if len(k1) < 4 or len(k2) < 4:
            return {"score": 0.0, "matches": []}
        with torch.no_grad():
            inp = {
                "image0": {"keypoints": k1[None], "descriptors": d1[None]},
                "image1": {"keypoints": k2[None], "descriptors": d2[None]},
            }
            out = mt(inp)
        scores = out["scores"][0].detach().cpu().numpy()
        m = out["matches"][0].detach().cpu().numpy()
        keep = scores > 0.5
        m = m[keep]
        k1c, k2c = k1.detach().cpu().numpy(), k2.detach().cpu().numpy()
        pairs = [(tuple(map(float, k1c[i])), tuple(map(float, k2c[j]))) for i, j in m]
        score = float(len(pairs) / max(1, min(len(k1), len(k2))))
        return {"score": score, "matches": pairs}
