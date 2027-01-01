"""M0: classical local-feature baseline (SIFT + Lowe ratio test + RANSAC homography inliers)."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np


class SiftMatcher:
    def __init__(
        self, nfeatures: int = 2000, ratio: float = 0.75, ransac_reproj: float = 4.0, max_dim: int = 512
    ):
        self.sift = cv2.SIFT_create(nfeatures=nfeatures)
        self.ratio = ratio
        self.ransac_reproj = ransac_reproj
        self.max_dim = max_dim
        self.bf = cv2.BFMatcher(cv2.NORM_L2)

    def features(self, rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return keypoints (N,2) float32 and SIFT descriptors (N,128) float32."""
        if rgb.ndim == 3:
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        else:
            gray = rgb
        h, w = gray.shape[:2]
        scale = self.max_dim / max(h, w)
        if scale < 1.0:
            gray = cv2.resize(gray, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        kps, desc = self.sift.detectAndCompute(gray, None)
        if desc is None or len(kps) == 0:
            return np.zeros((0, 2), dtype=np.float32), np.zeros((0, 128), dtype=np.float32)
        pts = np.array([k.pt for k in kps], dtype=np.float32)
        return pts, desc.astype(np.float32)

    def score(self, fq: tuple[np.ndarray, np.ndarray], fg: tuple[np.ndarray, np.ndarray]) -> float:
        """Normalised RANSAC inlier score in [0, 1] (0 if too few matches)."""
        pq, dq = fq
        pg, dg = fg
        if len(dq) < 4 or len(dg) < 4:
            return 0.0
        try:
            matches = self.bf.knnMatch(dq, dg, k=2)
        except cv2.error:
            return 0.0
        good = [m for m, n in (mm for mm in matches if len(mm) == 2) if m.distance < self.ratio * n.distance]
        if len(good) < 4:
            return 0.0
        src = np.float32([pq[m.queryIdx] for m in good]).reshape(-1, 1, 2)
        dst = np.float32([pg[m.trainIdx] for m in good]).reshape(-1, 1, 2)
        try:
            H, mask = cv2.findHomography(src, dst, cv2.RANSAC, self.ransac_reproj)
        except cv2.error:
            return 0.0
        if mask is None:
            return 0.0
        inliers = int(mask.sum())
        return float(inliers / max(1, min(len(pq), len(pg))))


def sift_descriptor_scores(scores_by_identity: dict[str, float]) -> dict[str, Any]:
    """Not used directly; ranking helper kept for tests."""
    return dict(sorted(scores_by_identity.items(), key=lambda kv: (-kv[1], kv[0])))
