"""Identify pipeline: detect → crop → embed → gallery search → calibration/abstention → match view.

Status logic:
  no box -> NO_LEOPARD
  tiny / blurry box -> LOW_QUALITY
  p_known < tau -> UNKNOWN (with nearest gallery matches listed as non-identifications)
  else -> OK with top-3 candidates (score = cosine, confidence = calibrated p_correct)
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image

from .data import dataset as D
from .eval import calibration as cal
from .explain.match_view import make_match_view, png_base64
from .models.base import l2_normalize, load_embeddings
from .models.frozen import MODEL_SPECS, FrozenEmbedder
from .schemas import CAPTION, DISCLAIMER, Candidate, LeopardResult
from .utils.config import load_yaml
from .utils.logging import get_logger

log = get_logger("spotcheck.pipeline")
ROOT = Path(__file__).resolve().parents[2]


class TimmEmbedder:
    """Embedder for M3 checkpoints or frozen models using a timm backbone and fixed transform."""

    def __init__(
        self,
        model_key: str = "M1",
        checkpoint: str | Path | None = None,
        device: str | None = None,
        img_size: int = 224,
    ):
        import timm
        from torchvision import transforms as T

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.img_size = img_size
        self.model_key = model_key
        name = (
            "hf-hub:BVRA/MegaDescriptor-T-224"
            if model_key in ("M1", "M3")
            else MODEL_SPECS[model_key]["timm_name"]
        )
        self.model = timm.create_model(name, pretrained=True, num_classes=0).to(self.device).eval()
        if checkpoint:
            state = torch.load(checkpoint, map_location="cpu", weights_only=False)
            self.model.load_state_dict(state["backbone"], strict=True)
            self.model.to(self.device).eval()
        mean, std = (0.5, 0.5, 0.5) if model_key in ("M1", "M3") else MODEL_SPECS[model_key]["norm_mean"], (
            (0.5, 0.5, 0.5) if model_key in ("M1", "M3") else MODEL_SPECS[model_key]["norm_std"]
        )
        self.transform = T.Compose([T.Resize((img_size, img_size)), T.ToTensor(), T.Normalize(mean, std)])

    @torch.no_grad()
    def embed_images(self, images: list[Image.Image]) -> np.ndarray:
        if not images:
            return np.zeros((0, 1), dtype=np.float32)
        xs = torch.stack([self.transform(im.convert("RGB")) for im in images]).to(self.device)
        use_amp = self.device.startswith("cuda")
        with torch.autocast(device_type=self.device.split(":")[0], enabled=use_amp, dtype=torch.float16):
            f = self.model(xs)
        return l2_normalize(f.float().cpu().numpy())

    @property
    def dim(self) -> int:
        with torch.no_grad():
            return int(
                self.model(torch.zeros(1, 3, self.img_size, self.img_size, device=self.device)).shape[1]
            )


def _laplacian_var(gray_rgb: np.ndarray) -> float:
    g = cv2.cvtColor(gray_rgb, cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


class Identifier:
    def __init__(
        self,
        config_path: str | Path | None = None,
        calibration_path: str | Path | None = None,
        use_detector: bool | None = None,
        device: str | None = None,
        use_match_view: bool | None = None,
        detector_weights: str | Path | None = None,
    ):
        cfg_path = Path(config_path) if config_path else ROOT / "configs/pipeline.yaml"
        self.cfg_path = cfg_path
        self.cfg = load_yaml(cfg_path)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dataset = self.cfg.get("dataset", "D2")
        self.seed = int(self.cfg.get("seed", 42))
        self.embedder_key = self.cfg.get("embedder", "M1")
        self.checkpoint = self.cfg.get("checkpoint")
        self.crop_size = int(self.cfg.get("crop_size", 256))
        self.use_detector = bool(self.cfg.get("use_detector", True)) if use_detector is None else use_detector
        self.use_match_view = (
            bool(self.cfg.get("match_view", True)) if use_match_view is None else use_match_view
        )
        self._lock = threading.RLock()
        self._det_lock = threading.Lock()
        self.lq = self.cfg.get("low_quality", {})
        self.disclaimer = DISCLAIMER
        self._load_calibration(
            Path(calibration_path)
            if calibration_path
            else ROOT / self.cfg.get("calibration_json", "configs/calibration.json")
        )
        self._load_gallery()
        self._load_detector(detector_weights)
        self._matcher = None
        self.model_version = self._build_version()

    # ------------------------------------------------------------------ setup
    def _load_calibration(self, path: Path) -> None:
        import json

        if not path.exists():
            raise FileNotFoundError(f"calibration file not found: {path} (run scripts/calibrate.py first)")
        self.cal = json.loads(path.read_text())
        self.signal = self.cal.get("signal", "top1_sim")
        self.method = self.cal.get("method", "temperature")
        self.tau = float(self.cal["tau"])
        self.T_known = float(self.cal.get("T_known", 1.0))
        self.T_correct = float(self.cal.get("T_correct", 1.0))

    def _embedder(self):
        if self.embedder_key in ("M1", "M2"):
            return FrozenEmbedder(self.embedder_key, device=self.device)
        if self.embedder_key == "M3":
            return TimmEmbedder("M3", checkpoint=self.checkpoint, device=self.device)
        raise ValueError(f"unknown embedder {self.embedder_key}")

    def _load_gallery(self) -> None:
        ds = self.cfg.get("gallery_dataset", "D1")
        cache = ROOT / f"data/interim/embeddings/{self.embedder_key}_{ds}_crops{self.crop_size}.parquet"
        if self.embedder_key == "M3" and not cache.exists():
            import glob

            cks = sorted(
                glob.glob(str(ROOT / f"data/interim/embeddings/M3_*_{ds}_crops{self.crop_size}.parquet"))
            )
            if cks:
                cache = Path(cks[0])
        self._embedder_obj = self._embedder()
        from .data.splits import load_split

        df = pd.read_parquet(ROOT / "data/interim/leopards.parquet")
        df = df[df["source_dataset"] == ds].copy()
        sp = load_split(ds, self.seed, ROOT / "data/splits")
        df = df.merge(sp[["row_id", "split"]], on="row_id", how="left")
        self.gallery_rows = df[df["split"] == "train"].reset_index(drop=True)
        if cache.exists():
            row_ids, embs = load_embeddings(cache)
            order = {r: i for i, r in enumerate(row_ids)}
            if all(r in order for r in self.gallery_rows["row_id"]):
                embs = embs[[order[r] for r in self.gallery_rows["row_id"]]]
            else:
                embs = self._embedder_obj.embed_images(D.load_crops(self.gallery_rows, size=self.crop_size))
        else:
            embs = self._embedder_obj.embed_images(D.load_crops(self.gallery_rows, size=self.crop_size))
        self.gallery_embs = l2_normalize(embs)
        self.gallery_ids = self.gallery_rows["identity"].astype(str).to_numpy()
        self.gallery_row_by_id: dict[str, list[int]] = {}
        for i, ident in enumerate(self.gallery_ids):
            self.gallery_row_by_id.setdefault(ident, []).append(i)
        self.identity_list = sorted(self.gallery_row_by_id.keys())

    def _load_detector(self, weights: str | Path | None) -> None:
        self.detector = None
        if not self.use_detector:
            return
        from .detect.infer import Detector

        w = weights or self.cfg.get("detector_weights")
        try:
            self.detector = Detector(
                weights=w,
                conf=float(self.cfg.get("detector_conf", 0.25)),
                device=self.device if self.device.startswith("cuda") else "cpu",
            )
        except Exception as e:
            raise FileNotFoundError(f"detector unavailable: {e}") from e

    def _build_version(self) -> str:
        ck = ""
        if self.checkpoint:
            p = ROOT / str(self.checkpoint)
            if p.exists():
                import hashlib

                ck = "-" + hashlib.sha256(p.read_bytes()).hexdigest()[:8]
        return f"{self.embedder_key}{ck}-calib-{self.dataset}"

    # ------------------------------------------------------------------ calibration
    def _signal_value(self, cand_scores: list[float]) -> tuple[float, float]:
        """Return (raw signal for p_known, raw softmax at T for p_correct)."""
        s = np.asarray(cand_scores, dtype=float)
        top1 = float(s[0]) if len(s) else 0.0
        margin = float(s[0] - s[1]) if len(s) > 1 else top1
        if self.method == "isotonic":
            sig = {
                "top1_sim": top1,
                "margin": margin,
                "softmax_T": cal.max_softmax(cand_scores, self.T_known),
            }.get(self.signal, top1)
            p_known = float(np.interp(sig, self.cal["isotonic_known"]["x"], self.cal["isotonic_known"]["y"]))
            return sig, p_known
        return top1, cal.max_softmax(cand_scores, self.T_known)

    def _p_known(self, cand_scores: list[float]) -> float:
        _, p = self._signal_value(cand_scores)
        return p

    def _p_correct(self, cand_scores: list[float]) -> float:
        if self.method == "isotonic" and self.cal.get("isotonic_correct"):
            s = np.asarray(cand_scores, dtype=float)
            top1 = float(s[0]) if len(s) else 0.0
            margin = float(s[0] - s[1]) if len(s) > 1 else top1
            sig = {
                "top1_sim": top1,
                "margin": margin,
                "softmax_T": cal.max_softmax(cand_scores, self.T_known),
            }.get(self.signal, top1)
            return float(np.interp(sig, self.cal["isotonic_correct"]["x"], self.cal["isotonic_correct"]["y"]))
        return cal.max_softmax(cand_scores, self.T_correct)

    # ------------------------------------------------------------------ identify
    def _detect(self, image_rgb: np.ndarray) -> list[dict[str, Any]]:
        if self.detector is None:
            h, w = image_rgb.shape[:2]
            return [{"bbox": [0.0, 0.0, float(w), float(h)], "conf": 1.0, "label": "leopard"}]
        with self._det_lock:
            dets = self.detector.detect(image_rgb)
        return sorted(dets, key=lambda d: -d["conf"])[:5]

    def _search(self, emb: np.ndarray) -> tuple[list[str], list[float]]:
        sims = (self.gallery_embs @ emb.astype(np.float32)).astype(float)
        by_id: dict[str, float] = {}
        for ident in self.identity_list:
            idxs = self.gallery_row_by_id[ident]
            by_id[ident] = float(sims[idxs].max())
        cand = sorted(by_id.items(), key=lambda kv: (-kv[1], kv[0]))
        return [k for k, _ in cand], [v for _, v in cand]

    def _match_view_b64(
        self, query_rgb: np.ndarray, top_identity: str, top_score: float
    ) -> tuple[str | None, float]:
        t0 = time.perf_counter()
        try:
            from .models.rerank import LocalMatcher

            if self._matcher is None:
                self._matcher = LocalMatcher(backend=self.cfg.get("matcher_backend", "sift"))
            idxs = self.gallery_row_by_id[top_identity]
            # pick gallery row closest to query embedding if available is expensive; use first gallery row at 512 cache
            g_rows = self.gallery_rows.iloc[idxs]
            grow = g_rows.iloc[0]
            g_img = D.load_crop(grow, size=512)
            q_pil = Image.fromarray(query_rgb).resize((512, 512))
            res = self._matcher.match(np.asarray(q_pil), np.asarray(g_img))
            view = make_match_view(
                q_pil,
                g_img,
                res["matches"],
                label_query="Query",
                label_gallery=f"Gallery: {top_identity} ({top_score:.2f}) — {CAPTION}",
            )
            return png_base64(view), (time.perf_counter() - t0) * 1000.0
        except Exception as e:
            log.warning("match view failed: %s", e)
            return None, (time.perf_counter() - t0) * 1000.0

    def identify(self, image: Image.Image | np.ndarray | str | Path) -> list[LeopardResult]:
        t_all = time.perf_counter()
        if isinstance(image, (str, Path)):
            image = Image.open(image)
        if isinstance(image, Image.Image):
            image = np.asarray(image.convert("RGB"))
        image = np.asarray(image, dtype=np.uint8)
        H, W = image.shape[:2]
        timings: dict[str, float] = {}
        t0 = time.perf_counter()
        dets = self._detect(image)
        timings["detect"] = (time.perf_counter() - t0) * 1000.0
        if not dets:
            timings["total"] = (time.perf_counter() - t_all) * 1000.0
            return [
                LeopardResult(
                    status="NO_LEOPARD",
                    timings_ms=timings,
                    model_version=self.model_version,
                    disclaimer=self.disclaimer,
                    unknown_threshold=self.tau,
                    message="No leopard detected.",
                )
            ]

        results: list[LeopardResult] = []
        for det in dets:
            x, y, w, h = [float(v) for v in det["bbox"]]
            short = min(w, h)
            area_frac = (w * h) / max(1.0, float(W * H))
            mx, my = 0.1 * w, 0.1 * h
            x0, y0 = int(max(0, x - mx)), int(max(0, y - my))
            x1, y1 = int(min(W, x + w + mx)), int(min(H, y + h + my))
            crop = image[y0:y1, x0:x1]
            if crop.size == 0:
                results.append(
                    LeopardResult(
                        status="LOW_QUALITY",
                        crop_bbox=[x, y, w, h],
                        timings_ms=dict(timings),
                        model_version=self.model_version,
                        disclaimer=self.disclaimer,
                        message="Crop is empty.",
                    )
                )
                continue
            lap = _laplacian_var(crop)
            if (
                short < float(self.lq.get("min_box_side_px", 32))
                or area_frac < float(self.lq.get("min_box_area_fraction", 0.005))
                or lap < float(self.lq.get("min_laplacian_var", 1.0))
            ):
                results.append(
                    LeopardResult(
                        status="LOW_QUALITY",
                        crop_bbox=[x, y, w, h],
                        timings_ms=dict(timings),
                        model_version=self.model_version,
                        disclaimer=self.disclaimer,
                        unknown_threshold=self.tau,
                        message=f"Box too small/blurry (short={short:.0f}px, area={area_frac:.4f}, laplacian={lap:.1f}).",
                    )
                )
                continue
            # embed + search
            t1 = time.perf_counter()
            pil_crop = Image.fromarray(crop).resize(
                (self.crop_size, self.crop_size), Image.Resampling.BICUBIC
            )
            with self._lock:
                emb = self._embedder_obj.embed_images([pil_crop])[0]
            timings["embed"] = (time.perf_counter() - t1) * 1000.0
            t2 = time.perf_counter()
            cand_ids, cand_scores = self._search(emb)
            timings["search"] = (time.perf_counter() - t2) * 1000.0
            p_known = self._p_known(cand_scores)
            status = "OK" if p_known >= self.tau else "UNKNOWN"
            top3 = []
            for cid, cs in zip(cand_ids[:3], cand_scores[:3], strict=False):
                top3.append(
                    Candidate(
                        individual_id=cid,
                        score=round(float(cs), 4),
                        confidence=round(float(self._p_correct(cand_scores)), 4),
                    )
                )
            mv = None
            if self.use_match_view and cand_ids:
                mv, mv_ms = self._match_view_b64(crop, cand_ids[0], cand_scores[0])
                timings["explain"] = mv_ms
            tots = dict(timings)
            tots["total"] = (time.perf_counter() - t_all) * 1000.0
            results.append(
                LeopardResult(
                    status=status,
                    candidates=top3,
                    unknown_threshold=round(float(self.tau), 4),
                    crop_bbox=[round(x, 2), round(y, 2), round(w, 2), round(h, 2)],
                    viewpoint=None,
                    match_view_png_base64=mv,
                    timings_ms={k: round(v, 2) for k, v in tots.items()},
                    model_version=self.model_version,
                    disclaimer=self.disclaimer,
                    message=(
                        None
                        if status == "OK"
                        else "Not confident enough to identify — nearest gallery matches shown for review only."
                    ),
                )
            )
        return results
