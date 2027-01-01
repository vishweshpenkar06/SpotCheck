#!/usr/bin/env python3
"""Gradio upload demo: image or preset degradation → detection overlay, top-3, UNKNOWN, match view."""

from __future__ import annotations

import base64
import io
import sys
from pathlib import Path

import gradio as gr
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from spotcheck.degrade import TRANSFORMS, apply_degrade  # noqa: E402
from spotcheck.detect.draw import draw_detections  # noqa: E402
from spotcheck.schemas import DISCLAIMER  # noqa: E402

_IDENT = None
_ERR = None


def get_ident():
    global _IDENT, _ERR
    if _IDENT is None:
        try:
            from spotcheck.pipeline import Identifier

            _IDENT = Identifier()
        except Exception as e:
            _ERR = str(e)
            raise
    return _IDENT


def _overlay(image: Image.Image, results: list) -> Image.Image:
    arr = np.asarray(image.convert("RGB"))
    dets = []
    for r in results:
        if r.crop_bbox is None:
            continue
        top = r.candidates[0].confidence if r.candidates else 0.0
        dets.append(
            {
                "bbox": r.crop_bbox,
                "conf": top if r.status == "OK" else 0.5,
                "label": "Leopard",
                "state": "match" if r.status == "OK" else ("unknown" if r.status == "UNKNOWN" else "live"),
            }
        )
    return Image.fromarray(draw_detections(arr, dets, style="live"))


def run(image: Image.Image | None, preset: str, severity: int):
    if image is None:
        return "Upload an image first.", None, None, {}
    try:
        ident = get_ident()
    except Exception as e:
        return f"Pipeline unavailable: {e}", None, None, {}
    img = image.convert("RGB")
    if preset and preset != "none":
        img = apply_degrade(img, preset, int(severity), seed=0)
    results = ident.identify(img)
    primary = results[0] if results else None
    overlay = _overlay(img, results)
    match_img = None
    if primary and primary.match_view_png_base64:
        match_img = Image.open(io.BytesIO(base64.b64decode(primary.match_view_png_base64))).convert("RGB")
    if primary is None:
        summary = "No result"
    elif primary.status == "NO_LEOPARD":
        summary = "### NO_LEOPARD\nNo leopard was detected in this image."
    elif primary.status == "LOW_QUALITY":
        summary = f"### LOW_QUALITY\n{primary.message or ''}"
    elif primary.status == "UNKNOWN":
        lines = ["### ⚠ UNKNOWN — no confident match", "Nearest gallery matches (not an identification):"]
        for i, c in enumerate(primary.candidates, 1):
            lines.append(f"{i}. **{c.individual_id}** — confidence {c.confidence:.1%} (score {c.score:.3f})")
        summary = "\n".join(lines)
    else:
        lines = [
            "### ✓ MATCH CANDIDATE (top-3)",
            "| Rank | Individual | Calibrated confidence | Score |",
            "|---|---|---|---|",
        ]
        for i, c in enumerate(primary.candidates, 1):
            lines.append(f"| {i} | {c.individual_id} | {c.confidence:.1%} | {c.score:.3f} |")
        summary = "\n".join(lines)
    if primary is not None:
        summary += f"\n\n_threshold τ = {primary.unknown_threshold}, timings(ms) = {primary.timings_ms}_"
        summary += f"\n\n**{DISCLAIMER}**"
    data = primary.model_dump() if primary is not None else {}
    data.pop("match_view_png_base64", None)
    data["all_results"] = len(results)
    return summary, overlay, match_img, data


def build():
    with gr.Blocks(title="SpotCheck — leopard re-ID prototype") as demo:
        gr.Markdown(
            f"# SpotCheck — leopard re-identification (research prototype)\n"
            f"**{DISCLAIMER}**\n\n"
            "Upload an image (or pick a CCTV-like degradation preset). Detection boxes are drawn on the image; "
            "top-3 candidates show calibrated confidence, or **UNKNOWN** when evidence is not strong enough. "
            "The match view *supports expert review and is not proof of identity*.\n\n"
            "Contamination note: D1 (LeopardID2022) results for MegaDescriptor-based models are in-domain (pretraining-contaminated); "
            "D2 (LeopardID102) is the clean benchmark. No Mumbai/CCTV data was used for identity evaluation."
        )
        with gr.Row():
            with gr.Column():
                inp = gr.Image(type="pil", label="Input image")
                preset = gr.Dropdown(
                    choices=["none"] + TRANSFORMS,
                    value="none",
                    label="CCTV degradation preset (applied live to the input)",
                )
                sev = gr.Slider(1, 5, value=3, step=1, label="Severity")
                btn = gr.Button("Identify", variant="primary")
            with gr.Column():
                summary = gr.Markdown(label="Result")
                overlay = gr.Image(type="pil", label="Detection overlay (hitboxes)")
                match = gr.Image(
                    type="pil", label="Match view — Supports expert review. Not proof of identity."
                )
                raw = gr.JSON(label="Raw result (without base64 image)")
        btn.click(run, inputs=[inp, preset, sev], outputs=[summary, overlay, match, raw])
    return demo


if __name__ == "__main__":
    build().launch(server_name="127.0.0.1", server_port=7860, show_error=True)
