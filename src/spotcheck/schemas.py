"""Pydantic schemas for pipeline results and the REST API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

DISCLAIMER = "Research prototype. Assists expert review. Not for enforcement decisions."
CAPTION = "Supports expert review. Not proof of identity."
STATUSES = ["OK", "NO_LEOPARD", "UNKNOWN", "LOW_QUALITY"]


class Candidate(BaseModel):
    individual_id: str
    score: float
    confidence: float


class LeopardResult(BaseModel):
    status: Literal["OK", "NO_LEOPARD", "UNKNOWN", "LOW_QUALITY"]
    candidates: list[Candidate] = Field(default_factory=list, max_length=3)
    unknown_threshold: float | None = None
    crop_bbox: list[float] | None = None
    viewpoint: str | None = None
    match_view_png_base64: str | None = None
    timings_ms: dict[str, float] = Field(default_factory=dict)
    model_version: str = ""
    disclaimer: str = DISCLAIMER
    message: str | None = None


class IdentifyResponse(BaseModel):
    results: list[LeopardResult]
    model_version: str = ""
    disclaimer: str = DISCLAIMER


class HealthResponse(BaseModel):
    status: str = "ok"
    model_loaded: bool = True


class VersionResponse(BaseModel):
    model_version: str = ""
    config_hash: str = ""
    git_commit: str = ""
    calibration: dict[str, Any] = Field(default_factory=dict)
