"""Pydantic v2 request/response schemas for the local FastAPI deepfake detection service."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

ModelShortName = Literal["efficientnetv2_m", "convnext_small", "swinv2_small"]
XAIMethod = Literal["none", "gradcam", "swin_attention"]
PredictedClass = Literal["real", "fake"]


class ModelStatusSchema(BaseModel):
    """Availability and XAI capability summary for a single locked backbone."""

    model_config = ConfigDict(extra="forbid")

    short_name: ModelShortName
    display_name: str
    model_name: str
    checkpoint_available: bool
    supports_gradcam: bool = True
    supports_swin_attention: bool


class HealthResponse(BaseModel):
    """Response payload for ``GET /api/health``."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["ok"]
    ready: bool
    device: str
    cached_model: ModelShortName | None
    ram_mb: float
    image_size: int
    models: list[ModelStatusSchema]


class PredictResponse(BaseModel):
    """Response payload for single-model ``POST /api/predict``."""

    model_config = ConfigDict(extra="forbid")

    model: ModelShortName
    model_name: str
    predicted_class: PredictedClass
    probabilities: dict[PredictedClass, float]
    confidence: float = Field(ge=0.0, le=1.0)
    xai_method: XAIMethod
    inference_latency_ms: float = Field(ge=0.0)
    xai_latency_ms: float = Field(ge=0.0)
    peak_ram_mb: float = Field(ge=0.0)
    device: str
    original_base64: str | None = None
    heatmap_base64: str | None = None
    overlay_base64: str | None = None


class ErrorResponse(BaseModel):
    """Structured error payload for 4xx/503 responses."""

    model_config = ConfigDict(extra="forbid")

    error: str
    message: str
    detail: Any | None = None
