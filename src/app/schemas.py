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


class UnavailableModelSchema(BaseModel):
    """Actionable explanation for a locked model omitted from a 3-model comparison."""

    model_config = ConfigDict(extra="forbid")

    model: ModelShortName
    display_name: str
    model_name: str
    reason: str


class ComparePredictResponse(BaseModel):
    """Response payload for sequential 3-model ``POST /api/predict`` (``model='all'``)."""

    model_config = ConfigDict(extra="forbid")

    model: Literal["all"] = "all"
    source: Literal["upload", "sample"]
    sample_id: str | None = None
    xai_method: Literal["none", "gradcam"]
    device: str
    results: list[PredictResponse]
    unavailable_models: list[UnavailableModelSchema]
    total_inference_latency_ms: float = Field(ge=0.0)
    total_xai_latency_ms: float = Field(ge=0.0)
    overall_peak_ram_mb: float = Field(ge=0.0)


class SampleItemSchema(BaseModel):
    """Metadata for a curated held-out test sample returned by ``GET /api/samples``."""

    model_config = ConfigDict(extra="forbid")

    id: str
    sample_id: str | None = None
    label: int = Field(ge=0, le=1)
    label_name: PredictedClass
    filename: str
    image_url: str
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    category: str | None = None
    predictions: dict[str, Any] = Field(default_factory=dict)


class SamplesResponse(BaseModel):
    """Response payload for ``GET /api/samples``."""

    model_config = ConfigDict(extra="forbid")

    generated_at: str | None = None
    count: int = Field(ge=0)
    samples: list[SampleItemSchema]


class ErrorResponse(BaseModel):
    """Structured error payload for 4xx/503 responses."""

    model_config = ConfigDict(extra="forbid")

    error: str
    message: str
    detail: Any | None = None
