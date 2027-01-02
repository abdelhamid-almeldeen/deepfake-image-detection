"""Pydantic v2 request/response schemas for the local FastAPI deepfake detection service."""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from src.app.face_crop import FaceCropStatus, MultiFaceStatus

ModelShortName = Literal["efficientnetv2_m", "convnext_small", "swinv2_small"]
XAIMethod = Literal["none", "gradcam", "swin_attention"]
PredictedClass = Literal["real", "fake"]
EnsembleVerdict = Literal["real", "fake", "uncertain"]
EnsembleAgreement = Literal["unanimous", "split", "single_model"]
UncertaintyReason = Literal["ambiguous_probability", "model_disagreement"]
ReportMode = Literal["single", "compare", "multi_face"]
_POSITIVE_INT_KEY_RE = re.compile(r"^[1-9]\d*$")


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
    face_crop_applied: bool = False
    face_crop_status: FaceCropStatus = "disabled"
    face_crop_box: list[int] | None = None


class UnavailableModelSchema(BaseModel):
    """Actionable explanation for a locked model omitted from a 3-model comparison."""

    model_config = ConfigDict(extra="forbid")

    model: ModelShortName
    display_name: str
    model_name: str
    reason: str


class EnsembleVerdictSchema(BaseModel):
    """Unified cross-backbone verdict aggregated from one or more per-model predictions."""

    model_config = ConfigDict(extra="forbid")

    verdict: EnsembleVerdict
    probabilities: dict[PredictedClass, float]
    confidence: float = Field(ge=0.0, le=1.0)
    strategy: Literal["mean_probability"] = "mean_probability"
    models_evaluated: int = Field(ge=1)
    votes: dict[PredictedClass, int]
    agreement: EnsembleAgreement
    uncertainty_reason: UncertaintyReason | None = None
    rationale: str


class ComparePredictResponse(BaseModel):
    """Response payload for sequential 3-model ``POST /api/predict`` (``model='all'``)."""

    model_config = ConfigDict(extra="forbid")

    model: Literal["all"] = "all"
    source: Literal["upload", "sample"]
    sample_id: str | None = None
    xai_method: Literal["none", "gradcam"]
    device: str
    ensemble: EnsembleVerdictSchema
    results: list[PredictResponse]
    unavailable_models: list[UnavailableModelSchema]
    total_inference_latency_ms: float = Field(ge=0.0)
    total_xai_latency_ms: float = Field(ge=0.0)
    overall_peak_ram_mb: float = Field(ge=0.0)
    face_crop_applied: bool = False
    face_crop_status: FaceCropStatus = "disabled"
    face_crop_box: list[int] | None = None


class FaceAnalysisSchema(BaseModel):
    """Per-face detection box, backbone predictions, and unified ensemble verdict."""

    model_config = ConfigDict(extra="forbid")

    face_index: int = Field(ge=1)
    box: list[int] = Field(min_length=4, max_length=4)
    raw_box: list[int] = Field(min_length=4, max_length=4)
    detection_score: float = Field(ge=0.0, le=1.0)
    results: list[PredictResponse]
    ensemble: EnsembleVerdictSchema


class MultiFaceOverallVerdictSchema(BaseModel):
    """Whole-image roll-up verdict aggregated across all evaluated faces."""

    model_config = ConfigDict(extra="forbid")

    verdict: EnsembleVerdict
    manipulated_face_indices: list[int]
    uncertain_face_indices: list[int]
    real_face_indices: list[int]
    rationale: str


class MultiFacePredictResponse(BaseModel):
    """Response payload for ``POST /api/predict/faces``."""

    model_config = ConfigDict(extra="forbid")

    model: Literal["all"] | ModelShortName
    source: Literal["upload", "sample"]
    sample_id: str | None = None
    device: str
    image_width: int = Field(ge=0)
    image_height: int = Field(ge=0)
    oriented_preview_base64: str | None = None
    face_detection_status: MultiFaceStatus
    min_face_size_px: int = Field(ge=1)
    faces_detected_total: int = Field(ge=0)
    faces_evaluated: int = Field(ge=0)
    skipped_tiny_faces: int = Field(ge=0)
    overall_verdict: MultiFaceOverallVerdictSchema | None = None
    faces: list[FaceAnalysisSchema]
    unavailable_models: list[UnavailableModelSchema]
    total_inference_latency_ms: float = Field(ge=0.0)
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


class ModelBenchmarkMetricsSchema(BaseModel):
    """Held-out test classification metrics and 2x2 confusion matrix."""

    model_config = ConfigDict(extra="forbid")

    accuracy: float = Field(ge=0.0, le=1.0)
    precision: float = Field(ge=0.0, le=1.0)
    recall: float = Field(ge=0.0, le=1.0)
    f1: float = Field(ge=0.0, le=1.0)
    roc_auc: float = Field(ge=0.0, le=1.0)
    confusion_matrix: list[list[int]]
    threshold: float = 0.5
    support: int = Field(ge=0)

    @field_validator("confusion_matrix")
    @classmethod
    def validate_confusion_matrix(cls, value: list[list[int]]) -> list[list[int]]:
        """Enforce exact 2x2 non-negative integer confusion matrix shape."""

        if len(value) != 2 or any(len(row) != 2 for row in value):
            raise ValueError("confusion_matrix must have exact 2x2 shape.")
        normalized: list[list[int]] = []
        for row in value:
            norm_row: list[int] = []
            for cell in row:
                if isinstance(cell, bool) or int(cell) < 0:
                    raise ValueError(
                        "confusion_matrix entries must be non-negative integers."
                    )
                norm_row.append(int(cell))
            normalized.append(norm_row)
        return normalized


class ModelErrorSummarySchema(BaseModel):
    """Per-model FP/FN breakdown and top high-confidence errors."""

    model_config = ConfigDict(extra="forbid")

    false_positives_count: int = Field(ge=0)
    false_negatives_count: int = Field(ge=0)
    total_errors: int = Field(ge=0)
    error_rate: float = Field(ge=0.0, le=1.0)
    high_confidence_fp: list[dict[str, Any]] = Field(default_factory=list)
    high_confidence_fn: list[dict[str, Any]] = Field(default_factory=list)


class ModelBenchmarkSchema(BaseModel):
    """Per-architecture Phase 3 held-out evaluation report."""

    model_config = ConfigDict(extra="forbid")

    short_name: ModelShortName
    display_name: str
    model_name: str
    image_size: int = 256
    checkpoint: str | None = None
    best_val_roc_auc: float | None = None
    best_epoch: int | None = None
    metrics: ModelBenchmarkMetricsSchema
    confusion_matrix_plot: str | None = None
    confusion_matrix_url: str | None = None
    error_analysis: ModelErrorSummarySchema


class ComparisonTableRowSchema(BaseModel):
    """Sortable row for cross-architecture held-out comparison."""

    model_config = ConfigDict(extra="forbid")

    short_name: ModelShortName
    display_name: str
    model_name: str
    accuracy: float = Field(ge=0.0, le=1.0)
    precision: float = Field(ge=0.0, le=1.0)
    recall: float = Field(ge=0.0, le=1.0)
    f1: float = Field(ge=0.0, le=1.0)
    roc_auc: float = Field(ge=0.0, le=1.0)
    false_positives: int = Field(ge=0)
    false_negatives: int = Field(ge=0)


class CrossModelUniqueErrorsSchema(BaseModel):
    """Unique misclassification summary for a single model."""

    model_config = ConfigDict(extra="forbid")

    count: int = Field(ge=0)
    sample_ids: list[str] = Field(default_factory=list)


class CrossModelErrorAnalysisSchema(BaseModel):
    """Cross-model error overlap and unique failure breakdown."""

    model_config = ConfigDict(extra="forbid")

    models_compared: list[str] = Field(default_factory=list)
    shared_errors_count: int = Field(ge=0)
    shared_error_sample_ids: list[str] = Field(default_factory=list)
    model_unique_errors: dict[str, CrossModelUniqueErrorsSchema] = Field(default_factory=dict)


class DatasetSplitAuditSchema(BaseModel):
    """Partition counts and class balance for a single dataset split."""

    model_config = ConfigDict(extra="forbid")

    count: int = Field(ge=0)
    proportion: float = Field(ge=0.0, le=1.0)
    per_class: dict[str, int] = Field(default_factory=dict)


class ClassBalanceAuditSchema(BaseModel):
    """Post-deduplication class counts and proportions."""

    model_config = ConfigDict(extra="forbid")

    per_class: dict[str, int] = Field(default_factory=dict)
    proportions: dict[str, float] = Field(default_factory=dict)


class LeakageCheckAuditSchema(BaseModel):
    """Cross-split duplicate leakage verification summary."""

    model_config = ConfigDict(extra="forbid")

    exact_md5_cross_split: int = Field(ge=0)
    near_phash_cross_split: int = Field(ge=0)
    passed: bool


class DatasetAuditSchema(BaseModel):
    """Phase 1 dataset integrity, deduplication, split, and leakage audit summary."""

    model_config = ConfigDict(extra="forbid")

    generated_at: str | None = None
    dataset_id: str | None = None
    image_size: int | None = None
    seed: int | None = None
    raw_total: int = Field(ge=0)
    raw_per_class: dict[str, int] = Field(default_factory=dict)
    corrupted_count: int = Field(ge=0)
    invalid_mode_count: int = Field(ge=0)
    valid_total: int = Field(ge=0)
    md5_duplicates_removed: int = Field(ge=0)
    phash_duplicates_removed: int = Field(ge=0)
    total_duplicates_removed: int = Field(ge=0)
    post_dedup_total: int = Field(ge=0)
    class_balance: ClassBalanceAuditSchema
    splits: dict[str, DatasetSplitAuditSchema] = Field(default_factory=dict)
    leakage_check: LeakageCheckAuditSchema


class ReportsResponse(BaseModel):
    """Combined Phase 3 benchmark and Phase 1 dataset audit payload for ``GET /api/reports``."""

    model_config = ConfigDict(extra="forbid")

    benchmark_available: bool
    status_message: str | None = None
    generated_at: str | None = None
    dataset_id: str | None = None
    split: str | None = None
    test_samples_count: int | None = None
    class_names: list[str] = Field(default_factory=lambda: ["real", "fake"])
    best_model_by_roc_auc: ModelShortName | None = None
    models: dict[str, ModelBenchmarkSchema] = Field(default_factory=dict)
    comparison_table: list[ComparisonTableRowSchema] = Field(default_factory=list)
    cross_model_error_analysis: CrossModelErrorAnalysisSchema | None = None
    dataset_audit: DatasetAuditSchema | None = None


class ForensicPdfReportRequest(BaseModel):
    """Structured analysis payload submitted to ``POST /api/report/pdf``."""

    model_config = ConfigDict(extra="forbid")

    mode: ReportMode
    generated_at: str | None = None
    single_result: PredictResponse | None = None
    compare_result: ComparePredictResponse | None = None
    multi_face_result: MultiFacePredictResponse | None = None
    face_xai_results: dict[str, PredictResponse | ComparePredictResponse] = Field(
        default_factory=dict
    )

    @model_validator(mode="after")
    def validate_mode_payload_pairing(self) -> ForensicPdfReportRequest:
        expected_field = {
            "single": "single_result",
            "compare": "compare_result",
            "multi_face": "multi_face_result",
        }[self.mode]
        present_fields = [
            name
            for name in ("single_result", "compare_result", "multi_face_result")
            if getattr(self, name) is not None
        ]
        if present_fields != [expected_field]:
            raise ValueError(
                f"Mode {self.mode!r} requires only {expected_field!r}; "
                f"got non-null fields {present_fields!r}."
            )
        for key in self.face_xai_results:
            if not _POSITIVE_INT_KEY_RE.fullmatch(key):
                raise ValueError(
                    f"face_xai_results keys must be positive 1-indexed integer strings; "
                    f"got {key!r}."
                )
        return self


class ErrorResponse(BaseModel):
    """Structured error payload for 4xx/503 responses."""

    model_config = ConfigDict(extra="forbid")

    error: str
    message: str
    detail: Any | None = None
