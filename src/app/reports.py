"""Phase 3 benchmark & Phase 1 dataset audit loading with path-safe plot resolution."""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any

from pydantic import ValidationError

from src.app.inference_service import MODEL_DISPLAY_NAMES, ServiceError
from src.app.path_utils import resolve_contained_file, validate_single_segment_name
from src.app.schemas import (
    ClassBalanceAuditSchema,
    ComparisonTableRowSchema,
    CrossModelErrorAnalysisSchema,
    CrossModelUniqueErrorsSchema,
    DatasetAuditSchema,
    DatasetSplitAuditSchema,
    LeakageCheckAuditSchema,
    ModelBenchmarkMetricsSchema,
    ModelBenchmarkSchema,
    ModelErrorSummarySchema,
    ReportsResponse,
)
from src.models import factory

BENCHMARK_FILENAME = "test_benchmark_report.json"
DATA_AUDIT_FILENAME = "phase1_data_audit.json"
_SAFE_PLOT_FILENAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}\.png$")
_VALID_SHORT_NAMES = frozenset(MODEL_DISPLAY_NAMES.keys())

_MISSING_BENCHMARK_MESSAGE = (
    "Phase 3 held-out test evaluation has not been exported to "
    "artifacts/reports/test_benchmark_report.json yet. Run "
    "notebooks/05_evaluation_and_error_analysis.ipynb or python -m src.training.evaluate."
)


def _as_dict(mapping: dict[str, Any], key: str) -> dict[str, Any]:
    value = mapping.get(key)
    return value if isinstance(value, dict) else {}


def _read_json_mapping(path: Path, *, label: str) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ServiceError(
            status_code=500,
            error="invalid_report_json",
            message=f"Failed to parse {label} ({path.name}): {exc}",
        ) from exc
    if not isinstance(payload, dict):
        raise ServiceError(
            status_code=500,
            error="invalid_report_json",
            message=f"{label} ({path.name}) must contain a JSON object.",
        )
    return payload


def _validate_plot_filename(filename: str) -> str:
    return validate_single_segment_name(
        filename,
        pattern=_SAFE_PLOT_FILENAME_RE,
        error_code="invalid_report_plot",
        message_prefix="Unsafe or invalid report plot filename",
    )


def resolve_report_plot_path(reports_dir: Path, filename: str) -> Path:
    """Resolve a report PNG strictly inside ``reports_dir`` or raise ``ServiceError``."""

    clean_name = _validate_plot_filename(filename)
    return resolve_contained_file(
        reports_dir,
        clean_name,
        invalid_error_code="invalid_report_plot",
        missing_error_code="report_plot_not_found",
        invalid_message_prefix="Unsafe or invalid report plot filename",
        outside_message="Report plot path resolves outside the reports directory.",
        missing_message_template="Report plot {name!r} was not found.",
    )


def _resolve_optional_plot_url(reports_dir: Path, raw_filename: Any) -> tuple[str | None, str | None]:
    if not isinstance(raw_filename, str) or not raw_filename.strip():
        return None, None
    try:
        resolved = resolve_report_plot_path(reports_dir, raw_filename)
    except ServiceError:
        return None, None
    return resolved.name, f"/api/reports/plots/{resolved.name}"


def _int_map(raw: Any) -> dict[str, int]:
    if not isinstance(raw, dict):
        return {}
    return {str(key): int(val) for key, val in raw.items()}


def _parse_dataset_audit(payload: dict[str, Any]) -> DatasetAuditSchema:
    dataset = _as_dict(payload, "dataset")
    raw_info = _as_dict(payload, "raw")
    filtering = _as_dict(payload, "filtering")
    corrupted = _as_dict(filtering, "corrupted")
    invalid_mode = _as_dict(filtering, "invalid_mode")
    valid_info = _as_dict(filtering, "valid")
    dedup = _as_dict(payload, "deduplication")
    md5_info = _as_dict(dedup, "exact_md5")
    phash_info = _as_dict(dedup, "near_phash")
    class_balance = _as_dict(payload, "class_balance")
    raw_splits = _as_dict(payload, "splits")
    leakage = _as_dict(payload, "leakage_check")

    splits: dict[str, DatasetSplitAuditSchema] = {}
    for split_name in ("train", "val", "test"):
        entry = raw_splits.get(split_name)
        if not isinstance(entry, dict):
            continue
        splits[split_name] = DatasetSplitAuditSchema(
            count=int(entry.get("count", 0)),
            proportion=float(entry.get("proportions", entry.get("proportion", 0.0))),
            per_class=_int_map(entry.get("per_class")),
        )

    post_dedup_total = int(
        class_balance.get("post_dedup_total", phash_info.get("unique", 0))
    )

    return DatasetAuditSchema(
        generated_at=payload.get("generated_at")
        if isinstance(payload.get("generated_at"), str)
        else None,
        dataset_id=dataset.get("hf_dataset_id")
        if isinstance(dataset.get("hf_dataset_id"), str)
        else None,
        image_size=int(dataset["image_size"])
        if dataset.get("image_size") is not None
        else None,
        seed=int(dataset["seed"]) if dataset.get("seed") is not None else None,
        raw_total=int(raw_info.get("total", 0)),
        raw_per_class=_int_map(raw_info.get("per_class")),
        corrupted_count=int(corrupted.get("count", 0)),
        invalid_mode_count=int(invalid_mode.get("count", 0)),
        valid_total=int(valid_info.get("total", 0)),
        md5_duplicates_removed=int(md5_info.get("duplicates_removed", 0)),
        phash_duplicates_removed=int(phash_info.get("duplicates_removed", 0)),
        total_duplicates_removed=int(dedup.get("total_removed", 0)),
        post_dedup_total=post_dedup_total,
        class_balance=ClassBalanceAuditSchema(
            per_class=_int_map(class_balance.get("per_class")),
            proportions={
                str(k): float(v)
                for k, v in _as_dict(class_balance, "proportions").items()
            },
        ),
        splits=splits,
        leakage_check=LeakageCheckAuditSchema(
            exact_md5_cross_split=int(leakage.get("exact_md5_cross_split", 0)),
            near_phash_cross_split=int(leakage.get("near_phash_cross_split", 0)),
            passed=bool(leakage.get("passed", False)),
        ),
    )


def _parse_confusion_matrix(raw_cm: Any, *, short_name: str) -> list[list[int]]:
    if not isinstance(raw_cm, list) or len(raw_cm) != 2:
        raise ServiceError(
            status_code=500,
            error="invalid_report_json",
            message=f"Model {short_name!r} confusion_matrix must be a 2x2 nested list.",
        )
    parsed: list[list[int]] = []
    for row in raw_cm:
        if not isinstance(row, list) or len(row) != 2:
            raise ServiceError(
                status_code=500,
                error="invalid_report_json",
                message=f"Model {short_name!r} confusion_matrix must have 2 columns per row.",
            )
        norm_row: list[int] = []
        for cell in row:
            if isinstance(cell, bool):
                raise ServiceError(
                    status_code=500,
                    error="invalid_report_json",
                    message=f"Model {short_name!r} confusion_matrix cannot contain booleans.",
                )
            try:
                value = int(cell)
            except (TypeError, ValueError) as exc:
                raise ServiceError(
                    status_code=500,
                    error="invalid_report_json",
                    message=f"Model {short_name!r} confusion_matrix contains invalid value: {cell!r}.",
                ) from exc
            if value < 0:
                raise ServiceError(
                    status_code=500,
                    error="invalid_report_json",
                    message=f"Model {short_name!r} confusion_matrix cannot contain negative counts.",
                )
            norm_row.append(value)
        parsed.append(norm_row)
    return parsed


def _parse_model_benchmark(
    short_name: str,
    entry: dict[str, Any],
    reports_dir: Path,
) -> ModelBenchmarkSchema:
    metrics_raw = _as_dict(entry, "metrics")
    error_raw = _as_dict(entry, "error_analysis")
    cm_raw = metrics_raw.get("confusion_matrix")
    if cm_raw is None:
        confusion_matrix = [[0, 0], [0, 0]]
    else:
        confusion_matrix = _parse_confusion_matrix(cm_raw, short_name=short_name)

    plot_source = entry.get("confusion_matrix_plot")
    if plot_source is None:
        plot_source = f"confusion_matrix_{short_name}.png"
    plot_name, plot_url = _resolve_optional_plot_url(reports_dir, plot_source)

    spec_name = (
        factory.MODEL_SPECS[short_name].model_name
        if short_name in factory.MODEL_SPECS
        else ""
    )
    try:
        return ModelBenchmarkSchema(
            short_name=short_name,  # type: ignore[arg-type]
            display_name=MODEL_DISPLAY_NAMES.get(short_name, short_name),
            model_name=str(entry.get("model_name") or spec_name),
            image_size=int(entry.get("image_size", factory.IMAGE_SIZE)),
            checkpoint=entry.get("checkpoint")
            if isinstance(entry.get("checkpoint"), str)
            else None,
            best_val_roc_auc=float(entry["best_val_roc_auc"])
            if entry.get("best_val_roc_auc") is not None
            else None,
            best_epoch=int(entry["best_epoch"])
            if entry.get("best_epoch") is not None
            else None,
            metrics=ModelBenchmarkMetricsSchema(
                accuracy=float(metrics_raw.get("accuracy", 0.0)),
                precision=float(metrics_raw.get("precision", 0.0)),
                recall=float(metrics_raw.get("recall", 0.0)),
                f1=float(metrics_raw.get("f1", 0.0)),
                roc_auc=float(metrics_raw.get("roc_auc", 0.0)),
                confusion_matrix=confusion_matrix,
                threshold=float(metrics_raw.get("threshold", 0.5)),
                support=int(metrics_raw.get("support", 0)),
            ),
            confusion_matrix_plot=plot_name,
            confusion_matrix_url=plot_url,
            error_analysis=ModelErrorSummarySchema(
                false_positives_count=int(error_raw.get("false_positives_count", 0)),
                false_negatives_count=int(error_raw.get("false_negatives_count", 0)),
                total_errors=int(error_raw.get("total_errors", 0)),
                error_rate=float(error_raw.get("error_rate", 0.0)),
                high_confidence_fp=list(error_raw.get("high_confidence_fp") or []),
                high_confidence_fn=list(error_raw.get("high_confidence_fn") or []),
            ),
        )
    except (TypeError, ValueError, ValidationError) as exc:
        raise ServiceError(
            status_code=500,
            error="invalid_report_json",
            message=f"Malformed benchmark entry for model {short_name!r}: {exc}",
        ) from exc


def _parse_cross_model_errors(raw: Any) -> CrossModelErrorAnalysisSchema | None:
    if not isinstance(raw, dict):
        return None
    unique_raw = raw.get("model_unique_errors")
    unique_errors: dict[str, CrossModelUniqueErrorsSchema] = {}
    if isinstance(unique_raw, dict):
        for model_key, stats in unique_raw.items():
            if not isinstance(stats, dict):
                continue
            unique_errors[str(model_key)] = CrossModelUniqueErrorsSchema(
                count=int(stats.get("count", 0)),
                sample_ids=[str(sid) for sid in (stats.get("sample_ids") or [])],
            )
    return CrossModelErrorAnalysisSchema(
        models_compared=[str(name) for name in (raw.get("models_compared") or [])],
        shared_errors_count=int(raw.get("shared_errors_count", 0)),
        shared_error_sample_ids=[str(sid) for sid in (raw.get("shared_error_sample_ids") or [])],
        model_unique_errors=unique_errors,
    )


def load_reports_summary(reports_dir: Path) -> ReportsResponse:
    """Load Phase 3 benchmark report and Phase 1 dataset audit from ``reports_dir``."""

    audit_payload = (
        _read_json_mapping(reports_dir / DATA_AUDIT_FILENAME, label="Phase 1 data audit")
        if reports_dir.is_dir()
        else None
    )
    dataset_audit = _parse_dataset_audit(audit_payload) if audit_payload is not None else None

    benchmark_payload = (
        _read_json_mapping(reports_dir / BENCHMARK_FILENAME, label="Phase 3 benchmark report")
        if reports_dir.is_dir()
        else None
    )
    if benchmark_payload is None:
        return ReportsResponse(
            benchmark_available=False,
            status_message=_MISSING_BENCHMARK_MESSAGE,
            class_names=list(factory.CLASS_NAMES),
            dataset_audit=dataset_audit,
        )

    raw_models = benchmark_payload.get("models")
    models: dict[str, ModelBenchmarkSchema] = {}
    if isinstance(raw_models, dict):
        for short_name, entry in raw_models.items():
            if short_name in _VALID_SHORT_NAMES and isinstance(entry, dict):
                models[short_name] = _parse_model_benchmark(short_name, entry, reports_dir)

    raw_table = benchmark_payload.get("comparison_table")
    comparison_table: list[ComparisonTableRowSchema] = []
    if isinstance(raw_table, list):
        for row in raw_table:
            if not isinstance(row, dict):
                continue
            short_name = str(row.get("short_name", ""))
            if short_name not in _VALID_SHORT_NAMES:
                continue
            comparison_table.append(
                ComparisonTableRowSchema(
                    short_name=short_name,  # type: ignore[arg-type]
                    display_name=MODEL_DISPLAY_NAMES.get(short_name, short_name),
                    model_name=str(
                        row.get("model_name") or factory.MODEL_SPECS[short_name].model_name
                    ),
                    accuracy=float(row.get("accuracy", 0.0)),
                    precision=float(row.get("precision", 0.0)),
                    recall=float(row.get("recall", 0.0)),
                    f1=float(row.get("f1", 0.0)),
                    roc_auc=float(row.get("roc_auc", 0.0)),
                    false_positives=int(row.get("false_positives", 0)),
                    false_negatives=int(row.get("false_negatives", 0)),
                )
            )

    if not comparison_table and models:
        for short_name, model_entry in models.items():
            comparison_table.append(
                ComparisonTableRowSchema(
                    short_name=short_name,  # type: ignore[arg-type]
                    display_name=model_entry.display_name,
                    model_name=model_entry.model_name,
                    accuracy=model_entry.metrics.accuracy,
                    precision=model_entry.metrics.precision,
                    recall=model_entry.metrics.recall,
                    f1=model_entry.metrics.f1,
                    roc_auc=model_entry.metrics.roc_auc,
                    false_positives=model_entry.error_analysis.false_positives_count,
                    false_negatives=model_entry.error_analysis.false_negatives_count,
                )
            )
        comparison_table.sort(key=lambda row: (-row.roc_auc, row.short_name))

    raw_best = benchmark_payload.get("best_model_by_roc_auc")
    best_model = raw_best if raw_best in _VALID_SHORT_NAMES else None
    if best_model is None and comparison_table:
        best_model = comparison_table[0].short_name

    raw_classes = benchmark_payload.get("class_names")
    class_names = (
        [str(item) for item in raw_classes]
        if isinstance(raw_classes, list) and raw_classes
        else list(factory.CLASS_NAMES)
    )

    raw_generated_at = benchmark_payload.get("generated_at")
    raw_dataset_id = benchmark_payload.get("dataset_id")
    raw_split = benchmark_payload.get("split")
    raw_test_count = benchmark_payload.get("test_samples_count")

    return ReportsResponse(
        benchmark_available=len(models) > 0,
        status_message=None if models else _MISSING_BENCHMARK_MESSAGE,
        generated_at=raw_generated_at if isinstance(raw_generated_at, str) else None,
        dataset_id=raw_dataset_id if isinstance(raw_dataset_id, str) else None,
        split=raw_split if isinstance(raw_split, str) else None,
        test_samples_count=int(raw_test_count) if raw_test_count is not None else None,
        class_names=class_names,
        best_model_by_roc_auc=best_model,  # type: ignore[arg-type]
        models=models,
        comparison_table=comparison_table,
        cross_model_error_analysis=_parse_cross_model_errors(
            benchmark_payload.get("cross_model_error_analysis")
        ),
        dataset_audit=dataset_audit,
    )
