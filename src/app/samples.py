"""Curated held-out test sample catalog loading and path-safe image resolution."""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any

from src.app.inference_service import ServiceError
from src.app.schemas import SampleItemSchema, SamplesResponse
from src.models import factory

_SAFE_SAMPLE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def validate_sample_id(sample_id: str) -> str:
    """Validate that ``sample_id`` is a clean single-segment identifier without traversal."""

    normalized = str(sample_id).strip()
    if (
        not normalized
        or ".." in normalized
        or "/" in normalized
        or "\\" in normalized
        or "\x00" in normalized
        or not _SAFE_SAMPLE_ID_RE.match(normalized)
    ):
        raise ServiceError(
            status_code=400,
            error="invalid_sample_id",
            message=f"Unsafe or invalid sample identifier: {sample_id!r}.",
        )
    return normalized


def _resolve_contained_path(samples_dir: Path, filename: str) -> Path:
    samples_root = samples_dir.resolve()
    rel = str(filename).strip()
    if not rel or "\x00" in rel or "\\" in rel or Path(rel).is_absolute():
        raise ServiceError(
            status_code=400,
            error="invalid_sample_path",
            message=f"Unsafe sample image filename: {filename!r}.",
        )
    candidate = (samples_root / rel).resolve()
    if candidate == samples_root or not candidate.is_relative_to(samples_root):
        raise ServiceError(
            status_code=400,
            error="invalid_sample_path",
            message="Sample image path resolves outside the curated samples directory.",
        )
    if not candidate.is_file():
        raise ServiceError(
            status_code=404,
            error="sample_image_missing",
            message=f"Curated sample image {rel!r} was not found on disk.",
        )
    return candidate


def _read_index_payload(samples_dir: Path) -> dict[str, Any] | None:
    index_path = samples_dir / "index.json"
    if not samples_dir.is_dir() or not index_path.is_file():
        return None
    try:
        payload = json.loads(index_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ServiceError(
            status_code=500,
            error="invalid_samples_index",
            message=f"Failed to parse curated samples index: {exc}",
        ) from exc
    if not isinstance(payload, dict):
        raise ServiceError(
            status_code=500,
            error="invalid_samples_index",
            message="Curated samples index must be a JSON object.",
        )
    return payload


def _parse_binary_label(entry: dict[str, Any]) -> tuple[int, str]:
    raw_label = entry.get("label", 0)
    if isinstance(raw_label, bool):
        raise ValueError("Boolean label is invalid.")
    label_int = int(raw_label)
    if label_int not in (0, 1):
        raise ValueError(f"Invalid binary label {label_int!r}.")

    expected_label_name = factory.CLASS_NAMES[label_int]
    raw_label_name = entry.get("label_name")
    if raw_label_name is None or raw_label_name == "":
        return label_int, expected_label_name
    if not isinstance(raw_label_name, str) or raw_label_name != expected_label_name:
        raise ValueError(
            f"Mismatched label_name {raw_label_name!r} for label {label_int}."
        )
    return label_int, raw_label_name


def _parse_positive_int(raw_value: Any, *, default: int, field_name: str) -> int:
    value = default if raw_value is None else raw_value
    if isinstance(value, bool):
        raise ValueError(f"Boolean {field_name} is invalid.")
    parsed = int(value)
    if parsed <= 0:
        raise ValueError(f"Non-positive {field_name}: {parsed}.")
    return parsed


def load_samples_catalog(samples_dir: Path) -> SamplesResponse:
    """Return curated sample metadata from ``samples_dir/index.json``, or empty list."""

    payload = _read_index_payload(samples_dir)
    if payload is None:
        return SamplesResponse(generated_at=None, count=0, samples=[])

    raw_generated_at = payload.get("generated_at")
    generated_at = raw_generated_at if isinstance(raw_generated_at, str) else None

    raw_samples = payload.get("samples", [])
    if not isinstance(raw_samples, list) or len(raw_samples) == 0:
        return SamplesResponse(
            generated_at=generated_at,
            count=0,
            samples=[],
        )

    items: list[SampleItemSchema] = []
    for entry in raw_samples:
        if not isinstance(entry, dict):
            continue
        raw_id = entry.get("id")
        raw_filename = entry.get("filename")
        if not isinstance(raw_id, str) or not isinstance(raw_filename, str):
            continue
        try:
            clean_id = validate_sample_id(raw_id)
            _resolve_contained_path(samples_dir, raw_filename)
            label_int, label_name = _parse_binary_label(entry)
            width = _parse_positive_int(
                entry.get("width"),
                default=factory.IMAGE_SIZE,
                field_name="width",
            )
            height = _parse_positive_int(
                entry.get("height"),
                default=factory.IMAGE_SIZE,
                field_name="height",
            )

            raw_predictions = entry.get("predictions")
            if raw_predictions is None:
                predictions: dict[str, Any] = {}
            elif isinstance(raw_predictions, dict):
                predictions = dict(raw_predictions)
            else:
                raise ValueError("Sample predictions field must be a mapping.")

            raw_sample_id = entry.get("sample_id")
            raw_category = entry.get("category")
            items.append(
                SampleItemSchema(
                    id=clean_id,
                    sample_id=raw_sample_id if isinstance(raw_sample_id, str) else None,
                    label=label_int,
                    label_name=label_name,  # type: ignore[arg-type]
                    filename=raw_filename,
                    image_url=f"/api/samples/{clean_id}/image",
                    width=width,
                    height=height,
                    category=raw_category if isinstance(raw_category, str) else None,
                    predictions=predictions,
                )
            )
        except (ServiceError, TypeError, ValueError):
            continue

    return SamplesResponse(
        generated_at=generated_at,
        count=len(items),
        samples=items,
    )


def resolve_sample_image_path(samples_dir: Path, sample_id: str) -> Path:
    """Look up ``sample_id`` in ``index.json`` and verify path containment before returning."""

    clean_id = validate_sample_id(sample_id)
    payload = _read_index_payload(samples_dir)
    if payload is None:
        raise ServiceError(
            status_code=404,
            error="sample_not_found",
            message=f"Curated sample {clean_id!r} was not found.",
        )

    raw_samples = payload.get("samples", [])
    if not isinstance(raw_samples, list):
        raise ServiceError(
            status_code=404,
            error="sample_not_found",
            message=f"Curated sample {clean_id!r} was not found.",
        )

    for entry in raw_samples:
        if isinstance(entry, dict) and entry.get("id") == clean_id:
            filename = entry.get("filename")
            if not isinstance(filename, str):
                raise ServiceError(
                    status_code=404,
                    error="sample_image_missing",
                    message=f"Curated sample {clean_id!r} has no filename.",
                )
            return _resolve_contained_path(samples_dir, filename)

    raise ServiceError(
        status_code=404,
        error="sample_not_found",
        message=f"Curated sample {clean_id!r} was not found.",
    )
