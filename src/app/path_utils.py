"""Shared single-segment identifier validation and path-containment helpers."""

from __future__ import annotations

from pathlib import Path
import re

from src.app.inference_service import ServiceError


def validate_single_segment_name(
    raw_name: str,
    *,
    pattern: re.Pattern[str],
    error_code: str,
    message_prefix: str,
) -> str:
    """Validate that ``raw_name`` is a clean single-segment name without traversal."""

    normalized = str(raw_name).strip()
    if (
        not normalized
        or ".." in normalized
        or "/" in normalized
        or "\\" in normalized
        or "\x00" in normalized
        or not pattern.match(normalized)
    ):
        raise ServiceError(
            status_code=400,
            error=error_code,
            message=f"{message_prefix}: {raw_name!r}.",
        )
    return normalized


def resolve_contained_file(
    root_dir: Path,
    filename: str,
    *,
    invalid_error_code: str,
    missing_error_code: str,
    invalid_message_prefix: str,
    outside_message: str,
    missing_message_template: str,
) -> Path:
    """Resolve ``filename`` inside ``root_dir`` and ensure it exists as a regular file."""

    root_resolved = root_dir.resolve()
    rel = str(filename).strip()
    if not rel or "\x00" in rel or "\\" in rel or Path(rel).is_absolute():
        raise ServiceError(
            status_code=400,
            error=invalid_error_code,
            message=f"{invalid_message_prefix}: {filename!r}.",
        )
    candidate = (root_resolved / rel).resolve()
    if candidate == root_resolved or not candidate.is_relative_to(root_resolved):
        raise ServiceError(
            status_code=400,
            error=invalid_error_code,
            message=outside_message,
        )
    if not candidate.is_file():
        raise ServiceError(
            status_code=404,
            error=missing_error_code,
            message=missing_message_template.format(name=rel),
        )
    return candidate
