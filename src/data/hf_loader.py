"""Hugging Face dataset ingestion with explicit, name-based label verification.

The Hugging Face ``datasets`` package is imported lazily so offline/local runs and
the test-suite stay fully decoupled from the network. Any object exposing the
``datasets.Dataset`` surface (``features``, ``__len__``, integer ``__getitem__``)
can be injected instead, which is how the offline tests exercise this module.
"""

from __future__ import annotations

import hashlib
import io
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

from .dedup import HASH_SIZE, compute_phash

IMAGE_COLUMN = "image"
LABEL_COLUMN = "label"
IMAGE_SIZE = 256

# Explicit allow-list of photographic modes that can be converted to RGB safely.
# Deliberately excludes synthetic/invalid modes such as "1" (bilevel), "I"
# (32-bit signed integer), "I;16*" (16-bit integer) and "F" (32-bit float).
VALID_IMAGE_MODES = frozenset(
    {
        "RGB",
        "RGBA",
        "RGBX",
        "L",
        "LA",
        "P",
        "PA",
        "CMYK",
        "YCbCr",
        "LAB",
        "HSV",
    }
)

SAMPLE_DETAIL_LIMIT = 50


# --------------------------------------------------------------------------- #
# Label verification
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class LabelResolution:
    """Canonical mapping resolved from a split's class-name metadata."""

    mapping: dict[str, int]
    source_index_to_label: dict[int, int]
    index_to_name: dict[int, str]
    source_names: list[str]


def _extract_label_names(features: Any, label_column: str) -> list[str]:
    if features is None:
        raise ValueError("Dataset features metadata is required to verify class names.")

    feature = None
    if isinstance(features, Mapping):
        feature = features.get(label_column)
    else:
        try:
            feature = features[label_column]
        except (KeyError, TypeError, IndexError):
            feature = None

    if feature is None:
        raise ValueError(f"Dataset has no '{label_column}' feature to verify class names against.")

    names = getattr(feature, "names", None)
    if names is None and isinstance(feature, Mapping):
        names = feature.get("names")
    if names is None and isinstance(feature, (list, tuple)):
        names = feature

    if not names:
        raise ValueError(
            f"Dataset feature '{label_column}' exposes no class names; cannot safely map real/fake."
        )
    return [str(name) for name in names]


def resolve_label_mapping(
    features: Any,
    canonical_class_names: Sequence[str],
    *,
    label_column: str = LABEL_COLUMN,
) -> LabelResolution:
    """Map source label indices to canonical indices by class *name*.

    Names are compared case-insensitively. Every canonical class must be present
    and no unexpected class may appear; otherwise a ``ValueError`` is raised so a
    dataset whose integer order is inverted can never silently swap real/fake.
    """

    canonical: dict[str, int] = {}
    for index, name in enumerate(canonical_class_names):
        normalized = str(name).strip().lower()
        if not normalized:
            raise ValueError("Canonical class names must be non-empty strings.")
        if normalized in canonical:
            raise ValueError(f"Duplicate canonical class name: {name!r}")
        canonical[normalized] = index

    source_names = _extract_label_names(features, label_column)
    source_index_to_label: dict[int, int] = {}
    seen_normalized: dict[str, int] = {}

    for source_index, name in enumerate(source_names):
        normalized = name.strip().lower()
        if not normalized:
            raise ValueError(f"Dataset class name at index {source_index} is empty.")
        if normalized in seen_normalized:
            raise ValueError(
                f"Dataset exposes duplicate class name {name!r} at indices "
                f"{seen_normalized[normalized]} and {source_index}."
            )
        seen_normalized[normalized] = source_index

        if normalized not in canonical:
            raise ValueError(
                f"Unexpected dataset class name {name!r}; expected exactly {sorted(canonical)} "
                "(case-insensitive). Refusing to guess real/fake ordering."
            )
        source_index_to_label[source_index] = canonical[normalized]

    missing = sorted(set(canonical) - set(seen_normalized))
    if missing:
        raise ValueError(
            f"Dataset is missing required class name(s) {missing}; "
            f"expected exactly {sorted(canonical)} (case-insensitive)."
        )

    index_to_name = {index: name for name, index in canonical.items()}
    return LabelResolution(
        mapping=canonical,
        source_index_to_label=source_index_to_label,
        index_to_name=index_to_name,
        source_names=source_names,
    )


# --------------------------------------------------------------------------- #
# Image decoding / standardization
# --------------------------------------------------------------------------- #
def standardize_image(image: Image.Image, image_size: int = IMAGE_SIZE) -> Image.Image:
    """Convert a valid image to RGB and resize it to ``image_size`` square.

    Native ``256x256`` RGB images (the overwhelming majority of this dataset)
    skip both conversions entirely.
    """

    if image_size <= 0:
        raise ValueError("image_size must be a positive integer")
    standardized = image if image.mode == "RGB" else image.convert("RGB")
    if standardized.size != (image_size, image_size):
        standardized = standardized.resize(
            (image_size, image_size), Image.Resampling.LANCZOS
        )
    return standardized


def _png_bytes(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def decode_image(payload: Any) -> tuple[bytes | None, Image.Image | None, str | None]:
    """Safely decode a Hugging Face image payload.

    Returns ``(raw_bytes, image, error)``. ``raw_bytes`` is the exact byte payload
    used for MD5 hashing; ``error`` is a short human-readable reason when the
    payload cannot be decoded (e.g. truncated/corrupted bytes).
    """

    raw_bytes: bytes | None = None

    if isinstance(payload, Mapping):
        data = payload.get("bytes")
        path = payload.get("path")
        if data:
            raw_bytes = bytes(data)
        elif path:
            try:
                raw_bytes = Path(str(path)).read_bytes()
            except OSError as exc:
                return None, None, f"unreadable image path: {type(exc).__name__}: {exc}"
        else:
            return None, None, "image payload has neither bytes nor path"
    elif isinstance(payload, (bytes, bytearray, memoryview)):
        raw_bytes = bytes(payload)
    elif isinstance(payload, Image.Image):
        try:
            payload.load()
        except Exception as exc:
            return None, None, f"{type(exc).__name__}: {exc}"
        # Canonical bytes are produced only after mode validation (and from the
        # standardized RGB image), since PNG cannot encode CMYK/YCbCr/LAB/HSV/F.
        return None, payload, None
    else:
        return None, None, f"unsupported image payload type: {type(payload).__name__}"

    try:
        image = Image.open(io.BytesIO(raw_bytes))
        image.load()  # force a full decode so truncated files fail here
    except Exception as exc:
        reason = f"{type(exc).__name__}: {exc}".strip()
        return raw_bytes, None, reason[:200]
    return raw_bytes, image, None


# --------------------------------------------------------------------------- #
# Dataset source handling
# --------------------------------------------------------------------------- #
def load_hf_splits(
    dataset_id: str,
    *,
    cache_dir: Path | str | None = None,
    image_column: str = IMAGE_COLUMN,
) -> dict[str, Any]:
    """Load and decode-disabled Hugging Face splits, lazily importing ``datasets``."""

    try:
        from datasets import Dataset, DatasetDict, Image as HFImage, load_dataset
    except ImportError as exc:  # pragma: no cover - exercised only on Colab
        raise ImportError(
            "The 'datasets' package is required to load the Hugging Face dataset. "
            "Install requirements-colab.txt, or inject a local dataset source for offline runs."
        ) from exc

    loaded = load_dataset(
        dataset_id,
        cache_dir=str(cache_dir) if cache_dir is not None else None,
    )
    if isinstance(loaded, Dataset):
        loaded = DatasetDict({"train": loaded})

    splits: dict[str, Any] = {}
    for split_name, split in loaded.items():
        if image_column in getattr(split, "column_names", []):
            split = split.cast_column(image_column, HFImage(decode=False))
        splits[str(split_name)] = split
    return splits


def normalize_splits(dataset_source: Any) -> dict[str, Any]:
    """Normalize an injectable source into a ``{split_name: dataset}`` mapping."""

    if dataset_source is None:
        raise ValueError("A dataset source is required (pass one or load from Hugging Face).")
    if isinstance(dataset_source, Mapping):
        return {str(name): split for name, split in dataset_source.items()}

    items = getattr(dataset_source, "items", None)
    if callable(items):
        return {str(name): split for name, split in items()}

    if hasattr(dataset_source, "features") and hasattr(dataset_source, "__getitem__"):
        return {"train": dataset_source}

    raise TypeError(
        "Dataset source must be a mapping of split name -> dataset, a DatasetDict-like "
        "object, or a single dataset with 'features'."
    )


# --------------------------------------------------------------------------- #
# Scanning / audit accumulation
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class ImageRecord:
    """A validated, standardized image plus the metadata Phase 1 persists."""

    source_split: str
    source_index: int
    sample_id: str
    label: int
    label_name: str
    md5: str
    phash: int
    width: int
    height: int
    original_mode: str


@dataclass
class ScanResult:
    records: list[ImageRecord]
    label_mapping: dict[str, int]
    source_label_names: dict[str, list[str]]
    raw_total: int
    raw_per_source_split: dict[str, int]
    raw_per_class: dict[str, int]
    corrupted_count: int
    corrupted_samples: list[dict[str, Any]]
    invalid_mode_count: int
    invalid_modes_seen: dict[str, int]
    invalid_mode_samples: list[dict[str, Any]]
    valid_total: int
    valid_per_class: dict[str, int]


def _append_sample(samples: list[dict[str, Any]], sample: dict[str, Any]) -> None:
    if len(samples) < SAMPLE_DETAIL_LIMIT:
        samples.append(sample)


def scan_dataset(
    splits: Mapping[str, Any],
    *,
    canonical_class_names: Sequence[str],
    image_size: int = IMAGE_SIZE,
    max_samples: int | None = None,
    phash_hash_size: int = HASH_SIZE,
    image_column: str = IMAGE_COLUMN,
    label_column: str = LABEL_COLUMN,
) -> ScanResult:
    """Validate every row, filtering corrupted images and invalid image modes.

    Valid images are standardized to RGB at ``image_size`` and hashed (MD5 over
    the exact source bytes, pHash over the standardized pixels).
    """

    if not splits:
        raise ValueError("Dataset source contains no splits.")
    if max_samples is not None and max_samples <= 0:
        raise ValueError("max_samples must be a positive integer when provided.")
    if phash_hash_size <= 0:
        raise ValueError("phash_hash_size must be a positive integer.")

    canonical = [str(name).strip().lower() for name in canonical_class_names]

    # Resolve and cross-check every split up front so label mistakes fail fast,
    # and never slip through when --max-samples stops before a later split.
    resolutions: dict[str, LabelResolution] = {}
    source_label_names: dict[str, list[str]] = {}
    for split_name in sorted(splits):
        resolution = resolve_label_mapping(
            getattr(splits[split_name], "features", None),
            canonical,
            label_column=label_column,
        )
        resolutions[split_name] = resolution
        source_label_names[split_name] = resolution.source_names

    first_split = sorted(resolutions)[0]
    reference = resolutions[first_split]
    for split_name, resolution in resolutions.items():
        if split_name != first_split and resolution.source_index_to_label != reference.source_index_to_label:
            raise ValueError(
                f"Dataset splits disagree on label index ordering: {split_name} uses "
                f"{resolution.source_index_to_label}, {first_split} uses "
                f"{reference.source_index_to_label}."
            )

    records: list[ImageRecord] = []

    raw_per_source_split: dict[str, int] = {}
    raw_per_class_counts: Counter[str] = Counter()
    valid_per_class_counts: Counter[str] = Counter()
    invalid_modes_seen: Counter[str] = Counter()
    corrupted_samples: list[dict[str, Any]] = []
    invalid_mode_samples: list[dict[str, Any]] = []

    raw_total = 0
    corrupted_count = 0
    invalid_mode_count = 0

    for split_name in sorted(splits):
        split = splits[split_name]
        resolution = resolutions[split_name]

        length = len(split)
        raw_per_source_split[split_name] = 0

        for index in range(length):
            if max_samples is not None and raw_total >= max_samples:
                break

            row = split[index]
            if not isinstance(row, Mapping):
                raise ValueError(f"Dataset row {split_name}[{index}] is not a mapping.")
            if image_column not in row or label_column not in row:
                raise ValueError(
                    f"Dataset row {split_name}[{index}] must expose '{image_column}' and "
                    f"'{label_column}' columns."
                )

            raw_total += 1
            raw_per_source_split[split_name] += 1

            try:
                source_label = int(row[label_column])
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Dataset row {split_name}[{index}] has a non-integer label "
                    f"{row[label_column]!r}."
                ) from exc

            canonical_label = resolution.source_index_to_label.get(source_label)
            if canonical_label is None:
                raise ValueError(
                    f"Dataset row {split_name}[{index}] has label index {source_label}, "
                    f"but declared class names are {resolution.source_names}."
                )
            label_name = resolution.index_to_name[canonical_label]
            raw_per_class_counts[label_name] += 1

            raw_bytes, image, error = decode_image(row[image_column])
            if error is not None or image is None:
                corrupted_count += 1
                _append_sample(
                    corrupted_samples,
                    {
                        "source_split": split_name,
                        "source_index": index,
                        "reason": error or "undecodable image",
                    },
                )
                continue

            if image.mode not in VALID_IMAGE_MODES:
                invalid_mode_count += 1
                invalid_modes_seen[image.mode] += 1
                _append_sample(
                    invalid_mode_samples,
                    {
                        "source_split": split_name,
                        "source_index": index,
                        "mode": image.mode,
                        "width": image.width,
                        "height": image.height,
                    },
                )
                continue

            try:
                standardized = standardize_image(image, image_size=image_size)
                canonical_bytes = (
                    raw_bytes if raw_bytes is not None else _png_bytes(standardized)
                )
            except Exception as exc:
                corrupted_count += 1
                _append_sample(
                    corrupted_samples,
                    {
                        "source_split": split_name,
                        "source_index": index,
                        "reason": f"standardization failed: {type(exc).__name__}: {exc}",
                    },
                )
                continue

            record = ImageRecord(
                source_split=split_name,
                source_index=index,
                sample_id=f"{split_name}:{index}",
                label=canonical_label,
                label_name=label_name,
                md5=hashlib.md5(canonical_bytes).hexdigest(),
                phash=compute_phash(standardized, hash_size=phash_hash_size),
                width=image.width,
                height=image.height,
                original_mode=image.mode,
            )
            records.append(record)
            valid_per_class_counts[label_name] += 1

        if max_samples is not None and raw_total >= max_samples:
            break

    return ScanResult(
        records=records,
        label_mapping=dict(reference.mapping),
        source_label_names=source_label_names,
        raw_total=raw_total,
        raw_per_source_split=raw_per_source_split,
        raw_per_class={name: int(raw_per_class_counts.get(name, 0)) for name in canonical},
        corrupted_count=corrupted_count,
        corrupted_samples=corrupted_samples,
        invalid_mode_count=invalid_mode_count,
        invalid_modes_seen=dict(sorted(invalid_modes_seen.items())),
        invalid_mode_samples=invalid_mode_samples,
        valid_total=len(records),
        valid_per_class={name: int(valid_per_class_counts.get(name, 0)) for name in canonical},
    )
