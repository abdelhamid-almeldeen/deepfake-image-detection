"""Offline behavioral tests for the Phase 1 data pipeline (Issue #2).

These tests drive the public Phase 1 entry point end-to-end with an injected,
in-memory dataset source. They never touch the network, Hugging Face servers, or
pretrained weights. Assertions inspect the external contract only:

* persisted CSV manifests (``train.csv`` / ``val.csv`` / ``test.csv``),
* the structured audit report (``reports/phase1_data_audit.json``),
* canonical ``real`` / ``fake`` label mapping derived from class *names*,
* zero exact/near-duplicate leakage across splits,
* deterministic, stratified 80/10/10 partitions for ``seed=42``.
"""

from __future__ import annotations

import copy
import csv
import hashlib
import io
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pytest
import yaml
from PIL import Image

from src.data import splits as splits_module
from src.data.dedup import (
    compute_phash,
    find_near_duplicate_pairs,
    hamming_distance,
)
from src.data.hf_loader import standardize_image
from src.data.splits import load_config, main, resolve_output_dir, run_phase1

REPO_ROOT = Path(__file__).resolve().parents[1]
DATASET_CONFIG = load_config(REPO_ROOT / "configs" / "dataset.yaml")

MANIFEST_COLUMNS = [
    "source_split",
    "source_index",
    "sample_id",
    "label",
    "label_name",
    "md5",
    "phash",
    "width",
    "height",
    "original_mode",
]

PHASH_THRESHOLD = 4


# --------------------------------------------------------------------------- #
# Synthetic, fully offline Hugging Face-shaped dataset source
# --------------------------------------------------------------------------- #
class _FakeClassLabel:
    """Mimics ``datasets.ClassLabel`` (exposes only ``names``)."""

    def __init__(self, names: Sequence[str]) -> None:
        self.names = list(names)


class FakeSplit:
    """Mimics a ``datasets.Dataset`` configured with ``Image(decode=False)``.

    Rows hold raw ``bytes`` exactly like ``{"bytes": ..., "path": None}``. This
    mirrors the real Hugging Face payload so the loader exercises the same code
    path offline.
    """

    def __init__(self, rows: Sequence[Mapping[str, object]], label_names: Sequence[str]) -> None:
        self._rows = list(rows)
        self.column_names = ["image", "label"]
        self.features = {
            "image": {"_type": "Image"},
            "label": _FakeClassLabel(label_names),
        }

    def __len__(self) -> int:
        return len(self._rows)

    def __getitem__(self, index: int) -> Mapping[str, object]:
        return self._rows[index]


def _encode(image: Image.Image, fmt: str = "PNG") -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format=fmt)
    return buffer.getvalue()


def _rgb(image: Image.Image) -> Image.Image:
    return image.convert("RGB")


def _phash_of(image: Image.Image, hash_size: int = 8) -> int:
    # Hash exactly what the pipeline hashes: RGB standardized to the locked resolution.
    return compute_phash(standardize_image(image, image_size=256), hash_size=hash_size)


def _distinct_images(
    count: int, *, seed: int, size: int = 64, hash_size: int = 8
) -> list[Image.Image]:
    """Return random-noise images whose pairwise pHash distance is > threshold."""

    rng = np.random.default_rng(seed)
    images: list[Image.Image] = []
    hashes: list[int] = []
    while len(images) < count:
        pixels = rng.integers(0, 256, (size, size, 3), dtype=np.uint8)
        candidate = Image.fromarray(pixels, mode="RGB")
        candidate_hash = _phash_of(candidate, hash_size=hash_size)
        if all(hamming_distance(candidate_hash, kept) > PHASH_THRESHOLD for kept in hashes):
            images.append(candidate)
            hashes.append(candidate_hash)
    return images


def _near_variant(base: Image.Image, *, seed: int = 0, hash_size: int = 8) -> Image.Image:
    """Return a visibly altered variant whose pHash distance lands in ``[1, 4]``."""

    rng = np.random.default_rng(seed)
    pixels = np.asarray(_rgb(base)).copy()
    height, width = pixels.shape[:2]
    base_hash = _phash_of(base, hash_size=hash_size)

    for patch in range(4, 24):
        for _ in range(40):
            top = int(rng.integers(0, height - patch))
            left = int(rng.integers(0, width - patch))
            candidate = pixels.copy()
            delta = int(rng.integers(40, 130))
            block = candidate[top : top + patch, left : left + patch].astype(np.int16) + delta
            candidate[top : top + patch, left : left + patch] = np.clip(block, 0, 255).astype(np.uint8)
            variant = Image.fromarray(candidate, mode="RGB")
            distance = hamming_distance(_phash_of(variant, hash_size=hash_size), base_hash)
            if 1 <= distance <= PHASH_THRESHOLD:
                return variant
    raise AssertionError("could not synthesize a near-duplicate within the pHash threshold")


def _invalid_mode_images() -> list[tuple[str, bytes]]:
    bimodal = Image.new("1", (48, 48))
    bimodal.putpixel((0, 0), 1)
    float_mode = Image.new("F", (48, 48), 0.5)
    return [("1", _encode(bimodal, "PNG")), ("F", _encode(float_mode, "TIFF"))]


@dataclass
class Corpus:
    source: dict[str, FakeSplit]
    label_names: list[str]
    raw_total: int
    filtered_total: int
    corrupted: int
    invalid_mode: int
    md5_duplicates: int
    phash_duplicates: int
    clean_total: int


def _label_index(label_names: Sequence[str], wanted: str) -> int:
    return [name.strip().lower() for name in label_names].index(wanted)


def build_corpus(
    *,
    label_names: Sequence[str] = ("real", "fake"),
    real_count: int = 12,
    fake_count: int = 12,
    source_splits: Sequence[str] = ("train", "test"),
    corrupted: int = 0,
    invalid_modes: int = 0,
    exact_duplicates: int = 0,
    near_duplicates: int = 0,
    seed: int = 7,
    phash_hash_size: int = 8,
    image_overrides: Mapping[int, Image.Image] | None = None,
) -> Corpus:
    """Assemble a deterministic synthetic corpus with optional contamination.

    ``image_overrides`` maps a combined image position (real images first, then
    fake) to a replacement PIL image so tests can exercise non-RGB modes and
    non-256 sizes without mutating built rows.
    """

    images = _distinct_images(real_count + fake_count, seed=seed, hash_size=phash_hash_size)
    real_images = images[:real_count]
    fake_images = images[real_count:]
    overrides = dict(image_overrides or {})

    rows_by_source: dict[str, list[dict[str, object]]] = {name: [] for name in source_splits}
    source_order = list(source_splits)
    cursor = 0

    def add(image_bytes: bytes, label_name: str) -> None:
        nonlocal cursor
        source_name = source_order[cursor % len(source_order)]
        cursor += 1
        rows_by_source[source_name].append(
            {
                "image": {"bytes": image_bytes, "path": None},
                "label": _label_index(label_names, label_name),
            }
        )

    for position, image in enumerate(real_images):
        override = overrides.get(position)
        add(_encode(override if override is not None else _rgb(image)), "real")
    for position, image in enumerate(fake_images):
        override = overrides.get(real_count + position)
        add(_encode(override if override is not None else _rgb(image)), "fake")

    raw_total = real_count + fake_count

    for index in range(corrupted):
        add(b"\x89PNG\r\n\x1a\n" + f"corrupt-{index}".encode(), "real")
        raw_total += 1

    invalid = _invalid_mode_images()
    for index in range(invalid_modes):
        _, payload = invalid[index % len(invalid)]
        add(payload, "fake")
        raw_total += 1

    for index in range(exact_duplicates):
        add(_encode(_rgb(real_images[0])), "real")
        raw_total += 1

    if near_duplicates:
        # The base image already lives in the main real/fake rows; only append
        # altered variants, into the same source split, so the deterministic
        # (source_split, source_index) order always visits the base first.
        base_source = source_order[real_count % len(source_order)]
        base_label = _label_index(label_names, "fake")
        for index in range(near_duplicates):
            rows_by_source[base_source].append(
                {
                    "image": {
                        "bytes": _encode(
                            _near_variant(fake_images[0], seed=seed + index, hash_size=phash_hash_size)
                        ),
                        "path": None,
                    },
                    "label": base_label,
                }
            )
            raw_total += 1

    source = {
        name: FakeSplit(rows, label_names=label_names)
        for name, rows in rows_by_source.items()
        if rows
    }

    filtered_total = real_count + fake_count + exact_duplicates + near_duplicates
    return Corpus(
        source=source,
        label_names=list(label_names),
        raw_total=raw_total,
        filtered_total=filtered_total,
        corrupted=corrupted,
        invalid_mode=invalid_modes,
        md5_duplicates=exact_duplicates,
        phash_duplicates=near_duplicates,
        clean_total=real_count + fake_count,
    )


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _run(corpus: Corpus, tmp_path: Path, **overrides):
    output_dir = tmp_path
    return run_phase1(
        DATASET_CONFIG,
        dataset_source=corpus.source,
        output_dir=output_dir,
        cache_dir=None,
        **overrides,
    )


def _config_with_phash_hash_size(hash_size: int) -> dict:
    config = copy.deepcopy(DATASET_CONFIG)
    config["dedup"]["phash_hash_size"] = hash_size
    return config


def _read_manifest(output_dir: Path, split: str) -> list[dict[str, str]]:
    path = output_dir / "splits" / f"{split}.csv"
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _all_manifest_rows(output_dir: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for split in ("train", "val", "test"):
        for row in _read_manifest(output_dir, split):
            rows.append({**row, "_split": split})
    return rows


def _audit(output_dir: Path) -> dict:
    path = output_dir / "reports" / "phase1_data_audit.json"
    return json.loads(path.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- #
# Label mapping
# --------------------------------------------------------------------------- #
def test_label_mapping_follows_class_names_when_integer_order_is_inverted(tmp_path: Path):
    corpus = build_corpus(label_names=("Fake", "Real"))
    result = _run(corpus, tmp_path)

    audit = result.audit
    assert audit["label_mapping"] == {"real": 0, "fake": 1}
    assert [name.lower() for name in audit["source_label_names"]["test"]] == ["fake", "real"]

    rows = _all_manifest_rows(tmp_path)
    assert rows
    for row in rows:
        source = corpus.source[row["source_split"]]
        source_index = int(row["source_index"])
        source_label = source[source_index]["label"]
        expected_name = "fake" if source_label == 0 else "real"
        assert row["label_name"] == expected_name
        assert int(row["label"]) == (1 if expected_name == "fake" else 0)


@pytest.mark.parametrize(
    ("label_names", "missing"),
    [
        (("real", "synthetic"), "synthetic"),
        (("real",), "fake"),
        (("Fake", "Deepfake"), "deepfake"),
    ],
)
def test_unexpected_or_missing_class_names_raise_value_error(
    tmp_path: Path, label_names: Sequence[str], missing: str
):
    rows = [
        {"image": {"bytes": _encode(_rgb(image)), "path": None}, "label": index % len(label_names)}
        for index, image in enumerate(_distinct_images(4, seed=3))
    ]
    corpus = Corpus(
        source={"train": FakeSplit(rows, label_names=label_names)},
        label_names=list(label_names),
        raw_total=4,
        filtered_total=4,
        corrupted=0,
        invalid_mode=0,
        md5_duplicates=0,
        phash_duplicates=0,
        clean_total=4,
    )

    with pytest.raises(ValueError, match=f"(?i){missing}"):
        _run(corpus, tmp_path)


def test_label_validation_covers_all_splits_before_max_samples(tmp_path: Path):
    good_rows = [
        {"image": {"bytes": _encode(_rgb(image)), "path": None}, "label": index % 2}
        for index, image in enumerate(_distinct_images(4, seed=31))
    ]
    bad_rows = [
        {"image": {"bytes": _encode(_rgb(image)), "path": None}, "label": 0}
        for image in _distinct_images(2, seed=32)
    ]
    corpus = Corpus(
        source={
            "aaa": FakeSplit(good_rows, label_names=("real", "fake")),
            "zzz": FakeSplit(bad_rows, label_names=("real", "synthetic")),
        },
        label_names=["real", "fake"],
        raw_total=6,
        filtered_total=6,
        corrupted=0,
        invalid_mode=0,
        md5_duplicates=0,
        phash_duplicates=0,
        clean_total=6,
    )

    with pytest.raises(ValueError, match="(?i)synthetic"):
        _run(corpus, tmp_path, max_samples=1)


def test_standardize_image_returns_rgb_256():
    palette = _distinct_images(1, seed=11)[0].convert("P")
    standardized = standardize_image(palette, image_size=256)
    assert standardized.mode == "RGB"
    assert standardized.size == (256, 256)

    already_rgb = _distinct_images(1, seed=12)[0]
    same = standardize_image(already_rgb, image_size=64)
    assert same.mode == "RGB"
    assert same.size == (64, 64)


# --------------------------------------------------------------------------- #
# Corrupted / invalid mode filtering
# --------------------------------------------------------------------------- #
def test_corrupted_and_invalid_mode_images_are_filtered_and_counted(tmp_path: Path):
    corpus = build_corpus(corrupted=2, invalid_modes=2)
    result = _run(corpus, tmp_path)
    audit = result.audit

    assert audit["filtering"]["corrupted"]["count"] == 2
    assert audit["filtering"]["invalid_mode"]["count"] == 2
    assert set(audit["filtering"]["invalid_mode"]["modes_seen"]) == {"1", "F"}
    assert audit["filtering"]["valid"]["total"] == corpus.filtered_total

    rows = _all_manifest_rows(tmp_path)
    assert len(rows) == corpus.clean_total
    assert {row["original_mode"] for row in rows} <= {"RGB"}


def test_manifests_preserve_original_metadata_for_non_256_inputs(tmp_path: Path):
    grayscale = Image.new("L", (40, 30), 128)
    palette = _distinct_images(1, seed=21)[0].convert("P").resize((37, 53))
    corpus = build_corpus(
        real_count=8,
        fake_count=8,
        image_overrides={0: grayscale, 8: palette},
    )

    _run(corpus, tmp_path)
    rows = _all_manifest_rows(tmp_path)
    modes = {(int(row["width"]), int(row["height"]), row["original_mode"]) for row in rows}
    assert (40, 30, "L") in modes
    assert (37, 53, "P") in modes
    assert all(int(row["width"]) > 0 and int(row["height"]) > 0 for row in rows)


def test_pil_payload_modes_are_classified_before_canonical_encoding(tmp_path: Path):
    cmyk = Image.new("CMYK", (40, 30), (10, 20, 30, 40))
    ycbcr = Image.new("YCbCr", (37, 53), (120, 130, 140))
    float_image = Image.new("F", (48, 48), 0.5)

    rows = [
        {"image": cmyk, "label": 0},
        {"image": ycbcr, "label": 1},
        {"image": float_image, "label": 1},
        {"image": cmyk, "label": 0},  # canonical-byte duplicate after validation
    ]
    corpus = Corpus(
        source={"train": FakeSplit(rows, label_names=("real", "fake"))},
        label_names=["real", "fake"],
        raw_total=4,
        filtered_total=3,
        corrupted=0,
        invalid_mode=1,
        md5_duplicates=1,
        phash_duplicates=0,
        clean_total=2,
    )

    result = _run(corpus, tmp_path)
    audit = result.audit

    assert audit["filtering"]["corrupted"]["count"] == 0
    assert audit["filtering"]["invalid_mode"]["count"] == 1
    assert audit["filtering"]["invalid_mode"]["modes_seen"] == {"F": 1}
    assert audit["filtering"]["valid"]["total"] == 3
    assert audit["deduplication"]["exact_md5"]["duplicates_removed"] == 1

    rows_out = _all_manifest_rows(tmp_path)
    assert len(rows_out) == 2
    assert {(int(row["width"]), int(row["height"]), row["original_mode"]) for row in rows_out} == {
        (40, 30, "CMYK"),
        (37, 53, "YCbCr"),
    }
    assert len({row["md5"] for row in rows_out}) == 2


# --------------------------------------------------------------------------- #
# Deduplication
# --------------------------------------------------------------------------- #
def test_exact_md5_duplicates_removed_globally_before_split(tmp_path: Path):
    corpus = build_corpus(exact_duplicates=3)
    result = _run(corpus, tmp_path)
    audit = result.audit

    assert audit["deduplication"]["exact_md5"]["duplicates_removed"] == 3
    assert audit["deduplication"]["near_phash"]["duplicates_removed"] == 0

    rows = _all_manifest_rows(tmp_path)
    assert len(rows) == corpus.clean_total
    md5s = [row["md5"] for row in rows]
    assert len(md5s) == len(set(md5s))


def test_near_phash_duplicates_removed_globally_before_split(tmp_path: Path):
    corpus = build_corpus(near_duplicates=2)
    result = _run(corpus, tmp_path)
    audit = result.audit

    assert audit["deduplication"]["exact_md5"]["duplicates_removed"] == 0
    assert audit["deduplication"]["near_phash"]["duplicates_removed"] == 2
    assert audit["deduplication"]["near_phash"]["hamming_threshold"] == PHASH_THRESHOLD

    rows = _all_manifest_rows(tmp_path)
    assert len(rows) == corpus.clean_total
    hashes = [int(row["phash"], 16) for row in rows]
    for index, left in enumerate(hashes):
        for right in hashes[index + 1 :]:
            assert hamming_distance(left, right) > PHASH_THRESHOLD


def test_band_index_finds_every_near_duplicate_against_bruteforce():
    rng = np.random.default_rng(2024)
    hashes: list[int] = [int.from_bytes(rng.bytes(8), byteorder="big") for _ in range(40)]

    # Add deliberately crafted neighbours at every distance up to the threshold.
    for base in list(hashes[:8]):
        for distance in range(1, PHASH_THRESHOLD + 1):
            neighbour = base
            for bit in range(distance):
                neighbour ^= 1 << (7 * distance + bit)
            hashes.append(neighbour)

    expected = {
        (left, right)
        for left in range(len(hashes))
        for right in range(left + 1, len(hashes))
        if hamming_distance(hashes[left], hashes[right]) <= PHASH_THRESHOLD
    }
    observed = set(find_near_duplicate_pairs(hashes, threshold=PHASH_THRESHOLD))
    assert observed == expected
    assert any(value >= 2**63 for value in hashes)


def test_cross_split_cross_class_near_duplicates_removed_globally(tmp_path: Path):
    base_real, other_real, fake = _distinct_images(3, seed=41)
    variant = _near_variant(base_real, seed=5)
    variant_hash = _phash_of(variant)
    assert all(
        hamming_distance(variant_hash, _phash_of(image)) > PHASH_THRESHOLD
        for image in (other_real, fake)
    )

    source = {
        "train": FakeSplit(
            [
                {"image": {"bytes": _encode(_rgb(base_real)), "path": None}, "label": 0},
                {"image": {"bytes": _encode(_rgb(other_real)), "path": None}, "label": 0},
            ],
            label_names=("real", "fake"),
        ),
        "zzz": FakeSplit(
            [
                {"image": {"bytes": _encode(_rgb(fake)), "path": None}, "label": 1},
                {"image": {"bytes": _encode(_rgb(variant)), "path": None}, "label": 1},
            ],
            label_names=("real", "fake"),
        ),
    }
    corpus = Corpus(
        source=source,
        label_names=["real", "fake"],
        raw_total=4,
        filtered_total=4,
        corrupted=0,
        invalid_mode=0,
        md5_duplicates=0,
        phash_duplicates=1,
        clean_total=3,
    )

    result = _run(corpus, tmp_path)
    audit = result.audit

    assert audit["deduplication"]["near_phash"]["duplicates_removed"] == 1
    assert audit["deduplication"]["near_phash"]["cross_class_conflicts"] == 1
    assert audit["class_balance"]["per_class"] == {"real": 2, "fake": 1}
    assert audit["leakage_check"]["passed"] is True

    rows = _all_manifest_rows(tmp_path)
    assert len(rows) == 3
    assert "zzz:1" not in {row["sample_id"] for row in rows}
    md5s = {row["md5"] for row in rows}
    assert len(md5s) == 3


def test_zero_exact_or_near_duplicate_leakage_across_splits(tmp_path: Path):
    corpus = build_corpus(real_count=20, fake_count=20, exact_duplicates=2, near_duplicates=3)
    result = _run(corpus, tmp_path)
    audit = result.audit

    rows = _all_manifest_rows(tmp_path)
    by_split: dict[str, list[dict[str, str]]] = {"train": [], "val": [], "test": []}
    for row in rows:
        by_split[row["_split"]].append(row)

    md5_sets = {split: {row["md5"] for row in split_rows} for split, split_rows in by_split.items()}
    assert md5_sets["train"].isdisjoint(md5_sets["val"])
    assert md5_sets["train"].isdisjoint(md5_sets["test"])
    assert md5_sets["val"].isdisjoint(md5_sets["test"])

    for left_split, right_split in (("train", "val"), ("train", "test"), ("val", "test")):
        left_hashes = [int(row["phash"], 16) for row in by_split[left_split]]
        right_hashes = [int(row["phash"], 16) for row in by_split[right_split]]
        for left in left_hashes:
            for right in right_hashes:
                assert hamming_distance(left, right) > PHASH_THRESHOLD

    leakage = audit["leakage_check"]
    assert leakage["exact_md5_cross_split"] == 0
    assert leakage["near_phash_cross_split"] == 0
    assert leakage["passed"] is True


# --------------------------------------------------------------------------- #
# Stratified, deterministic splits
# --------------------------------------------------------------------------- #
def test_configured_phash_hash_size_propagates_end_to_end(tmp_path: Path):
    config = _config_with_phash_hash_size(6)
    corpus = build_corpus(
        real_count=10,
        fake_count=10,
        near_duplicates=1,
        phash_hash_size=6,
    )

    result = run_phase1(
        config,
        dataset_source=corpus.source,
        output_dir=tmp_path,
        cache_dir=None,
    )
    audit = result.audit

    assert audit["dataset"]["dedup"]["hash_size"] == 6
    assert audit["deduplication"]["near_phash"]["hash_size"] == 6
    assert audit["deduplication"]["near_phash"]["duplicates_removed"] == 1

    rows = _all_manifest_rows(tmp_path)
    assert len(rows) == corpus.clean_total
    hashes = [int(row["phash"], 16) for row in rows]
    for row, value in zip(rows, hashes):
        assert len(row["phash"]) == 9
        assert value < 2**36
    for index, left in enumerate(hashes):
        for right in hashes[index + 1 :]:
            assert hamming_distance(left, right) > PHASH_THRESHOLD
def test_stratified_split_preserves_class_balance_and_80_10_10(tmp_path: Path):
    corpus = build_corpus(real_count=120, fake_count=80)
    result = _run(corpus, tmp_path)
    audit = result.audit

    counts = {split: audit["splits"][split]["count"] for split in ("train", "val", "test")}
    total = sum(counts.values())
    assert total == 200
    assert counts["train"] == 160
    assert counts["val"] == 20
    assert counts["test"] == 20

    for split, expected_fraction in (("train", 0.8), ("val", 0.1), ("test", 0.1)):
        assert math.isclose(counts[split] / total, expected_fraction, abs_tol=0.02)
        assert math.isclose(audit["splits"][split]["proportions"], expected_fraction, abs_tol=0.02)

    for split in ("train", "val", "test"):
        per_class = audit["splits"][split]["per_class"]
        assert per_class["real"] + per_class["fake"] == counts[split]
        assert math.isclose(per_class["real"] / counts[split], 0.6, abs_tol=0.05)
        assert math.isclose(per_class["fake"] / counts[split], 0.4, abs_tol=0.05)

    class_totals = {
        label: sum(audit["splits"][split]["per_class"][label] for split in ("train", "val", "test"))
        for label in ("real", "fake")
    }
    assert class_totals == {"real": 120, "fake": 80}


def test_seed_42_repeatability_is_deterministic(tmp_path: Path):
    corpus = build_corpus(real_count=30, fake_count=30, exact_duplicates=1, near_duplicates=1)

    first = _run(corpus, tmp_path / "first")
    second = _run(corpus, tmp_path / "second")

    for split in ("train", "val", "test"):
        first_rows = _read_manifest(tmp_path / "first", split)
        second_rows = _read_manifest(tmp_path / "second", split)
        assert first_rows == second_rows

    first_audit = _audit(tmp_path / "first")
    second_audit = _audit(tmp_path / "second")
    for report in (first_audit, second_audit):
        report.pop("generated_at", None)
    assert first_audit == second_audit
    assert first.audit["dataset"]["seed"] == 42


# --------------------------------------------------------------------------- #
# Audit report + manifest contracts
# --------------------------------------------------------------------------- #
def test_audit_report_captures_exact_pipeline_counts(tmp_path: Path):
    corpus = build_corpus(
        real_count=12,
        fake_count=12,
        corrupted=2,
        invalid_modes=2,
        exact_duplicates=2,
        near_duplicates=2,
    )
    result = _run(corpus, tmp_path)
    audit = result.audit

    assert audit["raw"]["total"] == corpus.raw_total == 32
    assert audit["filtering"]["corrupted"]["count"] == 2
    assert audit["filtering"]["invalid_mode"]["count"] == 2
    assert audit["filtering"]["valid"]["total"] == corpus.filtered_total == 28
    assert audit["deduplication"]["exact_md5"]["duplicates_removed"] == 2
    assert audit["deduplication"]["near_phash"]["duplicates_removed"] == 2
    assert audit["deduplication"]["total_removed"] == 4
    assert audit["class_balance"]["post_dedup_total"] == 24
    assert audit["class_balance"]["per_class"] == {"real": 12, "fake": 12}

    split_counts = {split: audit["splits"][split]["count"] for split in ("train", "val", "test")}
    assert sum(split_counts.values()) == audit["class_balance"]["post_dedup_total"]
    assert audit["leakage_check"] == {
        **audit["leakage_check"],
        "exact_md5_cross_split": 0,
        "near_phash_cross_split": 0,
        "passed": True,
    }

    assert result.audit_path == tmp_path / "reports" / "phase1_data_audit.json"
    assert result.audit_path.exists()


def test_manifests_have_stable_reloadable_identifiers(tmp_path: Path):
    corpus = build_corpus(real_count=10, fake_count=10)
    _run(corpus, tmp_path)

    rows = _all_manifest_rows(tmp_path)
    assert len(rows) == 20
    assert set(rows[0]).difference({"_split"}) == set(MANIFEST_COLUMNS)
    assert len({row["sample_id"] for row in rows}) == len(rows)

    for row in rows:
        assert row["sample_id"] == f"{row['source_split']}:{row['source_index']}"
        source = corpus.source[row["source_split"]]
        source_index = int(row["source_index"])
        payload = source[source_index]["image"]["bytes"]
        assert hashlib.md5(payload).hexdigest() == row["md5"]
        assert row["label_name"] in {"real", "fake"}
        assert int(row["label"]) == (0 if row["label_name"] == "real" else 1)


def test_max_samples_caps_rows_for_smoke_runs(tmp_path: Path):
    corpus = build_corpus(real_count=30, fake_count=30)
    result = _run(corpus, tmp_path, max_samples=40)

    assert result.audit["raw"]["total"] == 40
    assert sum(result.audit["splits"][split]["count"] for split in ("train", "val", "test")) <= 40
    assert len(_all_manifest_rows(tmp_path)) <= 40


# --------------------------------------------------------------------------- #
# Output directory resolution
# --------------------------------------------------------------------------- #
def test_resolve_output_dir_uses_drive_leaf_under_existing_mount_root(tmp_path: Path):
    mount_root = tmp_path / "drive-root"
    mount_root.mkdir()
    drive_leaf = mount_root / "MyDrive" / "deepfake-image-detection" / "artifacts"
    local_dir = tmp_path / "local-artifacts"
    config = {
        "paths": {
            **DATASET_CONFIG["paths"],
            "drive_artifacts_dir": str(drive_leaf),
            "local_artifacts_dir": str(local_dir),
        }
    }

    assert not drive_leaf.exists()
    assert resolve_output_dir(config, None, drive_mount_root=mount_root) == drive_leaf


def test_resolve_output_dir_falls_back_when_drive_is_unmounted(tmp_path: Path):
    missing_mount = tmp_path / "missing-drive"
    drive_leaf = missing_mount / "MyDrive" / "deepfake-image-detection" / "artifacts"
    local_dir = tmp_path / "local-artifacts"
    config = {
        "paths": {
            **DATASET_CONFIG["paths"],
            "drive_artifacts_dir": str(drive_leaf),
            "local_artifacts_dir": str(local_dir),
        }
    }

    assert resolve_output_dir(config, None, drive_mount_root=missing_mount) == local_dir
    assert resolve_output_dir(config, tmp_path / "explicit") == tmp_path / "explicit"


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def test_cli_main_smoke_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys):
    corpus = build_corpus(real_count=10, fake_count=10)
    config_path = tmp_path / "dataset.yaml"
    config_path.write_text(yaml.safe_dump(DATASET_CONFIG), encoding="utf-8")
    monkeypatch.setattr(splits_module, "load_hf_splits", lambda *args, **kwargs: corpus.source)

    output_dir = tmp_path / "cli-out"
    exit_code = main(
        [
            "--config",
            str(config_path),
            "--output-dir",
            str(output_dir),
            "--max-samples",
            "20",
        ]
    )

    assert exit_code == 0
    assert (output_dir / "reports" / "phase1_data_audit.json").exists()
    for split in ("train", "val", "test"):
        assert (output_dir / "splits" / f"{split}.csv").exists()

    captured = capsys.readouterr()
    assert '"clean_total": 20' in captured.out
