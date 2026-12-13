"""Exact (MD5) and near-duplicate (pHash) deduplication *before* splitting.

Both passes run across the entire cleaned corpus, never per split or per class,
so an image (or a visually near-identical variant of it) can never appear in two
different partitions.

The near-duplicate pass uses an exact multi-band pigeonhole bit-slice index
instead of an ``O(N^2)`` pairwise scan. For 64-bit pHashes and Hamming threshold
``d=4`` the hash is partitioned into ``d + 1 = 5`` disjoint bit bands. If two
hashes differ in at most ``d`` bits, at least one of the ``d + 1`` disjoint bands
must be identical, so every near-duplicate is guaranteed to be found. Candidates
are then verified with exact integer XOR + ``int.bit_count()``, giving 100 %
recall in near-linear time (~190k images on Colab CPU High-RAM).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Sequence, TypeVar

import numpy as np
from PIL import Image

HASH_SIZE = 8
HAMMING_THRESHOLD = 4
HIGHRFREQ_FACTOR = 4

T = TypeVar("T")


# --------------------------------------------------------------------------- #
# Perceptual hash (DCT-based, imagehash-compatible algorithm)
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=8)
def _dct_matrix(size: int) -> np.ndarray:
    """Unnormalised DCT-II matrix used by conventional pHash implementations."""

    frequencies = np.arange(size)[:, None]
    positions = np.arange(size)[None, :]
    return 2.0 * np.cos(np.pi * frequencies * (2 * positions + 1) / (2 * size))


def compute_phash(image: Image.Image, hash_size: int = HASH_SIZE) -> int:
    """Return a deterministic ``hash_size**2``-bit perceptual hash as an integer.

    The image is converted to grayscale, resized to ``hash_size * 4`` square,
    transformed with a 2-D DCT, and thresholded against the median of the
    low-frequency coefficients (excluding the DC component).
    """

    if hash_size <= 0:
        raise ValueError("hash_size must be a positive integer")

    sample_size = hash_size * HIGHRFREQ_FACTOR
    grayscale = image.convert("L").resize((sample_size, sample_size), Image.Resampling.LANCZOS)
    pixels = np.asarray(grayscale, dtype=np.float64)

    matrix = _dct_matrix(sample_size)
    dct = matrix @ pixels @ matrix.T
    low_frequency = dct[:hash_size, :hash_size]

    flattened = low_frequency.flatten()
    median = np.median(flattened[1:]) if flattened.size > 1 else np.median(flattened)
    bits = flattened > median

    return int.from_bytes(np.packbits(bits).tobytes(), byteorder="big")


def phash_hex(value: int, hash_size: int = HASH_SIZE) -> str:
    """Format a pHash integer as a fixed-width lowercase hexadecimal string."""

    width = (hash_size * hash_size + 3) // 4
    return f"{int(value):0{width}x}"


def hamming_distance(left: int, right: int) -> int:
    """Exact Hamming distance between two integer hashes."""

    return (int(left) ^ int(right)).bit_count()


# --------------------------------------------------------------------------- #
# Multi-band pigeonhole index
# --------------------------------------------------------------------------- #
def band_layout(total_bits: int, num_bands: int) -> list[tuple[int, int]]:
    """Partition ``total_bits`` into ``num_bands`` disjoint ``(offset, width)`` slices."""

    if total_bits <= 0:
        raise ValueError("total_bits must be positive")
    if num_bands <= 0:
        raise ValueError("num_bands must be positive")
    if num_bands > total_bits:
        num_bands = total_bits

    base, extra = divmod(total_bits, num_bands)
    layout: list[tuple[int, int]] = []
    offset = 0
    for index in range(num_bands):
        width = base + (1 if index < extra else 0)
        layout.append((offset, width))
        offset += width
    return layout


def _band_value(value: int, offset: int, width: int) -> int:
    return (int(value) >> offset) & ((1 << width) - 1)


def find_near_duplicate_pairs(
    hashes: Sequence[int],
    *,
    threshold: int = HAMMING_THRESHOLD,
    hash_bits: int = 64,
) -> list[tuple[int, int]]:
    """Return every ``(i, j)`` pair (``i < j``) with Hamming distance <= threshold.

    Uses the pigeonhole band index, so the result is identical to a brute-force
    pairwise scan while avoiding ``O(N^2)`` work.
    """

    if threshold < 0:
        raise ValueError("threshold must be non-negative")

    values = [int(value) for value in hashes]
    if len(values) < 2:
        return []

    if threshold >= hash_bits:
        return [(i, j) for i in range(len(values)) for j in range(i + 1, len(values))]

    layout = band_layout(hash_bits, threshold + 1)
    index: list[dict[int, list[int]]] = [defaultdict(list) for _ in layout]

    pairs: list[tuple[int, int]] = []
    for current, value in enumerate(values):
        candidates: set[int] = set()
        for band, (offset, width) in enumerate(layout):
            candidates.update(index[band].get(_band_value(value, offset, width), ()))

        for candidate in sorted(candidates):
            if hamming_distance(value, values[candidate]) <= threshold:
                pairs.append((candidate, current))

        for band, (offset, width) in enumerate(layout):
            index[band][_band_value(value, offset, width)].append(current)

    return pairs


# --------------------------------------------------------------------------- #
# Deduplication results
# --------------------------------------------------------------------------- #
@dataclass
class DuplicateGroup:
    """A keeper record and the records dropped because they duplicate it."""

    key: str
    keeper: Any
    removed: list[Any] = field(default_factory=list)

    @property
    def cross_label(self) -> bool:
        keeper_label = getattr(self.keeper, "label", None)
        return any(getattr(record, "label", None) != keeper_label for record in self.removed)


@dataclass
class DedupResult:
    kept: list[Any]
    groups: list[DuplicateGroup]

    @property
    def removed_count(self) -> int:
        return sum(len(group.removed) for group in self.groups)


def deduplicate_md5(records: Sequence[T]) -> DedupResult:
    """Drop records whose raw bytes are byte-identical to an earlier record.

    Records must expose a ``md5`` attribute. Order matters: the first occurrence
    in the supplied sequence is kept deterministically.
    """

    keepers: dict[str, T] = {}
    groups: dict[str, DuplicateGroup] = {}
    kept: list[T] = []

    for record in records:
        digest = getattr(record, "md5")
        if digest in keepers:
            groups[digest].removed.append(record)
        else:
            keepers[digest] = record
            groups[digest] = DuplicateGroup(key=digest, keeper=record)
            kept.append(record)

    return DedupResult(kept=kept, groups=[group for group in groups.values() if group.removed])


def deduplicate_phash(
    records: Sequence[T],
    *,
    hash_size: int = HASH_SIZE,
    threshold: int = HAMMING_THRESHOLD,
) -> DedupResult:
    """Drop records whose pHash is within ``threshold`` of an earlier keeper.

    Records must expose a ``phash`` attribute. The band index keeps the pass
    near-linear while guaranteeing zero missed near-duplicates.
    """

    if threshold < 0:
        raise ValueError("threshold must be non-negative")

    hash_bits = hash_size * hash_size
    if threshold >= hash_bits:
        # Every hash is within threshold of the first kept record.
        if not records:
            return DedupResult(kept=[], groups=[])
        keeper = records[0]
        removed = list(records[1:])
        groups = (
            [DuplicateGroup(key=phash_hex(int(getattr(keeper, "phash")), hash_size), keeper=keeper, removed=removed)]
            if removed
            else []
        )
        return DedupResult(kept=[keeper], groups=groups)

    layout = band_layout(hash_bits, min(threshold + 1, hash_bits))
    index: list[dict[int, list[int]]] = [defaultdict(list) for _ in layout]

    kept: list[T] = []
    groups: dict[int, DuplicateGroup] = {}

    for record in records:
        value = int(getattr(record, "phash"))
        candidates: set[int] = set()
        for band, (offset, width) in enumerate(layout):
            candidates.update(index[band].get(_band_value(value, offset, width), ()))

        match = next(
            (
                index_of_keeper
                for index_of_keeper in sorted(candidates)
                if hamming_distance(value, int(getattr(kept[index_of_keeper], "phash"))) <= threshold
            ),
            None,
        )

        if match is None:
            position = len(kept)
            kept.append(record)
            for band, (offset, width) in enumerate(layout):
                index[band][_band_value(value, offset, width)].append(position)
        else:
            group = groups.get(match)
            if group is None:
                group = DuplicateGroup(
                    key=phash_hex(int(getattr(kept[match], "phash")), hash_size),
                    keeper=kept[match],
                )
                groups[match] = group
            group.removed.append(record)

    return DedupResult(kept=kept, groups=list(groups.values()))
