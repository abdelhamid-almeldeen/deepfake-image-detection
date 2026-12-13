"""Deterministic stratified Train / Val / Test splits (`80/10/10`) and CLI entry point.

Usage
-----
Local / Colab::

    python -m src.data.splits --config configs/dataset.yaml

Optional overrides::

    --output-dir <dir>   artifacts root (defaults to Drive when mounted, else local)
    --cache-dir <dir>    Hugging Face cache (defaults to Colab local SSD when available)
    --max-samples <n>    deterministic smoke-run cap

Phase 1 persists only lightweight CSV manifests plus a JSON audit report, never
the images themselves. Downstream phases reload exact rows from the cached HF
dataset using ``source_split`` + ``source_index``.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml

from .dedup import (
    DedupResult,
    deduplicate_md5,
    deduplicate_phash,
    find_near_duplicate_pairs,
    phash_hex,
)
from .hf_loader import (
    IMAGE_SIZE,
    ImageRecord,
    load_hf_splits,
    normalize_splits,
    scan_dataset,
)

SPLIT_NAMES = ("train", "val", "test")
MANIFEST_COLUMNS = (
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
)
DETAIL_LIMIT = 50


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
def load_config(path: str | Path) -> dict[str, Any]:
    """Load and validate ``configs/dataset.yaml``."""

    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)

    if not isinstance(raw, Mapping):
        raise ValueError(f"Dataset config {config_path} must be a YAML mapping.")

    config: dict[str, Any] = dict(raw)

    dataset_id = str(config.get("hf_dataset_id", "")).strip()
    if not dataset_id:
        raise ValueError("config.hf_dataset_id is required.")

    image_size = int(config.get("image_size", IMAGE_SIZE))
    if image_size <= 0:
        raise ValueError("config.image_size must be a positive integer.")

    seed = int(config.get("seed", 42))

    class_names = [str(name).strip().lower() for name in config.get("class_names", [])]
    if len(class_names) != 2 or set(class_names) != {"real", "fake"}:
        raise ValueError(
            "config.class_names must contain exactly the canonical 'real' and 'fake' classes."
        )

    split_fractions = config.get("splits")
    if not isinstance(split_fractions, Mapping) or set(split_fractions) != set(SPLIT_NAMES):
        raise ValueError(f"config.splits must define exactly {list(SPLIT_NAMES)}.")
    fractions = {name: float(split_fractions[name]) for name in SPLIT_NAMES}
    if any(value < 0 for value in fractions.values()):
        raise ValueError("config.splits values must be non-negative.")
    if abs(sum(fractions.values()) - 1.0) > 1e-6:
        raise ValueError("config.splits values must sum to 1.0.")

    dedup = config.get("dedup")
    if not isinstance(dedup, Mapping):
        raise ValueError("config.dedup must be a mapping.")
    phash_hash_size = int(dedup.get("phash_hash_size", 8))
    phash_threshold = int(dedup.get("phash_hamming_threshold", 4))
    if phash_hash_size <= 0:
        raise ValueError("config.dedup.phash_hash_size must be positive.")
    if not 0 <= phash_threshold <= phash_hash_size * phash_hash_size:
        raise ValueError("config.dedup.phash_hamming_threshold is out of range.")

    paths = config.get("paths")
    if not isinstance(paths, Mapping) or not paths.get("local_artifacts_dir"):
        raise ValueError("config.paths.local_artifacts_dir is required.")

    normalized = dict(config)
    normalized.update(
        {
            "hf_dataset_id": dataset_id,
            "image_size": image_size,
            "seed": seed,
            "class_names": class_names,
            "splits": fractions,
            "dedup": {
                "md5": bool(dedup.get("md5", True)),
                "phash": bool(dedup.get("phash", True)),
                "phash_hash_size": phash_hash_size,
                "phash_hamming_threshold": phash_threshold,
            },
            "paths": dict(paths),
        }
    )
    return normalized


def resolve_output_dir(
    config: Mapping[str, Any],
    override: str | Path | None,
    *,
    drive_mount_root: str | Path | None = None,
) -> Path:
    """Use the explicit override, else Google Drive when mounted, else local artifacts.

    On a fresh Colab mount the leaf artifacts directory does not exist yet, so a
    path under an existing Drive mount root still selects Drive instead of
    silently falling back to the ephemeral local workspace.
    """

    if override is not None:
        return Path(override)

    paths = config["paths"]
    drive_dir = paths.get("drive_artifacts_dir")
    if drive_dir:
        drive_path = Path(str(drive_dir))
        mount_root = (
            Path(str(drive_mount_root))
            if drive_mount_root is not None
            else Path(str(paths.get("drive_mount_root", "/content/drive")))
        )
        under_mount = drive_path == mount_root or mount_root in drive_path.parents
        if drive_path.exists() or (under_mount and mount_root.exists()):
            return drive_path

    return Path(str(paths["local_artifacts_dir"]))


def resolve_cache_dir(config: Mapping[str, Any], override: str | Path | None) -> Path | None:
    """Use the explicit override, else Colab local SSD when its parent exists."""

    if override is not None:
        return Path(override)
    paths = config["paths"]
    colab_cache = paths.get("colab_cache_dir")
    if colab_cache:
        candidate = Path(str(colab_cache))
        if candidate.parent.exists():
            return candidate
    return None


# --------------------------------------------------------------------------- #
# Splitting
# --------------------------------------------------------------------------- #
def stratified_split(
    records: Sequence[ImageRecord],
    fractions: Mapping[str, float],
    *,
    seed: int,
) -> dict[str, list[ImageRecord]]:
    """Deterministically partition records per class into train/val/test."""

    if not set(SPLIT_NAMES).issubset(fractions):
        raise ValueError(f"fractions must define {list(SPLIT_NAMES)}")

    rng = random.Random(seed)
    by_label: dict[int, list[ImageRecord]] = defaultdict(list)
    for record in records:
        by_label[int(record.label)].append(record)

    splits: dict[str, list[ImageRecord]] = {name: [] for name in SPLIT_NAMES}

    for label in sorted(by_label):
        items = list(by_label[label])
        rng.shuffle(items)
        count = len(items)

        if count >= 3:
            n_val = max(1, int(count * float(fractions["val"])))
            n_test = max(1, int(count * float(fractions["test"])))
            while n_val + n_test >= count and (n_val > 1 or n_test > 1):
                if n_val >= n_test and n_val > 1:
                    n_val -= 1
                elif n_test > 1:
                    n_test -= 1
                else:  # pragma: no cover - defensive
                    break
        else:
            n_val = 0
            n_test = 0

        n_train = count - n_val - n_test
        splits["train"].extend(items[:n_train])
        splits["val"].extend(items[n_train : n_train + n_val])
        splits["test"].extend(items[n_train + n_val :])

    for name in SPLIT_NAMES:
        splits[name].sort(key=lambda record: (record.source_split, record.source_index))

    return splits


# --------------------------------------------------------------------------- #
# Audit helpers
# --------------------------------------------------------------------------- #
def _class_balance(records: Sequence[ImageRecord], class_names: Sequence[str]) -> dict[str, Any]:
    counts = Counter(record.label_name for record in records)
    per_class = {name: int(counts.get(name, 0)) for name in class_names}
    total = len(records)
    return {
        "total": total,
        "per_class": per_class,
        "proportions": {
            name: (per_class[name] / total if total else 0.0) for name in class_names
        },
    }


def _dedup_group_payload(result: DedupResult) -> list[dict[str, Any]]:
    payload: list[dict[str, Any]] = []
    for group in result.groups[:DETAIL_LIMIT]:
        payload.append(
            {
                "key": group.key,
                "kept": group.keeper.sample_id,
                "removed": [record.sample_id for record in group.removed],
            }
        )
    return payload


def _leakage_check(
    splits: Mapping[str, Sequence[ImageRecord]],
    *,
    hash_size: int,
    threshold: int,
) -> dict[str, Any]:
    md5_splits: dict[str, set[str]] = defaultdict(set)
    hashes: list[int] = []
    split_of: list[str] = []

    for split_name, records in splits.items():
        for record in records:
            md5_splits[record.md5].add(split_name)
            hashes.append(int(record.phash))
            split_of.append(split_name)

    exact_cross = sum(1 for owners in md5_splits.values() if len(owners) > 1)

    near_cross: list[dict[str, Any]] = []
    near_pairs = find_near_duplicate_pairs(
        hashes,
        threshold=threshold,
        hash_bits=hash_size * hash_size,
    )
    for left, right in near_pairs:
        if split_of[left] != split_of[right]:
            near_cross.append(
                {
                    "left": f"{split_of[left]}:{phash_hex(hashes[left], hash_size)}",
                    "right": f"{split_of[right]}:{phash_hex(hashes[right], hash_size)}",
                }
            )

    return {
        "exact_md5_cross_split": int(exact_cross),
        "near_phash_cross_split": len(near_cross),
        "near_phash_pairs": near_cross[:DETAIL_LIMIT],
        "passed": exact_cross == 0 and not near_cross,
    }


# --------------------------------------------------------------------------- #
# Manifest persistence
# --------------------------------------------------------------------------- #
def _manifest_row(record: ImageRecord, hash_size: int) -> dict[str, Any]:
    return {
        "source_split": record.source_split,
        "source_index": record.source_index,
        "sample_id": record.sample_id,
        "label": record.label,
        "label_name": record.label_name,
        "md5": record.md5,
        "phash": phash_hex(record.phash, hash_size),
        "width": record.width,
        "height": record.height,
        "original_mode": record.original_mode,
    }


def _write_manifest(path: Path, records: Sequence[ImageRecord], hash_size: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for record in records:
            writer.writerow(_manifest_row(record, hash_size))


# --------------------------------------------------------------------------- #
# Phase 1 orchestration
# --------------------------------------------------------------------------- #
@dataclass
class Phase1Result:
    audit: dict[str, Any]
    audit_path: Path
    manifest_paths: dict[str, Path]
    splits: dict[str, list[ImageRecord]]


def run_phase1(
    config: Mapping[str, Any],
    *,
    dataset_source: Any | None = None,
    output_dir: str | Path | None = None,
    cache_dir: str | Path | None = None,
    max_samples: int | None = None,
) -> Phase1Result:
    """Run the full leak-free Phase 1 pipeline and persist manifests + audit."""

    output_root = resolve_output_dir(config, output_dir)
    resolved_cache = resolve_cache_dir(config, cache_dir)

    dedup_config = config["dedup"]
    hash_size = int(dedup_config["phash_hash_size"])
    threshold = int(dedup_config["phash_hamming_threshold"])

    if dataset_source is None:
        source_splits = load_hf_splits(
            str(config["hf_dataset_id"]),
            cache_dir=resolved_cache,
        )
        source_kind = "huggingface"
    else:
        source_splits = normalize_splits(dataset_source)
        source_kind = "injected"

    scan = scan_dataset(
        source_splits,
        canonical_class_names=config["class_names"],
        image_size=int(config["image_size"]),
        max_samples=max_samples,
        phash_hash_size=hash_size,
    )

    # Global ordering guarantees deterministic keep/removal decisions.
    ordered = sorted(scan.records, key=lambda record: (record.source_split, record.source_index))

    md5_result = (
        deduplicate_md5(ordered) if dedup_config.get("md5", True) else DedupResult(kept=list(ordered), groups=[])
    )
    phash_result = (
        deduplicate_phash(
            md5_result.kept,
            hash_size=hash_size,
            threshold=threshold,
        )
        if dedup_config.get("phash", True)
        else DedupResult(kept=list(md5_result.kept), groups=[])
    )

    split_records = stratified_split(
        phash_result.kept,
        config["splits"],
        seed=int(config["seed"]),
    )

    manifest_paths: dict[str, Path] = {}
    for split_name in SPLIT_NAMES:
        manifest_path = output_root / "splits" / f"{split_name}.csv"
        _write_manifest(manifest_path, split_records[split_name], hash_size)
        manifest_paths[split_name] = manifest_path

    clean_total = len(phash_result.kept)
    balance = _class_balance(phash_result.kept, config["class_names"])
    split_payload: dict[str, Any] = {}
    for split_name in SPLIT_NAMES:
        split_balance = _class_balance(split_records[split_name], config["class_names"])
        split_payload[split_name] = {
            "count": split_balance["total"],
            "proportions": (split_balance["total"] / clean_total if clean_total else 0.0),
            "per_class": split_balance["per_class"],
            "per_class_proportions": split_balance["proportions"],
            "manifest": f"splits/{split_name}.csv",
        }

    audit: dict[str, Any] = {
        "phase": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "hf_dataset_id": str(config["hf_dataset_id"]),
            "source_kind": source_kind,
            "image_size": int(config["image_size"]),
            "seed": int(config["seed"]),
            "split_fractions": {name: float(config["splits"][name]) for name in SPLIT_NAMES},
            "dedup": {
                "md5": bool(dedup_config.get("md5", True)),
                "phash": bool(dedup_config.get("phash", True)),
                "hash_size": hash_size,
                "hamming_threshold": threshold,
            },
            "max_samples": max_samples,
            "cache_dir": str(resolved_cache) if resolved_cache is not None else None,
        },
        "label_mapping": dict(scan.label_mapping),
        "source_label_names": scan.source_label_names,
        "raw": {
            "total": scan.raw_total,
            "per_source_split": scan.raw_per_source_split,
            "per_class": scan.raw_per_class,
        },
        "filtering": {
            "corrupted": {
                "count": scan.corrupted_count,
                "samples": scan.corrupted_samples,
            },
            "invalid_mode": {
                "count": scan.invalid_mode_count,
                "modes_seen": scan.invalid_modes_seen,
                "samples": scan.invalid_mode_samples,
            },
            "valid": {
                "total": scan.valid_total,
                "per_class": scan.valid_per_class,
            },
        },
        "deduplication": {
            "exact_md5": {
                "duplicates_removed": md5_result.removed_count,
                "unique": len(md5_result.kept),
                "groups_total": len(md5_result.groups),
                "cross_class_conflicts": sum(1 for group in md5_result.groups if group.cross_label),
                "groups": _dedup_group_payload(md5_result),
            },
            "near_phash": {
                "hash_size": hash_size,
                "hamming_threshold": threshold,
                "bands": min(threshold + 1, hash_size * hash_size),
                "duplicates_removed": phash_result.removed_count,
                "unique": len(phash_result.kept),
                "groups_total": len(phash_result.groups),
                "cross_class_conflicts": sum(1 for group in phash_result.groups if group.cross_label),
                "groups": _dedup_group_payload(phash_result),
            },
            "total_removed": md5_result.removed_count + phash_result.removed_count,
        },
        "class_balance": {
            "post_dedup_total": clean_total,
            "per_class": balance["per_class"],
            "proportions": balance["proportions"],
        },
        "splits": split_payload,
        "leakage_check": _leakage_check(
            split_records,
            hash_size=hash_size,
            threshold=threshold,
        ),
    }

    audit_path = output_root / "reports" / "phase1_data_audit.json"
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(json.dumps(audit, indent=2, sort_keys=False) + "\n", encoding="utf-8")

    return Phase1Result(
        audit=audit,
        audit_path=audit_path,
        manifest_paths=manifest_paths,
        splits=split_records,
    )


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Phase 1: filter, deduplicate (MD5 + pHash), and split the deepfake dataset."
    )
    parser.add_argument("--config", default="configs/dataset.yaml", help="Path to dataset YAML config.")
    parser.add_argument("--output-dir", default=None, help="Artifacts root (Drive or local).")
    parser.add_argument("--cache-dir", default=None, help="Hugging Face cache directory.")
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Cap the number of scanned rows for a deterministic smoke run.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_config(args.config)

    result = run_phase1(
        config,
        output_dir=args.output_dir,
        cache_dir=args.cache_dir,
        max_samples=args.max_samples,
    )

    audit = result.audit
    summary = {
        "raw_total": audit["raw"]["total"],
        "filtered_valid": audit["filtering"]["valid"]["total"],
        "corrupted": audit["filtering"]["corrupted"]["count"],
        "invalid_mode": audit["filtering"]["invalid_mode"]["count"],
        "md5_duplicates_removed": audit["deduplication"]["exact_md5"]["duplicates_removed"],
        "phash_duplicates_removed": audit["deduplication"]["near_phash"]["duplicates_removed"],
        "clean_total": audit["class_balance"]["post_dedup_total"],
        "class_balance": audit["class_balance"]["per_class"],
        "splits": {name: audit["splits"][name]["count"] for name in SPLIT_NAMES},
        "leakage_check_passed": audit["leakage_check"]["passed"],
        "audit_report": str(result.audit_path),
        "manifests": {name: str(path) for name, path in result.manifest_paths.items()},
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
