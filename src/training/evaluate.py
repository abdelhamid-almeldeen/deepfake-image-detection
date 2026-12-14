"""Held-out test set evaluation, FP/FN error analysis, and curated sample export.

Phase 3 evaluates stripped ``*_inference.pt`` checkpoints sequentially on the
identical held-out ``splits/test.csv`` manifest using each checkpoint's embedded
normalization metadata, persists ``reports/test_benchmark_report.json`` and
per-model confusion matrix PNGs, and exports balanced ``256x256`` RGB curated
samples into ``samples/`` for offline local demos.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import random
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from PIL import Image, ImageDraw, ImageFont
from torch.utils.data import DataLoader

from src.data.hf_loader import (
    decode_image,
    load_hf_splits,
    normalize_splits,
    standardize_image,
)
from src.data.splits import load_config, resolve_cache_dir, resolve_output_dir
from src.data.transforms import build_eval_transform
from src.models import factory
from src.training.metrics import compute_metrics
from src.training.train import (
    AmpState,
    ManifestDataset,
    _atomic_json_save,
    _autocast,
    _make_loader,
    resolve_amp,
    resolve_device,
)

MANIFEST_REQUIRED_COLUMNS = ("source_split", "source_index", "label", "label_name")


@dataclass(frozen=True)
class _TestRow:
    sample_id: str
    source_split: str
    source_index: int
    label: int
    label_name: str


def _resolve_dataset_config(dataset_config: Mapping[str, Any] | str | Path) -> dict[str, Any]:
    if isinstance(dataset_config, (str, Path)):
        return load_config(dataset_config)
    if not isinstance(dataset_config, Mapping):
        raise ValueError("dataset_config must be a mapping or a YAML path.")
    return dict(dataset_config)


def _read_test_manifest_rows(
    manifest_path: Path,
    *,
    max_samples: int | None = None,
) -> list[_TestRow]:
    if not manifest_path.exists():
        raise FileNotFoundError(f"Held-out test manifest not found: {manifest_path}")
    if max_samples is not None and max_samples <= 0:
        raise ValueError("max_test_samples must be a positive integer when provided.")

    rows: list[_TestRow] = []
    with manifest_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"Test manifest {manifest_path} has no header.")
        missing = set(MANIFEST_REQUIRED_COLUMNS) - set(reader.fieldnames)
        if missing:
            raise ValueError(
                f"Test manifest {manifest_path} is missing required columns {sorted(missing)}."
            )
        for row in reader:
            if max_samples is not None and len(rows) >= max_samples:
                break
            label = int(row["label"])
            if label not in (0, 1):
                raise ValueError(
                    f"Manifest row {row.get('sample_id')!r} has non-binary label {label}."
                )
            source_split = str(row["source_split"])
            source_index = int(row["source_index"])
            sample_id = str(row.get("sample_id") or f"{source_split}:{source_index}")
            label_name = str(row["label_name"]).strip()
            expected_label_name = factory.CLASS_NAMES[label]
            if label_name != expected_label_name:
                raise ValueError(
                    f"Manifest row {sample_id!r} has inconsistent label={label} and "
                    f"label_name={label_name!r}; expected {expected_label_name!r}."
                )
            rows.append(
                _TestRow(
                    sample_id=sample_id,
                    source_split=source_split,
                    source_index=source_index,
                    label=label,
                    label_name=label_name,
                )
            )
    if not rows:
        raise ValueError(f"Test manifest {manifest_path} contains no rows.")
    return rows


def _resolve_checkpoint_targets(
    checkpoints_dir: Path,
    *,
    models: Sequence[str] | None = None,
    checkpoints: Sequence[str | Path] | None = None,
) -> list[tuple[str | None, Path]]:
    if models and checkpoints:
        raise ValueError("Cannot specify both 'models' and 'checkpoints'; provide one or neither.")

    if checkpoints:
        targets: list[tuple[str | None, Path]] = []
        seen_paths: set[Path] = set()
        for raw_path in checkpoints:
            resolved = Path(raw_path)
            if not resolved.exists():
                raise FileNotFoundError(f"Inference checkpoint not found: {resolved}")
            if resolved not in seen_paths:
                seen_paths.add(resolved)
                targets.append((None, resolved))
        return targets

    if models:
        targets = []
        seen_names: set[str] = set()
        for identifier in models:
            spec = factory.lookup_spec(identifier)
            if spec.short_name in seen_names:
                continue
            seen_names.add(spec.short_name)
            candidate = checkpoints_dir / f"{spec.short_name}_inference.pt"
            if not candidate.exists():
                raise FileNotFoundError(
                    f"Requested inference checkpoint for {spec.short_name!r} was not found at {candidate}."
                )
            targets.append((spec.short_name, candidate))
        return targets

    discovered: list[tuple[str | None, Path]] = []
    for spec in factory.MODEL_SPECS.values():
        candidate = checkpoints_dir / f"{spec.short_name}_inference.pt"
        if candidate.exists():
            discovered.append((spec.short_name, candidate))

    if not discovered:
        raise FileNotFoundError(
            f"No inference checkpoints (*_inference.pt) found in {checkpoints_dir}."
        )
    return discovered


def _predict_probabilities(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    amp: AmpState,
) -> list[float]:
    model.eval()
    probabilities: list[float] = []
    with torch.no_grad():
        for inputs, _targets in loader:
            inputs = inputs.to(device, non_blocking=device.type == "cuda")
            with _autocast(device, amp):
                logits = model(inputs)
            batch_probs = torch.softmax(logits.float(), dim=1)[:, 1]
            probabilities.extend(float(value) for value in batch_probs.detach().cpu().tolist())
    return probabilities


def _build_error_analysis(
    manifest_rows: Sequence[_TestRow],
    prob_fakes: Sequence[float],
    *,
    threshold: float = 0.5,
    top_errors: int = 20,
) -> dict[str, Any]:
    false_positives: list[dict[str, Any]] = []
    false_negatives: list[dict[str, Any]] = []

    for row, prob_fake_raw in zip(manifest_rows, prob_fakes):
        prob_fake = float(prob_fake_raw)
        prob_real = float(1.0 - prob_fake)
        predicted_label = 1 if prob_fake >= threshold else 0
        if row.label == predicted_label:
            continue

        record = {
            "sample_id": row.sample_id,
            "source_split": row.source_split,
            "source_index": row.source_index,
            "true_label": row.label,
            "true_label_name": row.label_name,
            "predicted_label": predicted_label,
            "predicted_label_name": factory.CLASS_NAMES[predicted_label],
            "prob_real": prob_real,
            "prob_fake": prob_fake,
            "confidence": prob_fake if predicted_label == 1 else prob_real,
        }
        if row.label == 0:
            false_positives.append(record)
        else:
            false_negatives.append(record)

    false_positives.sort(key=lambda item: (-item["prob_fake"], item["sample_id"]))
    false_negatives.sort(key=lambda item: (-item["prob_real"], item["sample_id"]))

    fp_count = len(false_positives)
    fn_count = len(false_negatives)
    total_errors = fp_count + fn_count
    support = len(manifest_rows)

    return {
        "false_positives_count": fp_count,
        "false_negatives_count": fn_count,
        "total_errors": total_errors,
        "error_rate": float(total_errors / support) if support else 0.0,
        "high_confidence_fp": false_positives[:top_errors],
        "high_confidence_fn": false_negatives[:top_errors],
    }


def _build_cross_model_error_analysis(
    manifest_rows: Sequence[_TestRow],
    per_model_preds: Mapping[str, Sequence[int]],
    *,
    top_errors: int = 20,
) -> dict[str, Any] | None:
    model_names = list(per_model_preds)
    if len(model_names) < 2:
        return None

    shared_error_ids: list[str] = []
    unique_error_ids: dict[str, list[str]] = {name: [] for name in model_names}

    for idx, row in enumerate(manifest_rows):
        misclassified_by = [
            name for name in model_names if per_model_preds[name][idx] != row.label
        ]
        if len(misclassified_by) == len(model_names):
            shared_error_ids.append(row.sample_id)
        elif len(misclassified_by) == 1:
            unique_error_ids[misclassified_by[0]].append(row.sample_id)

    return {
        "models_compared": model_names,
        "shared_errors_count": len(shared_error_ids),
        "shared_error_sample_ids": shared_error_ids[:top_errors],
        "model_unique_errors": {
            name: {
                "count": len(ids),
                "sample_ids": ids[:top_errors],
            }
            for name, ids in unique_error_ids.items()
        },
    }


def _atomic_write_png(output_path: Path, write_fn: Callable[[Path], None]) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(".png.tmp")
    write_fn(tmp_path)
    os.replace(tmp_path, output_path)
    return output_path


def _render_confusion_matrix_pillow(
    matrix: Sequence[Sequence[int]],
    *,
    short_name: str,
    metrics: Mapping[str, Any],
    output_path: Path,
) -> None:
    width, height = 640, 520
    image = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()

    title = f"{short_name} — Held-Out Test Confusion Matrix"
    subtitle = (
        f"Acc: {metrics['accuracy']:.4f} | F1: {metrics['f1']:.4f} | "
        f"ROC-AUC: {metrics['roc_auc']:.4f}"
    )
    draw.text((28, 22), title, fill=(15, 23, 42), font=font)
    draw.text((28, 44), subtitle, fill=(71, 85, 105), font=font)

    grid_left, grid_top = 150, 120
    cell_size = 175
    class_names = factory.CLASS_NAMES

    draw.text((grid_left + cell_size - 45, 86), "Predicted label", fill=(30, 41, 59), font=font)
    draw.text((24, grid_top + cell_size - 10), "True label", fill=(30, 41, 59), font=font)

    for col_idx, name in enumerate(class_names):
        cx = grid_left + col_idx * cell_size + cell_size // 2 - 14
        draw.text((cx, grid_top - 20), name, fill=(30, 41, 59), font=font)

    for row_idx, name in enumerate(class_names):
        row_total = max(1, sum(int(v) for v in matrix[row_idx]))
        cy = grid_top + row_idx * cell_size + cell_size // 2 - 6
        draw.text((100, cy), name, fill=(30, 41, 59), font=font)

        for col_idx in range(2):
            count = int(matrix[row_idx][col_idx])
            ratio = count / row_total
            # Interpolate cleanly from soft ice-blue to deep slate-blue.
            r = int(239 - ratio * 202)
            g = int(246 - ratio * 147)
            b = int(255 - ratio * 52)
            x0 = grid_left + col_idx * cell_size
            y0 = grid_top + row_idx * cell_size
            x1 = x0 + cell_size
            y1 = y0 + cell_size
            draw.rectangle([x0, y0, x1, y1], fill=(r, g, b), outline=(148, 163, 184), width=2)

            text_color = (255, 255, 255) if ratio >= 0.55 else (15, 23, 42)
            count_text = f"{count}"
            pct_text = f"({ratio * 100:.1f}%)"
            draw.text((x0 + cell_size // 2 - 14, y0 + cell_size // 2 - 16), count_text, fill=text_color, font=font)
            draw.text((x0 + cell_size // 2 - 22, y0 + cell_size // 2 + 4), pct_text, fill=text_color, font=font)

    _atomic_write_png(output_path, lambda tmp_path: image.save(tmp_path, format="PNG"))


def _render_confusion_matrix_png(
    matrix: Sequence[Sequence[int]],
    *,
    short_name: str,
    metrics: Mapping[str, Any],
    output_path: Path,
) -> Path:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        _render_confusion_matrix_pillow(
            matrix,
            short_name=short_name,
            metrics=metrics,
            output_path=output_path,
        )
        return output_path

    max_val = max((max(int(v) for v in row) for row in matrix), default=1) or 1
    fig, ax = plt.subplots(figsize=(5.5, 4.5), dpi=150)
    try:
        im = ax.imshow(
            matrix,
            interpolation="nearest",
            cmap="Blues",
            vmin=0,
            vmax=max_val,
        )
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        ticks = [0, 1]
        ax.set_xticks(ticks, labels=list(factory.CLASS_NAMES))
        ax.set_yticks(ticks, labels=list(factory.CLASS_NAMES))
        ax.set_xlabel("Predicted label")
        ax.set_ylabel("True label")
        ax.set_title(
            f"{short_name}\nAcc {metrics['accuracy']:.4f} | ROC-AUC {metrics['roc_auc']:.4f}"
        )

        for r_idx in range(2):
            row_total = max(1, sum(int(v) for v in matrix[r_idx]))
            for c_idx in range(2):
                val = int(matrix[r_idx][c_idx])
                color = "white" if val > max_val * 0.55 else "black"
                ax.text(
                    c_idx,
                    r_idx,
                    f"{val}\n({100.0 * val / row_total:.1f}%)",
                    ha="center",
                    va="center",
                    color=color,
                )

        fig.tight_layout()
        return _atomic_write_png(
            output_path,
            lambda tmp_path: fig.savefig(tmp_path, format="png", dpi=150),
        )
    finally:
        plt.close(fig)


def _pick_class_mix(
    challenging: list[int],
    clear: list[int],
    quota: int,
) -> list[int]:
    if quota <= 0:
        return []
    want_challenging = min(len(challenging), quota // 2)
    want_clear = min(len(clear), quota - want_challenging)
    selected = challenging[:want_challenging] + clear[:want_clear]
    if len(selected) < quota:
        remaining = challenging[want_challenging:] + clear[want_clear:]
        selected.extend(remaining[: quota - len(selected)])
    return selected


def _export_curated_samples(
    manifest_rows: Sequence[_TestRow],
    splits: Mapping[str, Any],
    per_model_probs: Mapping[str, Sequence[float]],
    per_model_preds: Mapping[str, Sequence[int]],
    samples_dir: Path,
    *,
    num_samples: int,
    seed: int,
) -> tuple[dict[str, Any], Path]:
    samples_dir.mkdir(parents=True, exist_ok=True)
    for stale in samples_dir.glob("*.png"):
        stale.unlink()

    model_names = list(per_model_probs)
    buckets: dict[int, dict[str, list[int]]] = {
        0: {"challenging": [], "clear": []},
        1: {"challenging": [], "clear": []},
    }
    row_category: dict[int, str] = {}

    for idx, row in enumerate(manifest_rows):
        is_challenging = any(
            per_model_preds[name][idx] != row.label for name in model_names
        )
        category = "challenging" if is_challenging else "clear"
        row_category[idx] = category
        buckets[row.label][category].append(idx)

    rng = random.Random(int(seed))
    for label in (0, 1):
        for category in ("challenging", "clear"):
            buckets[label][category].sort(key=lambda idx: (manifest_rows[idx].sample_id, idx))
            rng.shuffle(buckets[label][category])

    real_avail = len(buckets[0]["challenging"]) + len(buckets[0]["clear"])
    fake_avail = len(buckets[1]["challenging"]) + len(buckets[1]["clear"])
    target_total = min(int(num_samples), len(manifest_rows))

    quota_real = min(real_avail, target_total - (target_total // 2))
    quota_fake = min(fake_avail, target_total - quota_real)
    if quota_real + quota_fake < target_total:
        extra = target_total - (quota_real + quota_fake)
        if real_avail > quota_real:
            quota_real = min(real_avail, quota_real + extra)
        elif fake_avail > quota_fake:
            quota_fake = min(fake_avail, quota_fake + extra)

    selected_indices = (
        _pick_class_mix(buckets[0]["challenging"], buckets[0]["clear"], quota_real)
        + _pick_class_mix(buckets[1]["challenging"], buckets[1]["clear"], quota_fake)
    )

    counters = {0: 0, 1: 0}
    exported: list[dict[str, Any]] = []

    for idx in selected_indices:
        row = manifest_rows[idx]
        counters[row.label] += 1
        sample_stem = f"{row.label_name}_{counters[row.label]:03d}"
        filename = f"{sample_stem}.png"

        raw_item = splits[row.source_split][row.source_index]
        payload = raw_item.get("image") if isinstance(raw_item, Mapping) else raw_item
        _raw_bytes, decoded, error = decode_image(payload)
        if error is not None or decoded is None:
            raise ValueError(
                f"Unable to decode curated test sample {row.sample_id}: {error or 'unknown error'}"
            )
        standardized = standardize_image(decoded, image_size=factory.IMAGE_SIZE)

        target_path = samples_dir / filename
        _atomic_write_png(
            target_path,
            lambda tmp_path: standardized.save(tmp_path, format="PNG"),
        )

        predictions = {}
        for name in model_names:
            prob_fake = float(per_model_probs[name][idx])
            pred_label = int(per_model_preds[name][idx])
            predictions[name] = {
                "predicted_label": pred_label,
                "predicted_label_name": factory.CLASS_NAMES[pred_label],
                "prob_real": round(1.0 - prob_fake, 6),
                "prob_fake": round(prob_fake, 6),
                "correct": pred_label == row.label,
            }

        exported.append(
            {
                "id": sample_stem,
                "sample_id": row.sample_id,
                "label": row.label,
                "label_name": row.label_name,
                "filename": filename,
                "width": factory.IMAGE_SIZE,
                "height": factory.IMAGE_SIZE,
                "category": row_category[idx],
                "predictions": predictions,
            }
        )

    index_payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "count": len(exported),
        "samples": exported,
    }
    index_path = samples_dir / "index.json"
    _atomic_json_save(index_payload, index_path)
    return index_payload, index_path


def _release_device_memory(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda" and torch.cuda.is_available():  # pragma: no cover - GPU only
        torch.cuda.empty_cache()
    elif (
        device.type == "mps"
        and hasattr(torch, "mps")
        and hasattr(torch.mps, "empty_cache")
    ):  # pragma: no cover - MPS only
        torch.mps.empty_cache()


def evaluate_models(
    dataset_config: Mapping[str, Any] | str | Path,
    *,
    dataset_source: Any | None = None,
    splits_dir: str | Path | None = None,
    checkpoints_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
    cache_dir: str | Path | None = None,
    models: Sequence[str] | None = None,
    checkpoints: Sequence[str | Path] | None = None,
    batch_size: int = 64,
    num_samples: int = 12,
    top_errors: int = 20,
    max_test_samples: int | None = None,
    num_workers: int | None = None,
    device: str | torch.device | None = None,
) -> dict[str, Any]:
    """Evaluate stripped inference checkpoints sequentially on ``splits/test.csv``."""

    if int(batch_size) < 1:
        raise ValueError("--batch-size must be at least 1.")
    if int(num_samples) < 0:
        raise ValueError("--num-samples must be non-negative.")
    if int(top_errors) < 1:
        raise ValueError("--top-errors must be at least 1.")

    dataset_cfg = _resolve_dataset_config(dataset_config)
    seed = int(dataset_cfg.get("seed", 42))
    resolved_device = resolve_device(device)
    amp = resolve_amp(resolved_device, "auto")

    output_root = Path(output_dir) if output_dir is not None else None
    if output_root is None:
        if isinstance(dataset_cfg.get("paths"), Mapping):
            output_root = resolve_output_dir(dataset_cfg, None)
        else:
            output_root = Path("artifacts")

    resolved_splits = Path(splits_dir) if splits_dir is not None else output_root / "splits"
    resolved_checkpoints = (
        Path(checkpoints_dir) if checkpoints_dir is not None else output_root / "checkpoints"
    )
    if cache_dir is not None:
        resolved_cache: Path | None = Path(cache_dir)
    elif dataset_source is None:
        resolved_cache = resolve_cache_dir(dataset_cfg, None)
    else:
        resolved_cache = None

    targets = _resolve_checkpoint_targets(
        resolved_checkpoints,
        models=models,
        checkpoints=checkpoints,
    )

    test_manifest_path = resolved_splits / "test.csv"
    manifest_rows = _read_test_manifest_rows(
        test_manifest_path,
        max_samples=max_test_samples,
    )
    true_labels = [row.label for row in manifest_rows]

    if dataset_source is None:
        dataset_source = load_hf_splits(
            str(dataset_cfg["hf_dataset_id"]),
            cache_dir=resolved_cache,
        )
    splits = normalize_splits(dataset_source)

    effective_workers = (
        int(num_workers)
        if num_workers is not None
        else (4 if resolved_device.type == "cuda" else 0)
    )
    reports_dir = output_root / "reports"
    samples_dir = output_root / "samples"

    models_report: dict[str, Any] = {}
    comparison_table: list[dict[str, Any]] = []
    confusion_matrix_plots: dict[str, Path] = {}
    per_model_probs: dict[str, list[float]] = {}
    per_model_preds: dict[str, list[int]] = {}

    for expected_short_name, checkpoint_path in targets:
        started = time.perf_counter()
        model, metadata = factory.load_inference_checkpoint(
            checkpoint_path,
            map_location=resolved_device,
        )
        short_name = str(metadata["short_name"])
        if expected_short_name is not None and short_name != expected_short_name:
            raise ValueError(
                f"Checkpoint {checkpoint_path} short_name {short_name!r} does not match "
                f"expected {expected_short_name!r}."
            )
        if short_name in models_report:
            raise ValueError(f"Duplicate evaluation checkpoint for model {short_name!r}.")

        eval_transform = build_eval_transform(
            metadata["mean"],
            metadata["std"],
            image_size=factory.IMAGE_SIZE,
        )
        test_dataset = ManifestDataset(
            test_manifest_path,
            splits,
            eval_transform,
            max_samples=max_test_samples,
        )
        test_loader = _make_loader(
            test_dataset,
            batch_size=int(batch_size),
            shuffle=False,
            num_workers=effective_workers,
            seed=seed,
            pin_memory=resolved_device.type == "cuda",
        )

        prob_fakes = _predict_probabilities(model, test_loader, resolved_device, amp)
        metrics = compute_metrics(true_labels, prob_fakes)
        threshold = float(metrics["threshold"])
        preds = [1 if prob >= threshold else 0 for prob in prob_fakes]

        error_analysis = _build_error_analysis(
            manifest_rows,
            prob_fakes,
            threshold=threshold,
            top_errors=int(top_errors),
        )
        cm_plot_path = _render_confusion_matrix_png(
            metrics["confusion_matrix"],
            short_name=short_name,
            metrics=metrics,
            output_path=reports_dir / f"confusion_matrix_{short_name}.png",
        )
        elapsed = time.perf_counter() - started

        print(
            f"[EVAL] {short_name} | acc={metrics['accuracy']:.4f} | "
            f"f1={metrics['f1']:.4f} | roc_auc={metrics['roc_auc']:.4f} | "
            f"fp={error_analysis['false_positives_count']} | "
            f"fn={error_analysis['false_negatives_count']} | {elapsed:.1f}s",
            flush=True,
        )

        models_report[short_name] = {
            "short_name": short_name,
            "model_name": str(metadata["model_name"]),
            "image_size": int(metadata.get("image_size", factory.IMAGE_SIZE)),
            "checkpoint": checkpoint_path.name,
            "best_val_roc_auc": metadata.get("best_val_roc_auc"),
            "best_epoch": metadata.get("best_epoch"),
            "metrics": metrics,
            "confusion_matrix_plot": cm_plot_path.name,
            "error_analysis": error_analysis,
        }
        comparison_table.append(
            {
                "short_name": short_name,
                "model_name": str(metadata["model_name"]),
                "accuracy": float(metrics["accuracy"]),
                "precision": float(metrics["precision"]),
                "recall": float(metrics["recall"]),
                "f1": float(metrics["f1"]),
                "roc_auc": float(metrics["roc_auc"]),
                "false_positives": int(error_analysis["false_positives_count"]),
                "false_negatives": int(error_analysis["false_negatives_count"]),
            }
        )
        confusion_matrix_plots[short_name] = cm_plot_path
        per_model_probs[short_name] = prob_fakes
        per_model_preds[short_name] = preds

        del model, test_loader, test_dataset
        _release_device_memory(resolved_device)

    comparison_table.sort(key=lambda row: (-row["roc_auc"], row["short_name"]))
    best_model = comparison_table[0]["short_name"]

    cross_model_errors = _build_cross_model_error_analysis(
        manifest_rows,
        per_model_preds,
        top_errors=int(top_errors),
    )

    report = {
        "phase": 3,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset_id": str(dataset_cfg["hf_dataset_id"]),
        "split": "test",
        "test_samples_count": len(manifest_rows),
        "class_names": list(factory.CLASS_NAMES),
        "models": models_report,
        "comparison_table": comparison_table,
        "best_model_by_roc_auc": best_model,
        "cross_model_error_analysis": cross_model_errors,
    }
    report_path = reports_dir / "test_benchmark_report.json"
    _atomic_json_save(report, report_path)

    samples_index, samples_index_path = _export_curated_samples(
        manifest_rows,
        splits,
        per_model_probs,
        per_model_preds,
        samples_dir,
        num_samples=int(num_samples),
        seed=seed,
    )

    return {
        "report": report,
        "report_path": report_path,
        "samples_index": samples_index,
        "samples_index_path": samples_index_path,
        "confusion_matrix_plots": confusion_matrix_plots,
        "device": str(resolved_device),
        "amp": amp.name,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Phase 3: evaluate stripped inference checkpoints on held-out test.csv."
    )
    parser.add_argument(
        "--dataset-config",
        default="configs/dataset.yaml",
        help="Path to configs/dataset.yaml.",
    )
    parser.add_argument("--splits-dir", default=None, help="Directory containing test.csv.")
    parser.add_argument(
        "--checkpoints-dir",
        default=None,
        help="Directory containing <short_name>_inference.pt files.",
    )
    parser.add_argument("--output-dir", default=None, help="Artifacts root for reports/samples.")
    parser.add_argument("--cache-dir", default=None, help="Hugging Face cache (Colab local SSD).")
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Subset of architectures to evaluate (short_name or timm model_name).",
    )
    parser.add_argument(
        "--checkpoints",
        nargs="+",
        default=None,
        help="Explicit paths to *_inference.pt checkpoints.",
    )
    parser.add_argument("--batch-size", type=int, default=64, help="Evaluation batch size.")
    parser.add_argument(
        "--num-samples",
        type=int,
        default=12,
        help="Number of curated test sample PNGs to export (default: 12).",
    )
    parser.add_argument(
        "--top-errors",
        type=int,
        default=20,
        help="Maximum high-confidence FP/FN entries per model (default: 20).",
    )
    parser.add_argument("--max-test-samples", type=int, default=None, help="Smoke-run cap.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    dataset_config = load_config(args.dataset_config)

    result = evaluate_models(
        dataset_config,
        splits_dir=args.splits_dir,
        checkpoints_dir=args.checkpoints_dir,
        output_dir=args.output_dir,
        cache_dir=args.cache_dir,
        models=args.models,
        checkpoints=args.checkpoints,
        batch_size=args.batch_size,
        num_samples=args.num_samples,
        top_errors=args.top_errors,
        max_test_samples=args.max_test_samples,
    )

    report = result["report"]
    print(
        json.dumps(
            {
                "phase": report["phase"],
                "device": result["device"],
                "amp": result["amp"],
                "test_samples_count": report["test_samples_count"],
                "models": list(report["models"]),
                "best_model_by_roc_auc": report["best_model_by_roc_auc"],
                "report_path": str(result["report_path"]),
                "samples_index_path": str(result["samples_index_path"]),
                "curated_samples_count": result["samples_index"]["count"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
