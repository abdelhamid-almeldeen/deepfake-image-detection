"""Unified Phase 2 training CLI for the three locked deepfake classifiers.

Implements the project protocol literally: 2-class cross-entropy with
``label_smoothing=0.05``, ``AdamW``, cosine annealing with a one-epoch linear
warmup, automatic mixed precision (``bf16`` on L4/A100, ``fp16`` + scaler on
T4/older CUDA, safe ``float32`` on CPU/MPS), gradient accumulation, early
stopping on ``val_roc_auc``, and atomically persisted resumable checkpoints.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader, Dataset

from src.data.hf_loader import decode_image, load_hf_splits, normalize_splits
from src.data.splits import load_config, resolve_cache_dir, resolve_output_dir
from src.data.transforms import build_eval_transform, build_train_transform
from src.models import factory
from src.training.export import _atomic_torch_save, export_inference_checkpoint
from src.training.metrics import compute_metrics

TRAINING_DEFAULTS: dict[str, Any] = {
    "epochs": 10,
    "batch_size": 64,
    "grad_accum_steps": 1,
    "lr": 1.0e-4,
    "weight_decay": 5.0e-2,
    "warmup_epochs": 1,
    "label_smoothing": 0.05,
    "early_stopping_patience": 3,
    "early_stopping_metric": "val_roc_auc",
    "mixed_precision": "auto",
    "num_workers": 4,
    "seed": 42,
}

MAX_EPOCHS = 10
MANIFEST_REQUIRED_COLUMNS = ("source_split", "source_index", "label", "label_name")


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
def _normalize_train_config(raw: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        raise ValueError("Training config must be a YAML mapping.")

    model_name = str(raw.get("model_name", "")).strip()
    if not model_name:
        raise ValueError("Training config requires 'model_name'.")
    spec = factory.lookup_spec(model_name)

    short_name = str(raw.get("short_name", spec.short_name)).strip()
    if short_name != spec.short_name:
        raise ValueError(
            f"Config short_name {short_name!r} does not match locked model {spec.short_name!r}."
        )

    image_size = int(raw.get("image_size", factory.IMAGE_SIZE))
    if image_size != factory.IMAGE_SIZE:
        raise ValueError(
            f"Locked input resolution is {factory.IMAGE_SIZE}; got {image_size}."
        )
    num_classes = int(raw.get("num_classes", factory.NUM_CLASSES))
    if num_classes != factory.NUM_CLASSES:
        raise ValueError(f"Locked binary classification requires num_classes=2; got {num_classes}.")

    training_input = raw.get("training") or {}
    if not isinstance(training_input, Mapping):
        raise ValueError("'training' must be a mapping.")
    training = {**TRAINING_DEFAULTS, **dict(training_input)}

    training["epochs"] = int(training["epochs"])
    training["batch_size"] = int(training["batch_size"])
    training["grad_accum_steps"] = int(training["grad_accum_steps"])
    training["warmup_epochs"] = int(training["warmup_epochs"])
    training["early_stopping_patience"] = int(training["early_stopping_patience"])
    training["num_workers"] = int(training["num_workers"])
    training["seed"] = int(training["seed"])
    training["lr"] = float(training["lr"])
    training["weight_decay"] = float(training["weight_decay"])
    training["label_smoothing"] = float(training["label_smoothing"])

    if not 1 <= training["epochs"] <= MAX_EPOCHS:
        raise ValueError(f"training.epochs must be within [1, {MAX_EPOCHS}].")
    if training["batch_size"] < 1:
        raise ValueError("training.batch_size must be at least 1.")
    if training["grad_accum_steps"] < 1:
        raise ValueError("training.grad_accum_steps must be at least 1.")
    if training["warmup_epochs"] < 0:
        raise ValueError("training.warmup_epochs must be non-negative.")
    if training["early_stopping_patience"] < 1:
        raise ValueError("training.early_stopping_patience must be at least 1.")
    if training["num_workers"] < 0:
        raise ValueError("training.num_workers must be non-negative.")
    if training["lr"] <= 0:
        raise ValueError("training.lr must be positive.")
    if training["weight_decay"] < 0:
        raise ValueError("training.weight_decay must be non-negative.")
    if not 0.0 <= training["label_smoothing"] < 1.0:
        raise ValueError("training.label_smoothing must be within [0, 1).")
    if training["early_stopping_metric"] != "val_roc_auc":
        raise ValueError("Only early stopping on 'val_roc_auc' is supported.")
    if training["mixed_precision"] not in {"auto", "bf16", "fp16", "fp32", "off"}:
        raise ValueError(
            "training.mixed_precision must be one of auto, bf16, fp16, fp32, off."
        )

    augmentation = raw.get("augmentation")
    if augmentation is not None and not isinstance(augmentation, Mapping):
        raise ValueError("'augmentation' must be a mapping when provided.")

    normalized = dict(raw)
    normalized.update(
        {
            "model_name": spec.model_name,
            "short_name": spec.short_name,
            "pretrained": bool(raw.get("pretrained", True)),
            "image_size": factory.IMAGE_SIZE,
            "num_classes": factory.NUM_CLASSES,
            "training": training,
            "augmentation": dict(augmentation) if augmentation is not None else {},
        }
    )
    return normalized


def load_train_config(path: str | Path) -> dict[str, Any]:
    """Load and validate a Phase 2 ``configs/train_*.yaml`` file."""

    with Path(path).open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    return _normalize_train_config(raw)


# --------------------------------------------------------------------------- #
# Reproducibility / device / AMP
# --------------------------------------------------------------------------- #
def set_seed(seed: int) -> None:
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    os.environ["PYTHONHASHSEED"] = str(seed)


def resolve_device(device: str | torch.device | None = None) -> torch.device:
    if device is not None:
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@dataclass(frozen=True)
class AmpState:
    name: str
    dtype: torch.dtype
    enabled: bool
    scaler: torch.amp.GradScaler | None


def _cuda_native_bf16_supported(device: torch.device) -> bool:
    """Return True only when hardware-native BF16 is available (Ampere+ / SM >= 8.0).

    PyTorch 2.3+ ``torch.cuda.is_bf16_supported()`` defaults to
    ``including_emulation=True``, which returns ``True`` on Tesla T4 (SM 7.5)
    where cuDNN lacks BF16 depthwise-conv engines (e.g. ConvNeXt 7x7 conv_dw).
    """
    try:
        supported = bool(torch.cuda.is_bf16_supported(including_emulation=False))
    except TypeError:
        supported = bool(torch.cuda.is_bf16_supported())
    if not supported:
        return False
    try:
        major, _minor = torch.cuda.get_device_capability(device)
    except Exception:
        return True
    return major >= 8


def resolve_amp(device: torch.device, requested: str = "auto") -> AmpState:
    """Resolve the automatic mixed-precision strategy for the active device."""

    requested = str(requested).lower()
    if requested in {"fp32", "off"}:
        return AmpState("fp32", torch.float32, False, None)

    if device.type == "cuda":
        bf16_supported = _cuda_native_bf16_supported(device)
        if requested == "bf16" and not bf16_supported:
            requested = "auto"
        if requested == "bf16" or (requested == "auto" and bf16_supported):
            return AmpState("bf16", torch.bfloat16, True, None)
        scaler = torch.amp.GradScaler("cuda")
        return AmpState("fp16", torch.float16, True, scaler)

    # CPU and MPS: float32 is the only reliable path and avoids GradScaler warnings.
    return AmpState("fp32", torch.float32, False, None)


def _autocast(device: torch.device, amp: AmpState):
    return torch.amp.autocast(
        device_type=device.type,
        dtype=amp.dtype,
        enabled=amp.enabled,
    )


# --------------------------------------------------------------------------- #
# Manifest-backed dataset
# --------------------------------------------------------------------------- #
class ManifestDataset(Dataset):
    """Reload exact Phase 1 rows by ``(source_split, source_index)``.

    The dataset stores compact parallel tuples/NumPy arrays plus the injected
    split mapping, avoiding per-row Python dicts and fork CoW memory bloat when
    using ``DataLoader(num_workers > 0)``.
    """

    def __init__(
        self,
        manifest_path: str | Path,
        splits: Mapping[str, Any],
        transform: Any,
        *,
        max_samples: int | None = None,
    ) -> None:
        manifest_path = Path(manifest_path)
        if not manifest_path.exists():
            raise FileNotFoundError(f"Split manifest not found: {manifest_path}")
        if max_samples is not None and max_samples <= 0:
            raise ValueError("max_samples must be a positive integer when provided.")

        self.manifest_path = manifest_path
        self._splits = dict(splits)
        self._transform = transform
        split_lengths = {name: len(source) for name, source in self._splits.items()}

        source_splits: list[str] = []
        source_indices: list[int] = []
        labels: list[int] = []

        with manifest_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None:
                raise ValueError(f"Split manifest {manifest_path} has no header.")
            missing = set(MANIFEST_REQUIRED_COLUMNS) - set(reader.fieldnames)
            if missing:
                raise ValueError(
                    f"Split manifest {manifest_path} is missing required columns {sorted(missing)}."
                )

            for row in reader:
                if max_samples is not None and len(labels) >= max_samples:
                    break
                split_name = sys.intern(str(row["source_split"]))
                if split_name not in split_lengths:
                    raise KeyError(
                        f"Dataset source has no split {split_name!r} required by "
                        f"{self.manifest_path}."
                    )
                source_index = int(row["source_index"])
                split_len = split_lengths[split_name]
                if source_index < 0 or source_index >= split_len:
                    raise IndexError(
                        f"Manifest row {row.get('sample_id')!r} has out-of-bounds "
                        f"source_index={source_index} for split {split_name!r} "
                        f"(len={split_len})."
                    )
                label = int(row["label"])
                if label not in (0, 1):
                    raise ValueError(
                        f"Manifest row {row.get('sample_id')!r} has non-binary label {label}."
                    )
                source_splits.append(split_name)
                source_indices.append(source_index)
                labels.append(label)

        if not labels:
            raise ValueError(f"Split manifest {manifest_path} contains no rows.")

        self._source_splits: tuple[str, ...] = tuple(source_splits)
        self._source_indices: np.ndarray = np.asarray(source_indices, dtype=np.int64)
        self._labels: np.ndarray = np.asarray(labels, dtype=np.int8)

    def __len__(self) -> int:
        return int(self._labels.shape[0])

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        split_name = self._source_splits[index]
        source_index = int(self._source_indices[index])
        label = int(self._labels[index])
        sample = self._splits[split_name][source_index]
        if isinstance(sample, Mapping):
            payload = sample.get("image")
        else:  # pragma: no cover - defensive for alternate dataset surfaces
            payload = sample

        _raw_bytes, image, error = decode_image(payload)
        if error is not None or image is None:
            raise ValueError(
                f"Unable to decode image for {split_name}:{source_index}: "
                f"{error or 'unknown error'}"
            )

        tensor = self._transform(image)
        return tensor, label


def _seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def _make_loader(
    dataset: Dataset,
    *,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    seed: int,
    pin_memory: bool,
) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
        generator=generator,
        worker_init_fn=_seed_worker if num_workers > 0 else None,
    )


# --------------------------------------------------------------------------- #
# Schedule
# --------------------------------------------------------------------------- #
def _lr_scale(epoch: int, total_epochs: int, warmup_epochs: int) -> float:
    if warmup_epochs > 0 and epoch < warmup_epochs:
        if total_epochs <= warmup_epochs:
            return 1.0
        # Linear ramp across the warmup epochs; epoch 1 starts below the peak
        # and the cosine phase begins at full base LR.
        return float(epoch + 1) / float(warmup_epochs + 1)
    denominator = max(1, total_epochs - warmup_epochs)
    progress = (epoch - warmup_epochs) / denominator
    progress = min(1.0, max(0.0, progress))
    return 0.5 * (1.0 + math.cos(math.pi * progress))


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    total_epochs: int,
    warmup_epochs: int,
) -> torch.optim.lr_scheduler.LambdaLR:
    return torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda epoch: _lr_scale(epoch, total_epochs, warmup_epochs),
    )


# --------------------------------------------------------------------------- #
# Checkpoint / JSON persistence
# --------------------------------------------------------------------------- #
def _atomic_json_save(payload: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _write_history_report(
    history_path: Path,
    *,
    short_name: str,
    model_name: str,
    best_metric: float,
    best_epoch: int,
    patience: int,
    stopped_early: bool,
    history: Sequence[Mapping[str, Any]],
) -> None:
    _atomic_json_save(
        {
            "short_name": short_name,
            "model_name": model_name,
            "epochs_completed": len(history),
            "best_metric": best_metric,
            "best_val_roc_auc": best_metric,
            "best_epoch": best_epoch,
            "early_stopping_patience": patience,
            "stopped_early": stopped_early,
            "history": list(history),
        },
        history_path,
    )


def _checkpoint_payload(
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    amp: AmpState,
    epoch: int,
    best_metric: float,
    best_epoch: int,
    epochs_without_improvement: int,
    history: Sequence[Mapping[str, Any]],
    metadata: Mapping[str, Any],
    total_epochs: int,
    stopped_early: bool = False,
) -> dict[str, Any]:
    return {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": amp.scaler.state_dict() if amp.scaler is not None else None,
        "epoch": int(epoch),
        "best_metric": float(best_metric),
        "best_epoch": int(best_epoch),
        "epochs_without_improvement": int(epochs_without_improvement),
        "history": list(history),
        "total_epochs": int(total_epochs),
        "stopped_early": bool(stopped_early),
        "short_name": metadata["short_name"],
        "model_name": metadata["model_name"],
        "image_size": int(metadata["image_size"]),
        "num_classes": int(metadata["num_classes"]),
        "class_names": list(metadata["class_names"]),
        "mean": list(metadata["mean"]),
        "std": list(metadata["std"]),
        "amp": amp.name,
    }


def _load_resume_checkpoint(
    path: Path,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    amp: AmpState,
    metadata: Mapping[str, Any],
    total_epochs: int | None = None,
) -> dict[str, Any]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, Mapping):
        raise ValueError(f"Resume checkpoint {path} is not a mapping.")

    if checkpoint.get("model_name") != metadata["model_name"]:
        raise ValueError(
            f"Resume checkpoint model {checkpoint.get('model_name')!r} does not match "
            f"{metadata['model_name']!r}."
        )
    if list(checkpoint.get("class_names", [])) != list(metadata["class_names"]):
        raise ValueError("Resume checkpoint class order does not match canonical real/fake.")
    if int(checkpoint.get("image_size", -1)) != factory.IMAGE_SIZE:
        raise ValueError("Resume checkpoint image_size is not locked to 256.")
    if total_epochs is not None:
        ckpt_total = checkpoint.get("total_epochs")
        if ckpt_total is None or int(ckpt_total) != int(total_epochs):
            raise ValueError(
                f"Resume checkpoint total_epochs ({ckpt_total!r}) does not match "
                f"configured total_epochs ({total_epochs})."
            )

    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    if amp.scaler is not None and checkpoint.get("scaler_state_dict"):
        amp.scaler.load_state_dict(checkpoint["scaler_state_dict"])
    return checkpoint


# --------------------------------------------------------------------------- #
# Epoch loops
# --------------------------------------------------------------------------- #
def _train_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    amp: AmpState,
    grad_accum_steps: int,
) -> float:
    model.train()
    optimizer.zero_grad(set_to_none=True)
    total_loss = 0.0
    total_samples = 0
    num_batches = len(loader)

    for batch_index, (inputs, targets) in enumerate(loader):
        inputs = inputs.to(device, non_blocking=device.type == "cuda")
        targets = targets.to(device, non_blocking=device.type == "cuda")

        with _autocast(device, amp):
            logits = model(inputs)
            loss = criterion(logits, targets)

        window_start = (batch_index // grad_accum_steps) * grad_accum_steps
        window_size = min(grad_accum_steps, num_batches - window_start)
        scaled_loss = loss / window_size
        if amp.scaler is not None:
            amp.scaler.scale(scaled_loss).backward()
        else:
            scaled_loss.backward()

        should_step = ((batch_index + 1) % grad_accum_steps == 0) or (
            batch_index + 1 == num_batches
        )
        if should_step:
            if amp.scaler is not None:
                amp.scaler.step(optimizer)
                amp.scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        batch_size = int(targets.size(0))
        total_loss += float(loss.detach().item()) * batch_size
        total_samples += batch_size

    if not total_samples:  # pragma: no cover - defensive
        raise ValueError("Training loader produced no samples.")
    return total_loss / total_samples


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    amp: AmpState,
) -> dict[str, Any]:
    """Run deterministic validation and return classification metrics."""

    model.eval()
    total_loss = 0.0
    total_samples = 0
    labels: list[int] = []
    probabilities: list[float] = []

    with torch.no_grad():
        for inputs, targets in loader:
            inputs = inputs.to(device, non_blocking=device.type == "cuda")
            targets = targets.to(device, non_blocking=device.type == "cuda")

            with _autocast(device, amp):
                logits = model(inputs)
                loss = criterion(logits, targets)

            batch_probs = torch.softmax(logits.float(), dim=1)[:, 1]
            labels.extend(int(value) for value in targets.detach().cpu().tolist())
            probabilities.extend(float(value) for value in batch_probs.detach().cpu().tolist())

            batch_size = int(targets.size(0))
            total_loss += float(loss.detach().item()) * batch_size
            total_samples += batch_size

    if not total_samples:  # pragma: no cover - defensive
        raise ValueError("Validation loader produced no samples.")

    metrics = compute_metrics(labels, probabilities)
    metrics["loss"] = total_loss / total_samples
    return metrics


# --------------------------------------------------------------------------- #
# Training orchestration
# --------------------------------------------------------------------------- #
def _resolve_dataset_config(dataset_config: Mapping[str, Any] | str | Path) -> dict[str, Any]:
    if isinstance(dataset_config, (str, Path)):
        return load_config(dataset_config)
    if not isinstance(dataset_config, Mapping):
        raise ValueError("dataset_config must be a mapping or a YAML path.")
    return dict(dataset_config)


def train_model(
    config: Mapping[str, Any],
    dataset_config: Mapping[str, Any] | str | Path,
    *,
    dataset_source: Any | None = None,
    splits_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
    cache_dir: str | Path | None = None,
    resume: bool = False,
    epochs: int | None = None,
    batch_size: int | None = None,
    grad_accum_steps: int | None = None,
    max_train_samples: int | None = None,
    max_val_samples: int | None = None,
    device: str | torch.device | None = None,
) -> dict[str, Any]:
    """Train one locked architecture and export a stripped inference checkpoint."""

    config = _normalize_train_config(config)
    dataset_config = _resolve_dataset_config(dataset_config)
    training = config["training"]

    if epochs is not None:
        training = {**training, "epochs": int(epochs)}
        if not 1 <= training["epochs"] <= MAX_EPOCHS:
            raise ValueError(f"--epochs must be within [1, {MAX_EPOCHS}].")
        config = {**config, "training": training}
    if batch_size is not None:
        training = {**training, "batch_size": int(batch_size)}
        if training["batch_size"] < 1:
            raise ValueError("--batch-size must be at least 1.")
        config = {**config, "training": training}
    if grad_accum_steps is not None:
        training = {**training, "grad_accum_steps": int(grad_accum_steps)}
        if training["grad_accum_steps"] < 1:
            raise ValueError("--grad-accum-steps must be at least 1.")
        config = {**config, "training": training}

    seed = int(training["seed"])
    set_seed(seed)
    resolved_device = resolve_device(device)
    amp = resolve_amp(resolved_device, str(training["mixed_precision"]))

    output_root = Path(output_dir) if output_dir is not None else None
    if output_root is None:
        if isinstance(dataset_config.get("paths"), Mapping):
            output_root = resolve_output_dir(dataset_config, None)
        else:
            output_root = Path("artifacts")
    resolved_splits = (
        Path(splits_dir) if splits_dir is not None else output_root / "splits"
    )
    if cache_dir is not None:
        resolved_cache: Path | None = Path(cache_dir)
    elif dataset_source is None:
        resolved_cache = resolve_cache_dir(dataset_config, None)
    else:
        resolved_cache = None
    checkpoints_root = output_root / "checkpoints"
    reports_root = output_root / "reports"
    short_name = config["short_name"]
    last_path = checkpoints_root / short_name / "last.pt"
    best_path = checkpoints_root / short_name / "best.pt"
    history_path = reports_root / f"train_{short_name}_history.json"
    inference_path = checkpoints_root / f"{short_name}_inference.pt"

    if dataset_source is None:
        dataset_source = load_hf_splits(
            str(dataset_config["hf_dataset_id"]),
            cache_dir=resolved_cache,
        )
    splits = normalize_splits(dataset_source)

    model = factory.build_model(
        config["model_name"],
        pretrained=bool(config.get("pretrained", True)),
    )
    model.to(resolved_device)
    metadata = factory.model_metadata(model)
    mean, std = metadata["mean"], metadata["std"]

    train_dataset = ManifestDataset(
        resolved_splits / "train.csv",
        splits,
        build_train_transform(
            mean,
            std,
            image_size=factory.IMAGE_SIZE,
            augmentation=config.get("augmentation"),
        ),
        max_samples=max_train_samples,
    )
    val_dataset = ManifestDataset(
        resolved_splits / "val.csv",
        splits,
        build_eval_transform(mean, std, image_size=factory.IMAGE_SIZE),
        max_samples=max_val_samples,
    )

    train_loader = _make_loader(
        train_dataset,
        batch_size=int(training["batch_size"]),
        shuffle=True,
        num_workers=int(training["num_workers"]),
        seed=seed,
        pin_memory=resolved_device.type == "cuda",
    )
    val_loader = _make_loader(
        val_dataset,
        batch_size=int(training["batch_size"]),
        shuffle=False,
        num_workers=int(training["num_workers"]),
        seed=seed + 1,
        pin_memory=resolved_device.type == "cuda",
    )

    criterion = nn.CrossEntropyLoss(label_smoothing=float(training["label_smoothing"]))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(training["lr"]),
        weight_decay=float(training["weight_decay"]),
    )
    total_epochs = int(training["epochs"])
    scheduler = build_scheduler(optimizer, total_epochs, int(training["warmup_epochs"]))

    start_epoch = 1
    best_metric = -1.0
    best_epoch = 0
    epochs_without_improvement = 0
    history: list[dict[str, Any]] = []
    stopped_early = False

    patience = int(training["early_stopping_patience"])

    if resume and last_path.exists():
        checkpoint = _load_resume_checkpoint(
            last_path,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            amp=amp,
            metadata=metadata,
            total_epochs=total_epochs,
        )
        start_epoch = int(checkpoint["epoch"]) + 1
        best_metric = float(checkpoint.get("best_metric", -1.0))
        best_epoch = int(checkpoint.get("best_epoch", 0))
        epochs_without_improvement = int(checkpoint.get("epochs_without_improvement", 0))
        history = [dict(entry) for entry in checkpoint.get("history", [])]
        stopped_early = bool(checkpoint.get("stopped_early", False)) or (
            epochs_without_improvement >= patience
        )

    if not stopped_early and start_epoch <= total_epochs:
        for epoch in range(start_epoch, total_epochs + 1):
            epoch_started = time.perf_counter()
            if hasattr(train_loader, "generator") and train_loader.generator is not None:
                train_loader.generator.manual_seed(seed + epoch)

            current_lr = float(optimizer.param_groups[0]["lr"])
            train_loss = _train_epoch(
                model,
                train_loader,
                criterion,
                optimizer,
                resolved_device,
                amp,
                int(training["grad_accum_steps"]),
            )
            val_metrics = evaluate(model, val_loader, criterion, resolved_device, amp)
            scheduler.step()

            val_auc = float(val_metrics["roc_auc"])
            improved = val_auc > best_metric + 1e-9
            if improved:
                best_metric = val_auc
                best_epoch = epoch
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1

            epoch_seconds = float(time.perf_counter() - epoch_started)
            history.append(
                {
                    "epoch": epoch,
                    "train_loss": float(train_loss),
                    "val_loss": float(val_metrics["loss"]),
                    "val_accuracy": float(val_metrics["accuracy"]),
                    "val_precision": float(val_metrics["precision"]),
                    "val_recall": float(val_metrics["recall"]),
                    "val_f1": float(val_metrics["f1"]),
                    "val_roc_auc": val_auc,
                    "lr": current_lr,
                    "epoch_seconds": epoch_seconds,
                }
            )

            stopped_early = epochs_without_improvement >= patience
            best_tag = " [BEST]" if improved else ""
            print(
                f"Epoch {epoch}/{total_epochs} | train_loss={train_loss:.4f} | "
                f"val_loss={val_metrics['loss']:.4f} | val_roc_auc={val_auc:.4f} | "
                f"val_f1={val_metrics['f1']:.4f} | lr={current_lr:.2e} | "
                f"{epoch_seconds:.1f}s{best_tag}",
                flush=True,
            )

            payload = _checkpoint_payload(
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                amp=amp,
                epoch=epoch,
                best_metric=best_metric,
                best_epoch=best_epoch,
                epochs_without_improvement=epochs_without_improvement,
                history=history,
                metadata=metadata,
                total_epochs=total_epochs,
                stopped_early=stopped_early,
            )
            _atomic_torch_save(payload, last_path)
            if improved:
                _atomic_torch_save(payload, best_path)

            _write_history_report(
                history_path,
                short_name=short_name,
                model_name=config["model_name"],
                best_metric=best_metric,
                best_epoch=best_epoch,
                patience=patience,
                stopped_early=stopped_early,
                history=history,
            )

            if stopped_early:
                print(
                    f"[EARLY STOP] No val_roc_auc improvement for {patience} epoch(s); "
                    f"best={best_metric:.4f} at epoch {best_epoch}.",
                    flush=True,
                )
                break

    if not last_path.exists() or not best_path.exists():  # pragma: no cover - defensive
        raise RuntimeError("Training finished without persisting required checkpoints.")

    inference_path = export_inference_checkpoint(best_path, inference_path)

    _write_history_report(
        history_path,
        short_name=short_name,
        model_name=config["model_name"],
        best_metric=best_metric,
        best_epoch=best_epoch,
        patience=patience,
        stopped_early=stopped_early,
        history=history,
    )

    return {
        "short_name": short_name,
        "model_name": config["model_name"],
        "device": str(resolved_device),
        "amp": amp.name,
        "batch_size": int(training["batch_size"]),
        "grad_accum_steps": int(training["grad_accum_steps"]),
        "start_epoch": start_epoch,
        "epochs_completed": len(history),
        "best_metric": float(best_metric),
        "best_epoch": int(best_epoch),
        "stopped_early": stopped_early,
        "history": history,
        "last_checkpoint": last_path,
        "best_checkpoint": best_path,
        "history_path": history_path,
        "inference_checkpoint": inference_path,
    }


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Phase 2: train one locked 256x256 deepfake classifier with resume support."
    )
    parser.add_argument(
        "--config",
        default="configs/train_efficientnetv2.yaml",
        help="Path to configs/train_<model>.yaml.",
    )
    parser.add_argument(
        "--dataset-config",
        default="configs/dataset.yaml",
        help="Path to configs/dataset.yaml (dataset id, image size, paths).",
    )
    parser.add_argument("--splits-dir", default=None, help="Directory containing Phase 1 manifests.")
    parser.add_argument("--output-dir", default=None, help="Artifacts root for checkpoints/reports.")
    parser.add_argument("--cache-dir", default=None, help="Hugging Face cache (Colab local SSD).")
    parser.add_argument("--resume", action="store_true", help="Resume from <short_name>/last.pt.")
    parser.add_argument("--epochs", type=int, default=None, help="Override the configured epoch cap.")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Override the configured per-device batch size (>= 1).",
    )
    parser.add_argument(
        "--grad-accum-steps",
        type=int,
        default=None,
        help="Override the configured gradient accumulation steps (>= 1).",
    )
    parser.add_argument("--max-train-samples", type=int, default=None, help="Smoke-run cap.")
    parser.add_argument("--max-val-samples", type=int, default=None, help="Smoke-run cap.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_train_config(args.config)
    dataset_config = load_config(args.dataset_config)

    result = train_model(
        config,
        dataset_config,
        splits_dir=args.splits_dir,
        output_dir=args.output_dir,
        cache_dir=args.cache_dir,
        resume=args.resume,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum_steps,
        max_train_samples=args.max_train_samples,
        max_val_samples=args.max_val_samples,
    )

    print(
        json.dumps(
            {
                "short_name": result["short_name"],
                "model_name": result["model_name"],
                "device": result["device"],
                "amp": result["amp"],
                "batch_size": result["batch_size"],
                "grad_accum_steps": result["grad_accum_steps"],
                "start_epoch": result["start_epoch"],
                "epochs_completed": result["epochs_completed"],
                "best_metric": result["best_metric"],
                "best_epoch": result["best_epoch"],
                "stopped_early": result["stopped_early"],
                "last_checkpoint": str(result["last_checkpoint"]),
                "best_checkpoint": str(result["best_checkpoint"]),
                "history_path": str(result["history_path"]),
                "inference_checkpoint": str(result["inference_checkpoint"]),
                "inference_size_mb": round(
                    result["inference_checkpoint"].stat().st_size / (1024 * 1024), 3
                ),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
