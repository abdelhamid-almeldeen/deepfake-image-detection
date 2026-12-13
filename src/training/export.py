"""Strip training-only state and export self-describing inference checkpoints."""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch

from src.models import factory

EXPORT_METADATA_FIELDS = (
    "short_name",
    "model_name",
    "image_size",
    "num_classes",
    "class_names",
    "mean",
    "std",
    "best_val_roc_auc",
    "best_epoch",
)


def _extract_state_dict(checkpoint: Mapping[str, Any]) -> Mapping[str, torch.Tensor]:
    for key in ("model_state_dict", "state_dict"):
        state_dict = checkpoint.get(key)
        if isinstance(state_dict, Mapping):
            return state_dict
    raise ValueError(
        "Checkpoint must contain a 'model_state_dict' or 'state_dict' mapping."
    )


def build_inference_payload(checkpoint: Mapping[str, Any]) -> dict[str, Any]:
    """Return the minimal CPU-only inference payload for a training checkpoint."""

    short_name = checkpoint.get("short_name")
    model_name = checkpoint.get("model_name")
    spec = factory.lookup_spec(str(short_name or model_name))

    if short_name is not None and str(short_name) != spec.short_name:
        raise ValueError(
            f"Checkpoint short_name {short_name!r} does not match {spec.short_name!r}."
        )
    if model_name is not None and str(model_name) != spec.model_name:
        raise ValueError(
            f"Checkpoint model_name {model_name!r} does not match {spec.model_name!r}."
        )

    image_size = int(checkpoint.get("image_size", factory.IMAGE_SIZE))
    if image_size != factory.IMAGE_SIZE:
        raise ValueError(
            f"Refusing to export checkpoint at image_size={image_size}; "
            f"locked resolution is {factory.IMAGE_SIZE}."
        )

    class_names = list(checkpoint.get("class_names", factory.CLASS_NAMES))
    if class_names != list(factory.CLASS_NAMES):
        raise ValueError(
            f"Refusing to export checkpoint with class_names={class_names}; "
            f"expected {list(factory.CLASS_NAMES)}."
        )

    mean = checkpoint.get("mean")
    std = checkpoint.get("std")
    if mean is None or std is None:
        raise ValueError("Checkpoint is missing resolved 'mean'/'std' normalization metadata.")
    mean = [float(value) for value in mean]
    std = [float(value) for value in std]
    if len(mean) != 3 or len(std) != 3 or any(value <= 0 for value in std):
        raise ValueError("Checkpoint normalization metadata must be three finite channels.")

    state_dict = _extract_state_dict(checkpoint)
    cpu_state_dict = {
        str(key): value.detach().to("cpu") if isinstance(value, torch.Tensor) else value
        for key, value in state_dict.items()
    }

    best_metric = checkpoint.get("best_val_roc_auc", checkpoint.get("best_metric"))
    best_epoch = checkpoint.get("best_epoch", checkpoint.get("epoch"))

    return {
        "short_name": spec.short_name,
        "model_name": spec.model_name,
        "image_size": factory.IMAGE_SIZE,
        "num_classes": factory.NUM_CLASSES,
        "class_names": class_names,
        "mean": mean,
        "std": std,
        "best_val_roc_auc": float(best_metric) if best_metric is not None else None,
        "best_epoch": int(best_epoch) if best_epoch is not None else None,
        "state_dict": cpu_state_dict,
    }


def _atomic_torch_save(payload: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def export_inference_checkpoint(
    checkpoint_path: str | Path,
    output_path: str | Path | None = None,
) -> Path:
    """Export ``<short_name>_inference.pt`` with zero optimizer/scheduler state."""

    checkpoint_path = Path(checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, Mapping):
        raise ValueError("Training checkpoint must contain a mapping payload.")

    payload = build_inference_payload(checkpoint)

    if output_path is None:
        if checkpoint_path.parent.name == payload["short_name"]:
            output = checkpoint_path.parent.parent / f"{payload['short_name']}_inference.pt"
        else:
            output = checkpoint_path.parent / f"{payload['short_name']}_inference.pt"
    else:
        output = Path(output_path)

    _atomic_torch_save(payload, output)
    return output


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export a stripped inference-only checkpoint from a Phase 2 best/last checkpoint."
    )
    parser.add_argument("--checkpoint", required=True, help="Path to best.pt or last.pt.")
    parser.add_argument(
        "--output",
        default=None,
        help="Destination .pt path (default: <checkpoints>/<short_name>_inference.pt).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    output = export_inference_checkpoint(args.checkpoint, args.output)

    payload = torch.load(output, map_location="cpu", weights_only=True)
    summary = {
        "output": str(output),
        "size_mb": round(output.stat().st_size / (1024 * 1024), 3),
        "metadata": {key: payload.get(key) for key in EXPORT_METADATA_FIELDS},
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
