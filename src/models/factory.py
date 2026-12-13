"""Unified factory for the three locked Phase 2 backbones.

All models are built at the unified ``256x256`` RGB resolution with two
canonical classes (``real: 0``, ``fake: 1``). Per-model normalization is always
resolved dynamically from the model's ``timm`` data config; no statistics are
hardcoded outside the documentation and tests.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Callable, Mapping

import timm
import torch
import torch.nn as nn

from . import convnext, efficientnetv2, swinv2

IMAGE_SIZE = 256
NUM_CLASSES = 2
CLASS_NAMES = ("real", "fake")


@dataclass(frozen=True)
class ModelSpec:
    """Immutable description of one locked architecture."""

    short_name: str
    model_name: str
    builder: Callable[..., nn.Module]
    target_layer: Callable[[nn.Module], nn.Module]
    reshape: Callable[..., torch.Tensor] | None = None


MODEL_SPECS: dict[str, ModelSpec] = {
    efficientnetv2.SHORT_NAME: ModelSpec(
        short_name=efficientnetv2.SHORT_NAME,
        model_name=efficientnetv2.MODEL_NAME,
        builder=efficientnetv2.build_model,
        target_layer=efficientnetv2.get_target_layer,
    ),
    convnext.SHORT_NAME: ModelSpec(
        short_name=convnext.SHORT_NAME,
        model_name=convnext.MODEL_NAME,
        builder=convnext.build_model,
        target_layer=convnext.get_target_layer,
    ),
    swinv2.SHORT_NAME: ModelSpec(
        short_name=swinv2.SHORT_NAME,
        model_name=swinv2.MODEL_NAME,
        builder=swinv2.build_model,
        target_layer=swinv2.get_target_layer,
        reshape=swinv2.reshape_transform,
    ),
}

_MODEL_NAME_TO_SHORT = {spec.model_name: spec.short_name for spec in MODEL_SPECS.values()}


def lookup_spec(identifier: str | nn.Module | Mapping[str, Any]) -> ModelSpec:
    """Resolve a short name, full ``timm`` identifier, model, or config mapping."""

    if isinstance(identifier, nn.Module):
        return MODEL_SPECS[get_short_name(identifier)]

    if isinstance(identifier, Mapping):
        for key in ("short_name", "model_name"):
            value = identifier.get(key)
            if value:
                return lookup_spec(str(value))
        raise ValueError("Model config must provide 'short_name' or 'model_name'.")

    name = str(identifier).strip()
    if name in MODEL_SPECS:
        return MODEL_SPECS[name]
    if name in _MODEL_NAME_TO_SHORT:
        return MODEL_SPECS[_MODEL_NAME_TO_SHORT[name]]
    raise ValueError(
        f"Unknown model {name!r}; expected one of {sorted(MODEL_SPECS)} or a locked "
        f"timm identifier: {sorted(_MODEL_NAME_TO_SHORT)}."
    )


def get_short_name(model: nn.Module) -> str:
    """Identify which locked architecture a built model belongs to."""

    explicit = getattr(model, "_deepfake_short_name", None)
    if explicit in MODEL_SPECS:
        return explicit

    cfg = getattr(model, "pretrained_cfg", None) or {}
    architecture = str(cfg.get("architecture", ""))
    if architecture in MODEL_SPECS:
        return architecture
    for short_name in MODEL_SPECS:
        if architecture.startswith(short_name):
            return short_name

    hub_id = str(cfg.get("hf_hub_id", ""))
    for model_name, short_name in _MODEL_NAME_TO_SHORT.items():
        if model_name in hub_id:
            return short_name

    raise ValueError(
        "Unable to identify model architecture. Build models through "
        "src.models.factory.build_model or attach a '_deepfake_short_name' attribute."
    )


def get_model_name(model: nn.Module) -> str:
    """Return the locked full ``timm`` identifier for a built model."""

    return MODEL_SPECS[get_short_name(model)].model_name


def build_model(
    identifier: str | nn.Module | Mapping[str, Any],
    *,
    pretrained: bool = True,
    num_classes: int = NUM_CLASSES,
    image_size: int = IMAGE_SIZE,
) -> nn.Module:
    """Build one of the three locked architectures at the project contract."""

    spec = lookup_spec(identifier)
    if int(image_size) != IMAGE_SIZE:
        raise ValueError(
            f"Locked input resolution is {IMAGE_SIZE}x{IMAGE_SIZE}; got {image_size}."
        )
    if int(num_classes) != NUM_CLASSES:
        raise ValueError(
            f"Locked binary classification requires num_classes={NUM_CLASSES}; got {num_classes}."
        )

    model = spec.builder(
        pretrained=bool(pretrained),
        num_classes=NUM_CLASSES,
        image_size=IMAGE_SIZE,
    )
    # Attach identity so XAI/export helpers can dispatch without brittle class
    # name checks, even after loading a stripped checkpoint.
    model._deepfake_short_name = spec.short_name
    model.num_classes = NUM_CLASSES
    return model


def get_target_layer(model: nn.Module) -> nn.Module:
    """Return the designated Grad-CAM target layer for a built model."""

    spec = MODEL_SPECS[get_short_name(model)]
    return spec.target_layer(model)


def get_reshape_transform(model: nn.Module) -> Callable[..., torch.Tensor] | None:
    """Return SwinV2's token-to-spatial reshape helper, or ``None``."""

    return MODEL_SPECS[get_short_name(model)].reshape


def resolve_normalization(model: nn.Module) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Resolve ``(mean, std)`` dynamically via ``timm.data.resolve_model_data_config``."""

    data_config = timm.data.resolve_model_data_config(model)
    mean = tuple(float(value) for value in data_config["mean"])
    std = tuple(float(value) for value in data_config["std"])
    if len(mean) != 3 or len(std) != 3:
        raise ValueError(f"Expected 3-channel normalization, got mean={mean}, std={std}.")
    return mean, std


def model_metadata(model: nn.Module) -> dict[str, Any]:
    """Self-describing metadata embedded in training and inference checkpoints."""

    spec = MODEL_SPECS[get_short_name(model)]
    mean, std = resolve_normalization(model)
    return {
        "short_name": spec.short_name,
        "model_name": spec.model_name,
        "image_size": IMAGE_SIZE,
        "num_classes": NUM_CLASSES,
        "class_names": list(CLASS_NAMES),
        "mean": list(mean),
        "std": list(std),
    }


def _validate_metadata(payload: Mapping[str, Any], spec: ModelSpec) -> None:
    if payload.get("short_name") != spec.short_name:
        raise ValueError(
            f"Checkpoint short_name {payload.get('short_name')!r} does not match "
            f"locked model {spec.short_name!r}."
        )
    if payload.get("model_name") != spec.model_name:
        raise ValueError(
            f"Checkpoint model_name {payload.get('model_name')!r} does not match "
            f"locked identifier {spec.model_name!r}."
        )
    try:
        image_size = int(payload.get("image_size", -1))
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Checkpoint image_size must be {IMAGE_SIZE}; got {payload.get('image_size')!r}."
        ) from exc
    if image_size != IMAGE_SIZE:
        raise ValueError(
            f"Checkpoint image_size must be {IMAGE_SIZE}; got {payload.get('image_size')!r}."
        )

    try:
        num_classes = int(payload.get("num_classes", NUM_CLASSES))
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Checkpoint num_classes must be {NUM_CLASSES}; got {payload.get('num_classes')!r}."
        ) from exc
    if num_classes != NUM_CLASSES:
        raise ValueError(
            f"Checkpoint num_classes must be {NUM_CLASSES}; got {payload.get('num_classes')!r}."
        )

    class_names = payload.get("class_names")
    if not isinstance(class_names, (list, tuple)) or list(class_names) != list(CLASS_NAMES):
        raise ValueError(
            f"Checkpoint class_names must be {list(CLASS_NAMES)}; got "
            f"{payload.get('class_names')!r}."
        )

    for key in ("mean", "std"):
        values = payload.get(key)
        if values is None:
            # Older/minimal inference payloads may omit normalization; it is
            # resolved from the locked timm config below.
            continue
        if not isinstance(values, (list, tuple)) or len(values) != 3:
            raise ValueError(f"Checkpoint {key} must contain exactly three values.")
        try:
            numeric = [float(value) for value in values]
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Checkpoint {key} values must be numeric.") from exc
        if not all(math.isfinite(value) for value in numeric):
            raise ValueError(f"Checkpoint {key} values must be finite.")
        if key == "std" and any(value <= 0 for value in numeric):
            raise ValueError("Checkpoint std values must be positive.")


def _validate_normalization(
    payload: Mapping[str, Any],
    expected_mean: tuple[float, ...],
    expected_std: tuple[float, ...],
    *,
    atol: float = 1e-4,
) -> None:
    for key, expected in (("mean", expected_mean), ("std", expected_std)):
        values = payload.get(key)
        if values is None:
            continue
        numeric = [float(value) for value in values]
        if any(not math.isclose(obs, exp, rel_tol=0.0, abs_tol=atol) for obs, exp in zip(numeric, expected)):
            raise ValueError(
                f"Checkpoint {key} {numeric!r} does not match expected normalization "
                f"{list(expected)!r} within atol={atol}."
            )


def load_inference_checkpoint(
    path: str | Path,
    map_location: str | torch.device = "cpu",
) -> tuple[nn.Module, dict[str, Any]]:
    """Load a stripped inference checkpoint and return ``(eval_model, metadata)``.

    Uses ``weights_only=True`` and validates every locked field before loading
    weights, so a drifted or mismatched checkpoint can never silently serve the
    wrong architecture, resolution, class order, or normalization.
    """

    payload = torch.load(Path(path), map_location=map_location, weights_only=True)
    if not isinstance(payload, Mapping):
        raise ValueError("Inference checkpoint must contain a mapping payload.")
    if "state_dict" not in payload:
        raise ValueError("Inference checkpoint is missing the 'state_dict' entry.")

    short_name = payload.get("short_name")
    spec = lookup_spec(str(short_name))
    _validate_metadata(payload, spec)

    state_dict = payload["state_dict"]
    if not isinstance(state_dict, Mapping):
        raise ValueError("Inference checkpoint 'state_dict' must be a mapping.")

    model = build_model(spec.short_name, pretrained=False)
    expected_mean, expected_std = resolve_normalization(model)
    _validate_normalization(payload, expected_mean, expected_std)
    if isinstance(map_location, (str, torch.device)):
        model = model.to(map_location)
    model.load_state_dict(state_dict)
    model.eval()

    metadata = {
        key: value
        for key, value in payload.items()
        if key != "state_dict"
    }
    if "mean" not in metadata or "std" not in metadata:
        metadata.setdefault("mean", list(expected_mean))
        metadata.setdefault("std", list(expected_std))
    metadata.setdefault("num_classes", NUM_CLASSES)
    return model, metadata
