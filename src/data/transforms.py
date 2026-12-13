"""Artifact-preserving ``256x256`` transforms for Phase 2 training and inference.

Training applies only light augmentations that preserve synthetic-manipulation
traces: a horizontal flip and mild color jitter. Validation/test/inference is
fully deterministic. Normalization statistics are always supplied by the model
factory (resolved through ``timm.data.resolve_model_data_config``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from PIL import Image
from torchvision import transforms

DEFAULT_IMAGE_SIZE = 256

AUGMENTATION_DEFAULTS: dict[str, Any] = {
    "horizontal_flip_prob": 0.5,
    "color_jitter": {
        "brightness": 0.05,
        "contrast": 0.05,
        "saturation": 0.05,
        "hue": 0.01,
    },
}


class EnsureRGBSize:
    """Convert to RGB and resize only when the image is not already square-sized."""

    def __init__(self, image_size: int = DEFAULT_IMAGE_SIZE) -> None:
        if image_size <= 0:
            raise ValueError("image_size must be a positive integer.")
        self.image_size = int(image_size)

    def __call__(self, image: Image.Image) -> Image.Image:
        if not isinstance(image, Image.Image):
            raise TypeError(
                f"Expected a PIL image, got {type(image).__name__}. Dataset loaders must "
                "decode Hugging Face image payloads before applying transforms."
            )
        converted = image if image.mode == "RGB" else image.convert("RGB")
        if converted.size != (self.image_size, self.image_size):
            converted = converted.resize(
                (self.image_size, self.image_size),
                Image.Resampling.BICUBIC,
            )
        return converted

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"{type(self).__name__}(image_size={self.image_size})"


def _validate_normalization(mean: Sequence[float], std: Sequence[float]) -> None:
    if len(mean) != 3:
        raise ValueError(f"mean must contain exactly three channel values; got {len(mean)}.")
    if len(std) != 3:
        raise ValueError(f"std must contain exactly three channel values; got {len(std)}.")
    if any(float(value) <= 0 for value in std):
        raise ValueError("std values must be positive.")


def _color_jitter_config(augmentation: Mapping[str, Any] | None) -> dict[str, float]:
    defaults = dict(AUGMENTATION_DEFAULTS["color_jitter"])
    if not augmentation:
        return defaults
    provided = dict(augmentation.get("color_jitter") or {})
    defaults.update({key: float(value) for key, value in provided.items()})
    return defaults


def build_train_transform(
    mean: Sequence[float],
    std: Sequence[float],
    image_size: int = DEFAULT_IMAGE_SIZE,
    augmentation: Mapping[str, Any] | None = None,
) -> transforms.Compose:
    """Build the artifact-preserving training pipeline."""

    _validate_normalization(mean, std)
    flip_prob = float(
        (augmentation or {}).get(
            "horizontal_flip_prob",
            AUGMENTATION_DEFAULTS["horizontal_flip_prob"],
        )
    )
    if not 0.0 <= flip_prob <= 1.0:
        raise ValueError("horizontal_flip_prob must be within [0, 1].")

    jitter = _color_jitter_config(augmentation)

    return transforms.Compose(
        [
            EnsureRGBSize(image_size),
            transforms.RandomHorizontalFlip(p=flip_prob),
            transforms.ColorJitter(**jitter),
            transforms.ToTensor(),
            transforms.Normalize(mean=tuple(float(v) for v in mean), std=tuple(float(v) for v in std)),
        ]
    )


def build_eval_transform(
    mean: Sequence[float],
    std: Sequence[float],
    image_size: int = DEFAULT_IMAGE_SIZE,
) -> transforms.Compose:
    """Build the deterministic validation/test/inference pipeline."""

    _validate_normalization(mean, std)
    return transforms.Compose(
        [
            EnsureRGBSize(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=tuple(float(v) for v in mean), std=tuple(float(v) for v in std)),
        ]
    )
