"""Offline behavioral tests for artifact-preserving Phase 2 transforms."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from PIL import Image
from torchvision import transforms

from src.data.transforms import build_eval_transform, build_train_transform

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

AUGMENTATION = {
    "horizontal_flip_prob": 0.5,
    "color_jitter": {
        "brightness": 0.05,
        "contrast": 0.05,
        "saturation": 0.05,
        "hue": 0.01,
    },
}


def _image(size=(256, 256), mode="RGB", seed=0):
    rng = np.random.default_rng(seed)
    pixels = rng.integers(0, 256, (size[1], size[0], 3), dtype=np.uint8)
    image = Image.fromarray(pixels, mode="RGB")
    return image if mode == "RGB" else image.convert(mode)


def _named(transform):
    modules = getattr(transform, "transforms", [transform])
    return {type(module).__name__: module for module in modules}


def test_eval_transform_is_deterministic_rgb_256_and_normalized():
    transform = build_eval_transform(MEAN, STD)
    image = _image(size=(320, 240), seed=1)

    first = transform(image)
    second = transform(image)

    assert first.shape == (3, 256, 256)
    assert first.dtype == torch.float32
    assert torch.equal(first, second)

    expected = transforms.Normalize(MEAN, STD)(
        transforms.ToTensor()(image.convert("RGB").resize((256, 256)))
    )
    assert torch.allclose(first, expected)


def test_eval_transform_accepts_non_rgb_sources():
    transform = build_eval_transform(MEAN, STD)
    grayscale = _image(seed=2).convert("L")
    output = transform(grayscale)
    assert output.shape == (3, 256, 256)
    assert torch.isfinite(output).all()


def test_train_transform_contains_only_artifact_preserving_augmentations():
    transform = build_train_transform(MEAN, STD, augmentation=AUGMENTATION)
    named = _named(transform)

    assert "RandomHorizontalFlip" in named
    assert named["RandomHorizontalFlip"].p == 0.5

    assert "ColorJitter" in named
    jitter = named["ColorJitter"]
    assert jitter.brightness == (0.95, 1.05)
    assert jitter.contrast == (0.95, 1.05)
    assert jitter.saturation == (0.95, 1.05)
    assert jitter.hue == (-0.01, 0.01)

    forbidden = {"GaussianBlur", "RandomResizedCrop", "RandomAffine", "JPEG"}
    assert not forbidden.intersection(named)

    output = transform(_image(seed=3))
    assert output.shape == (3, 256, 256)
    assert torch.isfinite(output).all()


def test_train_transform_is_parameterized_by_resolved_normalization():
    mean = (0.5, 0.5, 0.5)
    std = (0.5, 0.5, 0.5)
    transform = build_train_transform(mean, std, augmentation=AUGMENTATION)
    normalize = _named(transform)["Normalize"]
    assert tuple(normalize.mean) == mean
    assert tuple(normalize.std) == std


@pytest.mark.parametrize("bad", [(0.5, 0.5), (0.5, 0.5, 0.5, 0.5)])
def test_transform_rejects_malformed_normalization(bad):
    with pytest.raises(ValueError):
        build_eval_transform(bad, (0.5, 0.5, 0.5))
