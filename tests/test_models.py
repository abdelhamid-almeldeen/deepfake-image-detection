"""Offline behavioral tests for the locked Phase 2 model factory (Issue #3).

Every test builds real ``timm`` architectures with ``pretrained=False`` at the
locked ``256x256`` RGB resolution on CPU. No network access is performed.
"""

from __future__ import annotations

import math

import pytest
import torch

from src.models import convnext, efficientnetv2, factory, swinv2
from src.models.swinv2 import reshape_transform

EXPECTED_TARGET_SPECS = {
    "efficientnetv2_m": ("bn2", 1280, (8, 8)),
    "convnext_small": ("stages[-1]", 768, (8, 8)),
    "swinv2_small": ("layers[-2]", 384, (16, 16)),
}

LOCKED_MODELS = {
    "efficientnetv2_m": (
        "tf_efficientnetv2_m.in21k_ft_in1k",
        (0.5, 0.5, 0.5),
        (0.5, 0.5, 0.5),
    ),
    "convnext_small": (
        "convnext_small.fb_in22k_ft_in1k",
        (0.485, 0.456, 0.406),
        (0.229, 0.224, 0.225),
    ),
    "swinv2_small": (
        "swinv2_small_window8_256.ms_in1k",
        (0.485, 0.456, 0.406),
        (0.229, 0.224, 0.225),
    ),
}


@pytest.fixture(scope="module", params=list(LOCKED_MODELS))
def built(request):
    short_name = request.param
    model_name, mean, std = LOCKED_MODELS[short_name]
    model = factory.build_model(short_name, pretrained=False)
    model.eval()
    yield short_name, model_name, mean, std, model
    del model


def test_factory_builds_locked_architectures_with_binary_logits(built):
    short_name, model_name, _, _, model = built

    assert factory.get_short_name(model) == short_name
    assert factory.get_model_name(model) == model_name
    assert model.num_classes == 2

    inputs = torch.randn(2, 3, 256, 256)
    with torch.no_grad():
        logits = model(inputs)

    assert logits.shape == (2, 2)
    assert torch.isfinite(logits).all()


def test_resolved_normalization_matches_timm_data_config(built):
    _, _, expected_mean, expected_std, model = built

    mean, std = factory.resolve_normalization(model)
    assert len(mean) == len(std) == 3
    for observed, expected in zip(mean, expected_mean):
        assert math.isclose(observed, expected, rel_tol=0.0, abs_tol=1e-6)
    for observed, expected in zip(std, expected_std):
        assert math.isclose(observed, expected, rel_tol=0.0, abs_tol=1e-6)


def test_target_layer_hooks_produce_four_dimensional_feature_maps(built):
    short_name, _, _, _, model = built
    expected_layer_name, expected_channels, (expected_h, expected_w) = EXPECTED_TARGET_SPECS[
        short_name
    ]
    module_map = {
        "efficientnetv2_m": efficientnetv2,
        "convnext_small": convnext,
        "swinv2_small": swinv2,
    }
    assert module_map[short_name].NATIVE_XAI_LAYER == expected_layer_name

    target = factory.get_target_layer(model)
    captured: list[torch.Tensor] = []

    def hook(_module, _inputs, output):
        captured.append(output)

    handle = target.register_forward_hook(hook)
    try:
        with torch.no_grad():
            model(torch.randn(1, 3, 256, 256))
    finally:
        handle.remove()

    assert len(captured) == 1
    feature_map = captured[0]
    reshape = factory.get_reshape_transform(model)
    if short_name == "swinv2_small":
        assert reshape is not None
        feature_map = reshape(feature_map)
        attn_module = swinv2.get_attention_module(model)
        assert attn_module is model.layers[-1].blocks[-1].attn.attn_drop or (
            attn_module is model.layers[-1].blocks[-1].attn.softmax
        )
        _, input_resolution = swinv2.get_attention_geometry(model)
        assert input_resolution == (8, 8)
    else:
        assert reshape is None

    assert feature_map.dim() == 4
    assert feature_map.shape == (1, expected_channels, expected_h, expected_w)
    if short_name == "efficientnetv2_m":
        assert target is model.bn2
    elif short_name == "convnext_small":
        assert target is model.stages[-1]
    else:
        assert target is model.layers[-2]


def test_swinv2_reshape_transform_handles_nhwc_and_token_outputs():
    nhwc = torch.arange(2 * 2 * 3 * 4, dtype=torch.float32).reshape(2, 2, 3, 4)
    mapped = reshape_transform(nhwc)
    assert mapped.shape == (2, 4, 2, 3)
    assert torch.equal(mapped, nhwc.permute(0, 3, 1, 2))

    tokens = torch.arange(2 * 64 * 8, dtype=torch.float32).reshape(2, 64, 8)
    mapped_tokens = reshape_transform(tokens)
    assert mapped_tokens.shape == (2, 8, 8, 8)
    assert torch.equal(mapped_tokens[0, :, 0, 0], tokens[0, 0])
    assert torch.equal(mapped_tokens[0, :, 7, 7], tokens[0, 63])


def test_factory_rejects_unknown_model_identifiers():
    with pytest.raises(ValueError):
        factory.build_model("not_a_real_backbone", pretrained=False)
    with pytest.raises(ValueError):
        factory.lookup_spec("resnet50")


def test_factory_locks_resolution_and_class_count():
    with pytest.raises(ValueError):
        factory.build_model("convnext_small", pretrained=False, image_size=224)
    with pytest.raises(ValueError):
        factory.build_model("convnext_small", pretrained=False, num_classes=3)
