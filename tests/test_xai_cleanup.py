"""Offline behavioral tests for Phase 4 XAI & 8GB M2 memory cleanup (Issue #5).

Verifies on-demand Grad-CAM across all three locked architectures, optional
SwinV2 attention maps, zero residual forward/backward hooks across all model
modules (including forced-error paths), gradient clearing, MPS cache cleanup,
and bounded RSS across repeated invocations.
"""

from __future__ import annotations

import base64
import io

import numpy as np
import pytest
import torch
from PIL import Image

from src.models import factory
from src.xai import (
    XAIResult,
    cleanup_memory,
    clear_model_gradients,
    count_registered_hooks,
    encode_png_base64,
    generate_gradcam,
    generate_swin_attention,
    get_process_rss_mb,
    track_peak_ram,
)
from src.xai import gradcam as gradcam_module
from src.xai import memory_utils
from src.xai import swin_attention as swin_attention_module

LOCKED_MODELS = ("efficientnetv2_m", "convnext_small", "swinv2_small")


@pytest.fixture(scope="module")
def built_models():
    models = {}
    for short_name in LOCKED_MODELS:
        model = factory.build_model(short_name, pretrained=False)
        model.eval()
        models[short_name] = model
    yield models
    models.clear()
    cleanup_memory()


def _synthetic_pil_image(seed: int = 7, size: tuple[int, int] = (256, 256)) -> Image.Image:
    rng = np.random.default_rng(seed)
    pixels = rng.integers(0, 256, (size[1], size[0], 3), dtype=np.uint8)
    return Image.fromarray(pixels, mode="RGB")


def _assert_all_grads_cleared(model: torch.nn.Module) -> None:
    assert all(param.grad is None for param in model.parameters())


@pytest.mark.parametrize("short_name", LOCKED_MODELS)
def test_gradcam_generates_valid_256_heatmaps_and_cleans_up(built_models, short_name: str):
    model = built_models[short_name]
    image = _synthetic_pil_image(seed=13)

    result = generate_gradcam(model, image)
    assert isinstance(result, XAIResult)
    assert result.method == "gradcam"
    assert result.short_name == short_name
    assert result.target_class in (0, 1)
    assert result.predicted_class in (0, 1)
    assert set(result.probabilities) == {"real", "fake"}
    assert sum(result.probabilities.values()) == pytest.approx(1.0, abs=1e-4)

    assert result.heatmap.shape == (256, 256)
    assert result.heatmap.dtype == np.float32
    assert np.isfinite(result.heatmap).all()
    assert float(result.heatmap.min()) >= 0.0
    assert 0.0 < float(result.heatmap.max()) <= 1.0

    for rendered in (result.heatmap_image, result.overlay_image):
        assert isinstance(rendered, Image.Image)
        assert rendered.mode == "RGB"
        assert rendered.size == (256, 256)

    encoded = encode_png_base64(result.overlay_image)
    decoded = Image.open(io.BytesIO(base64.b64decode(encoded)))
    assert decoded.format == "PNG"
    assert decoded.size == (256, 256)

    assert count_registered_hooks(model) == 0
    _assert_all_grads_cleared(model)

    explicit = generate_gradcam(model, image, target_class=0)
    assert explicit.target_class == 0
    assert explicit.target_label == "real"
    assert count_registered_hooks(model) == 0
    _assert_all_grads_cleared(model)


def test_swin_attention_succeeds_for_swinv2_and_rejects_cnns(built_models):
    image = _synthetic_pil_image(seed=21)

    swin = built_models["swinv2_small"]
    result = generate_swin_attention(swin, image)
    assert isinstance(result, XAIResult)
    assert result.method == "swin_attention"
    assert result.short_name == "swinv2_small"
    assert result.heatmap.shape == (256, 256)
    assert result.heatmap.dtype == np.float32
    assert np.isfinite(result.heatmap).all()
    assert float(result.heatmap.min()) >= 0.0
    assert 0.0 < float(result.heatmap.max()) <= 1.0
    assert result.overlay_image.mode == "RGB"
    assert result.overlay_image.size == (256, 256)
    assert count_registered_hooks(swin) == 0
    _assert_all_grads_cleared(swin)

    for cnn_name in ("efficientnetv2_m", "convnext_small"):
        cnn = built_models[cnn_name]
        with pytest.raises(ValueError, match="swinv2_small"):
            generate_swin_attention(cnn, image)
        assert count_registered_hooks(cnn) == 0


def test_xai_cleans_up_hooks_grads_and_memory_on_forced_errors(
    built_models, monkeypatch
):
    image = _synthetic_pil_image(seed=31)
    cleanup_calls = {"gradcam": 0, "swin": 0}
    orig_gradcam_cleanup = gradcam_module.cleanup_memory
    orig_swin_cleanup = swin_attention_module.cleanup_memory

    def spy_gradcam_cleanup():
        cleanup_calls["gradcam"] += 1
        orig_gradcam_cleanup()

    def spy_swin_cleanup():
        cleanup_calls["swin"] += 1
        orig_swin_cleanup()

    def boom_forward(*_args, **_kwargs):
        raise RuntimeError("injected forward failure")

    def boom_backward(*_args, **_kwargs):
        raise RuntimeError("injected backward failure")

    # 1. Error during Grad-CAM forward pass (after forward hook is registered)
    convnext = built_models["convnext_small"]
    with monkeypatch.context() as mp:
        mp.setattr(gradcam_module, "cleanup_memory", spy_gradcam_cleanup)
        mp.setattr(convnext.head.fc, "forward", boom_forward)
        with pytest.raises(RuntimeError, match="injected forward failure"):
            generate_gradcam(convnext, image)

    assert count_registered_hooks(convnext) == 0
    _assert_all_grads_cleared(convnext)
    assert cleanup_calls["gradcam"] >= 1

    # 2. Error during Grad-CAM backward pass (after tensor backward hook is registered)
    with monkeypatch.context() as mp:
        mp.setattr(gradcam_module, "cleanup_memory", spy_gradcam_cleanup)
        mp.setattr(torch.Tensor, "backward", boom_backward)
        with pytest.raises(RuntimeError, match="injected backward failure"):
            generate_gradcam(convnext, image)

    assert count_registered_hooks(convnext) == 0
    _assert_all_grads_cleared(convnext)
    assert cleanup_calls["gradcam"] >= 2

    # 3. Error during SwinV2 Attention forward pass
    swin = built_models["swinv2_small"]
    with monkeypatch.context() as mp:
        mp.setattr(swin_attention_module, "cleanup_memory", spy_swin_cleanup)
        mp.setattr(swin.head.fc, "forward", boom_forward)
        with pytest.raises(RuntimeError, match="injected forward failure"):
            generate_swin_attention(swin, image)

    assert count_registered_hooks(swin) == 0
    _assert_all_grads_cleared(swin)
    assert cleanup_calls["swin"] >= 1


def test_cleanup_memory_invokes_mps_empty_cache_when_available(monkeypatch):
    mps_calls = {"count": 0}
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    if hasattr(torch, "mps"):
        monkeypatch.setattr(
            torch.mps,
            "empty_cache",
            lambda: mps_calls.__setitem__("count", mps_calls["count"] + 1),
        )
    cleanup_memory()
    if hasattr(torch, "mps"):
        assert mps_calls["count"] == 1

    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    cleanup_memory()
    if hasattr(torch, "mps"):
        assert mps_calls["count"] == 1


def test_normalize_heatmap_handles_uniform_and_invalid_inputs():
    zeros = memory_utils.normalize_heatmap(np.zeros((8, 8), dtype=np.float32))
    assert zeros.shape == (256, 256)
    assert zeros.dtype == np.float32
    assert np.all(zeros == 0.0)

    constant = memory_utils.normalize_heatmap(np.full((8, 8), 5.0, dtype=np.float32))
    assert constant.shape == (256, 256)
    assert np.isfinite(constant).all()
    assert np.all(constant == 0.0)

    with pytest.raises(ValueError, match="finite"):
        memory_utils.normalize_heatmap(np.array([[np.nan, 1.0], [0.0, 0.5]], dtype=np.float32))


def test_repeated_xai_invocations_keep_zero_hooks_and_bounded_memory(built_models):
    swin = built_models["swinv2_small"]
    image = _synthetic_pil_image(seed=42)

    # Warm up once before measuring multi-pass RSS stability.
    generate_gradcam(swin, image)
    generate_swin_attention(swin, image)
    cleanup_memory()
    baseline_rss = get_process_rss_mb()
    assert baseline_rss > 0.0

    with track_peak_ram() as snapshot:
        for step in range(5):
            cam_res = generate_gradcam(swin, image, target_class=step % 2)
            snapshot.sample()
            assert count_registered_hooks(swin) == 0
            _assert_all_grads_cleared(swin)
            assert cam_res.peak_ram_mb > 0.0

            attn_res = generate_swin_attention(swin, image)
            snapshot.sample()
            assert count_registered_hooks(swin) == 0
            _assert_all_grads_cleared(swin)
            assert attn_res.peak_ram_mb > 0.0

    assert snapshot.peak_rss_mb >= snapshot.rss_before_mb > 0.0
    assert snapshot.rss_after_mb - baseline_rss < 256.0

    clear_model_gradients(swin)
    _assert_all_grads_cleared(swin)


def test_xai_edge_cases_target_validation_training_state_device_and_resize(built_models):
    convnext = built_models["convnext_small"]
    swin = built_models["swinv2_small"]
    image = _synthetic_pil_image(seed=55)
    non_256_image = _synthetic_pil_image(seed=56, size=(320, 180))

    with pytest.raises(ValueError, match="target_class"):
        generate_gradcam(convnext, image, target_class=True)

    with pytest.raises(ValueError, match="device"):
        generate_gradcam(convnext, image, device="meta")

    with pytest.raises(ValueError, match="device"):
        generate_swin_attention(swin, image, device="meta")

    convnext.train()
    try:
        res_cam = generate_gradcam(convnext, non_256_image)
        assert convnext.training is True
    finally:
        convnext.eval()

    assert res_cam.heatmap.shape == (256, 256)
    assert res_cam.overlay_image.size == (256, 256)
    assert count_registered_hooks(convnext) == 0

    swin.train()
    try:
        res_attn = generate_swin_attention(swin, non_256_image)
        assert swin.training is True
    finally:
        swin.eval()

    assert res_attn.heatmap.shape == (256, 256)
    assert res_attn.overlay_image.size == (256, 256)
    assert count_registered_hooks(swin) == 0


class _SpatialAttributionProbe(torch.nn.Module):
    """Minimal ConvNeXt-shaped module exposing a 16x16 target stage for attribution tests."""

    def __init__(self, left_weight: float, right_weight: float, contrast_only: bool = False):
        super().__init__()
        self._deepfake_short_name = "convnext_small"
        self.num_classes = 2
        self.contrast_only = contrast_only
        self.stages = torch.nn.ModuleList([torch.nn.Identity()])
        self.anchor = torch.nn.Parameter(torch.zeros(1))
        mask = torch.zeros(1, 1, 16, 16, dtype=torch.float32)
        mask[:, :, :, :8] = left_weight
        mask[:, :, :, 8:] = right_weight
        self.register_buffer("spatial_mask", mask)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Reduce input to a uniform 1x1x16x16 positive activation grid that depends on x.
        feat = torch.nn.functional.adaptive_avg_pool2d(x.mean(dim=1, keepdim=True), (16, 16))
        feat = self.stages[0](feat)
        weighted = (feat * self.spatial_mask).sum(dim=(1, 2, 3)) + self.anchor
        if self.contrast_only:
            # logit_0 is independent of feat; logit_1 carries the spatial signal.
            return torch.stack([self.anchor.expand_as(weighted), weighted], dim=1)
        return torch.stack([weighted, torch.zeros_like(weighted)], dim=1)


def test_gradcam_uses_elementwise_hirescam_weighting():
    probe = _SpatialAttributionProbe(left_weight=2.0, right_weight=-1.0).eval()
    image = _synthetic_pil_image(seed=91)
    ones = torch.ones(1, 3, 256, 256, dtype=torch.float32)

    result = generate_gradcam(probe, image, input_tensor=ones, target_class=0)
    left_mean = float(result.heatmap[:, :128].mean())
    right_mean = float(result.heatmap[:, 128:].mean())

    # Standard Grad-CAM averages (+2, -1) -> +0.5 uniformly, producing a flat map.
    # Elementwise HiResCAM preserves the positive left half and zeroes the right half.
    assert np.isfinite(result.heatmap).all()
    assert left_mean > 0.8
    assert right_mean < 0.2
    assert count_registered_hooks(probe) == 0
    _assert_all_grads_cleared(probe)


def test_gradcam_uses_binary_class_contrast_logit_score():
    probe = _SpatialAttributionProbe(
        left_weight=-1.0,
        right_weight=1.0,
        contrast_only=True,
    ).eval()
    image = _synthetic_pil_image(seed=92)
    ones = torch.ones(1, 3, 256, 256, dtype=torch.float32)

    res_real = generate_gradcam(probe, image, input_tensor=ones, target_class=0)
    res_fake = generate_gradcam(probe, image, input_tensor=ones, target_class=1)

    # Without logit contrast (logits[0, 0] alone), target_class=0 has zero gradient.
    # With logits[0, 0] - logits[0, 1], target_class=0 flips the sign and highlights left.
    assert float(res_real.heatmap[:, :128].mean()) > 0.8
    assert float(res_real.heatmap[:, 128:].mean()) < 0.2
    assert float(res_fake.heatmap[:, 128:].mean()) > 0.8
    assert float(res_fake.heatmap[:, :128].mean()) < 0.2
    assert not np.allclose(res_real.heatmap, res_fake.heatmap)
    assert count_registered_hooks(probe) == 0
    _assert_all_grads_cleared(probe)


def test_gradcam_handles_degenerate_all_zero_post_relu_map():
    probe = _SpatialAttributionProbe(left_weight=-1.0, right_weight=-1.0).eval()
    image = _synthetic_pil_image(seed=93)
    ones = torch.ones(1, 3, 256, 256, dtype=torch.float32)

    result = generate_gradcam(probe, image, input_tensor=ones, target_class=0)
    assert result.heatmap.shape == (256, 256)
    assert result.heatmap.dtype == np.float32
    assert np.isfinite(result.heatmap).all()
    assert np.all(result.heatmap == 0.0)
    assert count_registered_hooks(probe) == 0
    _assert_all_grads_cleared(probe)
