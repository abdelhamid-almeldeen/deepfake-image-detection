"""8GB M2 memory discipline, hook auditing, and XAI heatmap visualization utilities."""

from __future__ import annotations

import base64
import gc
import io
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
import psutil
import torch
import torch.nn as nn
from PIL import Image

from src.data.transforms import EnsureRGBSize, build_eval_transform
from src.models import factory

_HOOK_ATTRIBUTES = (
    "_forward_hooks",
    "_forward_pre_hooks",
    "_backward_hooks",
    "_backward_pre_hooks",
)


@dataclass(frozen=True)
class XAIResult:
    """Structured output returned by on-demand Grad-CAM and SwinV2 Attention."""

    method: str
    short_name: str
    target_class: int
    target_label: str
    predicted_class: int
    predicted_label: str
    probabilities: dict[str, float]
    heatmap: np.ndarray
    heatmap_image: Image.Image
    overlay_image: Image.Image
    latency_ms: float
    peak_ram_mb: float


@dataclass
class MemorySnapshot:
    """Process RSS telemetry captured around an inference or XAI pass."""

    rss_before_mb: float
    rss_after_mb: float = 0.0
    peak_rss_mb: float = 0.0

    def sample(self) -> float:
        current = get_process_rss_mb()
        if current > self.peak_rss_mb:
            self.peak_rss_mb = current
        return current

    @property
    def delta_mb(self) -> float:
        return self.rss_after_mb - self.rss_before_mb


def get_process_rss_mb() -> float:
    """Return current process resident set size (RSS) in megabytes."""

    rss_bytes = psutil.Process().memory_info().rss
    return float(rss_bytes / (1024.0 * 1024.0))


@contextmanager
def track_peak_ram() -> Iterator[MemorySnapshot]:
    """Measure process RSS before, during, and after an inference or XAI block."""

    before = get_process_rss_mb()
    snapshot = MemorySnapshot(rss_before_mb=before, peak_rss_mb=before)
    try:
        yield snapshot
    finally:
        after = get_process_rss_mb()
        snapshot.rss_after_mb = after
        snapshot.peak_rss_mb = max(snapshot.peak_rss_mb, after)


def clear_model_gradients(model: nn.Module) -> None:
    """Zero and release all parameter gradients (``grad = None``)."""

    model.zero_grad(set_to_none=True)
    for param in model.parameters():
        if param.grad is not None:
            param.grad = None


def cleanup_memory() -> None:
    """Force Python GC and flush Apple Silicon MPS / CUDA allocator caches."""

    gc.collect()
    mps_backend = getattr(torch.backends, "mps", None)
    if (
        mps_backend is not None
        and mps_backend.is_available()
        and hasattr(torch, "mps")
        and hasattr(torch.mps, "empty_cache")
    ):
        torch.mps.empty_cache()
    if torch.cuda.is_available():  # pragma: no cover - CUDA only
        torch.cuda.empty_cache()


def count_registered_hooks(model: nn.Module) -> int:
    """Return total active forward/backward hooks across every module in ``model``."""

    total = 0
    for module in model.modules():
        for attr in _HOOK_ATTRIBUTES:
            hooks = getattr(module, attr, None)
            if hooks:
                total += len(hooks)
    return total


def remove_hook_handles(handles: list[Any]) -> None:
    """Remove every hook handle in ``handles`` safely and clear the list."""

    while handles:
        handle = handles.pop()
        try:
            handle.remove()
        except Exception:  # pragma: no cover - defensive cleanup
            pass


def infer_model_device(
    model: nn.Module,
    device: str | torch.device | None = None,
) -> torch.device:
    """Resolve explicit target device or infer it from the model's parameters."""

    param_device: torch.device | None = None
    for param in model.parameters():
        param_device = param.device
        break

    if device is None:
        return param_device if param_device is not None else torch.device("cpu")

    requested = torch.device(device)
    if param_device is not None and (
        requested.type != param_device.type
        or (requested.index is not None and requested.index != param_device.index)
    ):
        raise ValueError(
            f"Requested device {requested} does not match model parameter device {param_device}."
        )
    return requested


def prepare_input_tensor(
    model: nn.Module,
    image: Image.Image,
    *,
    input_tensor: torch.Tensor | None = None,
    device: str | torch.device | None = None,
) -> torch.Tensor:
    """Build or validate a ``(1, 3, 256, 256)`` normalized tensor on ``model``'s device."""

    target_device = infer_model_device(model, device)
    if input_tensor is None:
        mean, std = factory.resolve_normalization(model)
        transform = build_eval_transform(mean, std, image_size=factory.IMAGE_SIZE)
        tensor = transform(image).unsqueeze(0)
    else:
        tensor = input_tensor
        if tensor.dim() == 3:
            tensor = tensor.unsqueeze(0)
        if (
            tensor.dim() != 4
            or tensor.shape[0] != 1
            or tensor.shape[1] != 3
            or tensor.shape[2] != factory.IMAGE_SIZE
            or tensor.shape[3] != factory.IMAGE_SIZE
        ):
            raise ValueError(
                f"Expected input tensor of shape (1, 3, {factory.IMAGE_SIZE}, {factory.IMAGE_SIZE}); "
                f"got {tuple(tensor.shape)}."
            )
    return tensor.to(target_device)


def build_prediction_summary(logits: torch.Tensor) -> tuple[int, dict[str, float]]:
    """Convert raw ``(1, 2)`` logits into ``(predicted_class, probability_dict)``."""

    probs = torch.softmax(logits.detach().float(), dim=1)[0]
    prob_real = float(probs[0].item())
    prob_fake = float(probs[1].item())
    predicted_class = 1 if prob_fake >= prob_real else 0
    return predicted_class, {
        factory.CLASS_NAMES[0]: prob_real,
        factory.CLASS_NAMES[1]: prob_fake,
    }


def normalize_heatmap(
    heatmap: np.ndarray,
    output_size: tuple[int, int] = (factory.IMAGE_SIZE, factory.IMAGE_SIZE),
) -> np.ndarray:
    """Resize and min-max normalize a 2-D saliency map to ``float32`` in ``[0, 1]``."""

    if len(output_size) != 2 or int(output_size[0]) <= 0 or int(output_size[1]) <= 0:
        raise ValueError(f"output_size must be positive (height, width); got {output_size!r}.")

    arr = np.asarray(heatmap, dtype=np.float32)
    if arr.ndim > 2:
        arr = np.squeeze(arr)
    if arr.ndim != 2 or arr.size == 0:
        raise ValueError(
            f"Expected a non-empty 2-D heatmap array; got shape {np.asarray(heatmap).shape}."
        )
    if not np.isfinite(arr).all():
        raise ValueError("Heatmap contains non-finite values (NaN or Inf).")

    out_height, out_width = int(output_size[0]), int(output_size[1])
    span = float(arr.max() - arr.min())
    if span < 1e-8:
        return np.zeros((out_height, out_width), dtype=np.float32)

    normed = (arr - float(arr.min())) / span
    if normed.shape != (out_height, out_width):
        normed = cv2.resize(
            normed,
            (out_width, out_height),
            interpolation=cv2.INTER_LINEAR,
        )
        post_span = float(normed.max() - normed.min())
        if post_span < 1e-8:
            return np.zeros((out_height, out_width), dtype=np.float32)
        normed = (normed - float(normed.min())) / post_span

    return np.clip(normed, 0.0, 1.0).astype(np.float32, copy=False)


def render_heatmap_overlay(
    original_image: Image.Image,
    heatmap: np.ndarray,
    *,
    alpha: float = 0.45,
) -> tuple[Image.Image, Image.Image]:
    """Render ``(colorized_heatmap_rgb_256, blended_overlay_rgb_256)`` via JET + Pillow."""

    alpha_val = float(alpha)
    if not 0.0 <= alpha_val <= 1.0:
        raise ValueError(f"alpha must be within [0.0, 1.0]; got {alpha!r}.")

    normed = normalize_heatmap(
        heatmap,
        output_size=(factory.IMAGE_SIZE, factory.IMAGE_SIZE),
    )
    uint8_map = np.clip(np.rint(normed * 255.0), 0, 255).astype(np.uint8)
    bgr_colored = cv2.applyColorMap(uint8_map, cv2.COLORMAP_JET)
    rgb_colored = cv2.cvtColor(bgr_colored, cv2.COLOR_BGR2RGB)
    colorized_image = Image.fromarray(rgb_colored, mode="RGB")

    base_rgb = EnsureRGBSize(factory.IMAGE_SIZE)(original_image)
    overlay_image = Image.blend(base_rgb, colorized_image, alpha=alpha_val)
    return colorized_image, overlay_image


def encode_png_base64(image: Image.Image) -> str:
    """Encode a PIL image as a base64 PNG string for Phase 5 API payloads."""

    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")
