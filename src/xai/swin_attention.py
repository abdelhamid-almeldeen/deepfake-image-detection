"""Optional on-demand attention-based spatial map extraction for SwinV2-Small."""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from src.models import factory, swinv2
from src.xai.memory_utils import (
    XAIResult,
    build_prediction_summary,
    cleanup_memory,
    clear_model_gradients,
    normalize_heatmap,
    prepare_input_tensor,
    remove_hook_handles,
    render_heatmap_overlay,
    track_peak_ram,
)


def _project_window_attention_to_grid(
    attention: torch.Tensor,
    *,
    window_size: tuple[int, int] | int | None,
    input_resolution: tuple[int, int] | None,
) -> np.ndarray:
    """Reduce ``(num_windows, num_heads, N, N)`` attention weights into a 2-D grid."""

    if attention.dim() != 4:
        raise ValueError(
            f"Expected 4-D window attention tensor (W, H, N, N); got shape {tuple(attention.shape)}."
        )

    num_windows, _num_heads, num_tokens, _ = attention.shape
    # Mean importance received by each key token across all heads and query tokens.
    token_importance = attention.float().mean(dim=1).mean(dim=-2)

    if isinstance(window_size, int):
        wh = ww = int(window_size)
    elif window_size is not None:
        wh, ww = int(window_size[0]), int(window_size[1])
    else:
        root = int(math.isqrt(num_tokens))
        if root * root != num_tokens:
            raise ValueError(f"Cannot infer square window grid from {num_tokens} tokens.")
        wh = ww = root

    if wh * ww != num_tokens:
        raise ValueError(
            f"Window dimensions {wh}x{ww} do not match {num_tokens} attention tokens."
        )

    if num_windows == 1:
        spatial = token_importance.reshape(wh, ww)
    else:
        if input_resolution is None:
            raise ValueError(
                f"Cannot un-partition {num_windows} windows without block input_resolution."
            )
        height, width = int(input_resolution[0]), int(input_resolution[1])
        windows_h = height // wh
        windows_w = width // ww
        if windows_h * windows_w != num_windows:
            raise ValueError(
                f"Input resolution {height}x{width} with {wh}x{ww} windows expects "
                f"{windows_h * windows_w} windows, got {num_windows}."
            )
        spatial = (
            token_importance.reshape(windows_h, windows_w, wh, ww)
            .permute(0, 2, 1, 3)
            .reshape(height, width)
        )

    return spatial.detach().cpu().numpy()


def generate_swin_attention(
    model: nn.Module,
    image: Image.Image,
    *,
    input_tensor: torch.Tensor | None = None,
    alpha: float = 0.45,
    device: str | torch.device | None = None,
) -> XAIResult:
    """Extract final-stage ``swinv2_small`` self-attention weights mapped onto ``256x256``."""

    short_name = factory.get_short_name(model)
    if short_name != "swinv2_small":
        raise ValueError(
            f"SwinV2 attention maps are only supported for 'swinv2_small', got {short_name!r}."
        )

    attn_module = swinv2.get_attention_module(model)
    window_size, input_resolution = swinv2.get_attention_geometry(model)

    was_training = model.training
    model.eval()
    clear_model_gradients(model)

    handles: list[Any] = []
    captured_attention: list[torch.Tensor] = []

    prepared: torch.Tensor | None = None
    logits: torch.Tensor | None = None

    started = time.perf_counter()
    with track_peak_ram() as mem:
        try:
            def _attn_hook(_module: nn.Module, _inputs: Any, output: Any) -> None:
                if not isinstance(output, torch.Tensor):
                    raise TypeError(
                        f"SwinV2 attention hook received {type(output).__name__}; expected torch.Tensor."
                    )
                captured_attention.append(output.detach())

            handles.append(attn_module.register_forward_hook(_attn_hook))

            prepared = prepare_input_tensor(
                model,
                image,
                input_tensor=input_tensor,
                device=device,
            )
            with torch.no_grad():
                logits = model(prepared)
                mem.sample()
                predicted_class, probabilities = build_prediction_summary(logits)

            if not captured_attention:
                raise RuntimeError(
                    "SwinV2 attention hook did not capture any attention tensor."
                )

            spatial_grid = _project_window_attention_to_grid(
                captured_attention[-1],
                window_size=window_size,
                input_resolution=input_resolution,
            )
            heatmap = normalize_heatmap(
                spatial_grid,
                output_size=(factory.IMAGE_SIZE, factory.IMAGE_SIZE),
            )
            heatmap_image, overlay_image = render_heatmap_overlay(
                image,
                heatmap,
                alpha=alpha,
            )
            mem.sample()
        finally:
            remove_hook_handles(handles)
            captured_attention.clear()
            del prepared, logits
            clear_model_gradients(model)
            model.train(was_training)
            cleanup_memory()

    latency_ms = float((time.perf_counter() - started) * 1000.0)
    return XAIResult(
        method="swin_attention",
        short_name=short_name,
        target_class=predicted_class,
        target_label=factory.CLASS_NAMES[predicted_class],
        predicted_class=predicted_class,
        predicted_label=factory.CLASS_NAMES[predicted_class],
        probabilities=probabilities,
        heatmap=heatmap,
        heatmap_image=heatmap_image,
        overlay_image=overlay_image,
        latency_ms=latency_ms,
        peak_ram_mb=mem.peak_rss_mb,
    )
