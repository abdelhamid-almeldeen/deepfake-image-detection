"""On-demand HiResCAM (Grad-CAM API) generator for the three locked backbones."""

from __future__ import annotations

import time
from typing import Any

import torch
import torch.nn as nn
from PIL import Image

from src.models import factory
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


def generate_gradcam(
    model: nn.Module,
    image: Image.Image,
    *,
    input_tensor: torch.Tensor | None = None,
    target_class: int | None = None,
    alpha: float = 0.45,
    device: str | torch.device | None = None,
) -> XAIResult:
    """Compute an on-demand ``256x256`` HiResCAM explanation with full cleanup.

    Preserves ``method="gradcam"`` and the original public signature for API and
    frontend compatibility while using elementwise HiResCAM weighting and a
    binary logit-contrast target score when ``logits.shape[1] == 2``.
    """

    if target_class is not None and (
        isinstance(target_class, bool)
        or not isinstance(target_class, int)
        or target_class not in (0, 1)
    ):
        raise ValueError(f"target_class must be 0 ('real'), 1 ('fake'), or None; got {target_class!r}.")

    short_name = factory.get_short_name(model)
    target_layer = factory.get_target_layer(model)
    reshape_transform = factory.get_reshape_transform(model)

    was_training = model.training
    model.eval()
    clear_model_gradients(model)

    handles: list[Any] = []
    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []

    prepared: torch.Tensor | None = None
    tensor_input: torch.Tensor | None = None
    logits: torch.Tensor | None = None
    score: torch.Tensor | None = None
    act_map: torch.Tensor | None = None
    grad_map: torch.Tensor | None = None
    cam: torch.Tensor | None = None

    started = time.perf_counter()
    with track_peak_ram() as mem:
        try:
            def _forward_hook(_module: nn.Module, _inputs: Any, output: Any) -> None:
                if not isinstance(output, torch.Tensor):
                    raise TypeError(
                        f"Grad-CAM target layer returned {type(output).__name__}; expected torch.Tensor."
                    )
                activations.append(output.detach())
                if output.requires_grad:
                    handles.append(
                        output.register_hook(lambda grad: gradients.append(grad.detach()))
                    )

            handles.append(target_layer.register_forward_hook(_forward_hook))

            prepared = prepare_input_tensor(
                model,
                image,
                input_tensor=input_tensor,
                device=device,
            )
            with torch.enable_grad():
                tensor_input = prepared.detach().requires_grad_(True)
                logits = model(tensor_input)
                predicted_class, probabilities = build_prediction_summary(logits)
                resolved_target = (
                    int(target_class) if target_class is not None else predicted_class
                )
                score = (
                    logits[0, resolved_target] - logits[0, 1 - resolved_target]
                    if logits.dim() == 2 and logits.shape[1] == 2
                    else logits[0, resolved_target]
                )
                score.backward()
                mem.sample()

            if not activations:
                raise RuntimeError(
                    f"Grad-CAM forward hook did not capture activations for {short_name!r}."
                )
            if not gradients:
                raise RuntimeError(
                    f"Grad-CAM backward hook did not capture gradients for {short_name!r}."
                )

            act_map = activations[-1]
            grad_map = gradients[-1]
            if reshape_transform is not None:
                act_map = reshape_transform(act_map)
                grad_map = reshape_transform(grad_map)

            if act_map.dim() != 4 or grad_map.dim() != 4:
                raise ValueError(
                    f"Expected 4-D NCHW feature and gradient maps after reshape; got "
                    f"{tuple(act_map.shape)} and {tuple(grad_map.shape)}."
                )

            cam = torch.relu((grad_map.float() * act_map.float()).sum(dim=1)).squeeze(0)
            heatmap = normalize_heatmap(
                cam.detach().cpu().numpy(),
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
            activations.clear()
            gradients.clear()
            del prepared, tensor_input, logits, score, act_map, grad_map, cam
            clear_model_gradients(model)
            model.train(was_training)
            cleanup_memory()

    latency_ms = float((time.perf_counter() - started) * 1000.0)
    return XAIResult(
        method="gradcam",
        short_name=short_name,
        target_class=resolved_target,
        target_label=factory.CLASS_NAMES[resolved_target],
        predicted_class=predicted_class,
        predicted_label=factory.CLASS_NAMES[predicted_class],
        probabilities=probabilities,
        heatmap=heatmap,
        heatmap_image=heatmap_image,
        overlay_image=overlay_image,
        latency_ms=latency_ms,
        peak_ram_mb=mem.peak_rss_mb,
    )
