"""SwinV2-Small (`swinv2_small_window8_256.ms_in1k`) builder, XAI target, and reshape."""

from __future__ import annotations

import math

import timm
import torch
import torch.nn as nn

MODEL_NAME = "swinv2_small_window8_256.ms_in1k"
SHORT_NAME = "swinv2_small"
NATIVE_XAI_LAYER = "layers[-2]"


def build_model(
    *,
    pretrained: bool = True,
    num_classes: int = 2,
    image_size: int = 256,
) -> nn.Module:
    """Build the locked SwinV2-Small binary classifier.

    ``swinv2_small_window8_256`` is natively trained at ``256x256`` with
    ``window_size=8``, so the default ``timm`` geometry already matches the
    project contract.
    """

    if image_size <= 0:
        raise ValueError("image_size must be positive.")
    model = timm.create_model(
        MODEL_NAME,
        pretrained=pretrained,
        num_classes=num_classes,
    )
    return model


def get_target_layer(model: nn.Module) -> nn.Module:
    """Return the penultimate ``16x16`` SwinV2 stage for HiResCAM / Grad-CAM."""

    return model.layers[-2]


def get_attention_module(model: nn.Module) -> nn.Module:
    """Return the final-stage ``WindowAttention`` probability module for SwinV2."""

    attn = model.layers[-1].blocks[-1].attn
    attn_drop = getattr(attn, "attn_drop", None)
    return attn_drop if attn_drop is not None else attn.softmax


def get_attention_geometry(
    model: nn.Module,
) -> tuple[tuple[int, int] | int | None, tuple[int, int] | None]:
    """Return ``(window_size, input_resolution)`` for the final SwinV2 attention block."""

    final_block = model.layers[-1].blocks[-1]
    return (
        getattr(final_block, "window_size", None),
        getattr(final_block, "input_resolution", None),
    )


def _to_nchw(tensor: torch.Tensor, height: int | None, width: int | None) -> torch.Tensor:
    if tensor.dim() == 4:
        # Modern timm SwinV2 stages commonly emit NHWC ``(B, H, W, C)``; also
        # accept an already-NCHW tensor. The channel axis is normally the
        # largest, which disambiguates non-square spatial grids too.
        channel_first = tensor.shape[1] >= tensor.shape[2] and tensor.shape[1] >= tensor.shape[3]
        channel_last = tensor.shape[3] >= tensor.shape[1] and tensor.shape[3] >= tensor.shape[2]
        if channel_last and not channel_first:
            return tensor.permute(0, 3, 1, 2)
        if channel_first and not channel_last:
            return tensor
        # Ambiguous square/channel dimensions: preserve the documented NHWC
        # default unless the middle axes clearly look like channels.
        if tensor.shape[1] == tensor.shape[2] and tensor.shape[-1] != tensor.shape[1]:
            return tensor.permute(0, 3, 1, 2)
        if tensor.shape[2] == tensor.shape[3] and tensor.shape[1] != tensor.shape[2]:
            return tensor
        return tensor.permute(0, 3, 1, 2)

    if tensor.dim() == 3:
        # Token layout ``(B, L, C)``. Infer a square spatial grid, or use the
        # explicitly supplied height/width.
        batch, length, channels = tensor.shape
        if height is None or width is None:
            root = int(math.isqrt(length))
            if root * root != length:
                raise ValueError(
                    f"Cannot reshape {length} tokens into a square spatial grid; "
                    "pass explicit height and width."
                )
            height = width = root
        if height * width != length:
            raise ValueError(
                f"Requested {height}x{width} grid does not match {length} tokens."
            )
        return tensor.reshape(batch, height, width, channels).permute(0, 3, 1, 2)

    raise ValueError(
        f"Unsupported SwinV2 feature layout with {tensor.dim()} dimensions; "
        "expected 4-D NHWC/NCHW or 3-D tokens."
    )


def reshape_transform(
    tensor: torch.Tensor,
    height: int | None = None,
    width: int | None = None,
) -> torch.Tensor:
    """Convert a SwinV2 stage output to ``(B, C, H, W)`` for Grad-CAM.

    Handles both modern ``timm >= 1.0`` 4-D NHWC outputs and legacy 3-D token
    outputs dynamically, without hardcoding the final ``8x8`` grid.
    """

    return _to_nchw(tensor, height, width).contiguous()
