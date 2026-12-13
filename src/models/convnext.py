"""ConvNeXt-Small (`convnext_small.fb_in22k_ft_in1k`) builder and XAI target."""

from __future__ import annotations

import timm
import torch.nn as nn

MODEL_NAME = "convnext_small.fb_in22k_ft_in1k"
SHORT_NAME = "convnext_small"
NATIVE_XAI_LAYER = "stages[-1]"


def build_model(
    *,
    pretrained: bool = True,
    num_classes: int = 2,
    image_size: int = 256,
) -> nn.Module:
    """Build the locked ConvNeXt-Small binary classifier."""

    if image_size <= 0:
        raise ValueError("image_size must be positive.")
    model = timm.create_model(
        MODEL_NAME,
        pretrained=pretrained,
        num_classes=num_classes,
    )
    return model


def get_target_layer(model: nn.Module) -> nn.Module:
    """Return the final ConvNeXt stage (4-D ``NCHW`` feature map) for Grad-CAM."""

    return model.stages[-1]
