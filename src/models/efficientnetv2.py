"""EfficientNetV2-M (`tf_efficientnetv2_m.in21k_ft_in1k`) builder and XAI target."""

from __future__ import annotations

import timm
import torch.nn as nn

MODEL_NAME = "tf_efficientnetv2_m.in21k_ft_in1k"
SHORT_NAME = "efficientnetv2_m"
NATIVE_XAI_LAYER = "bn2"


def build_model(
    *,
    pretrained: bool = True,
    num_classes: int = 2,
    image_size: int = 256,
) -> nn.Module:
    """Build the locked EfficientNetV2-M binary classifier.

    ``pretrained=False`` keeps offline tests completely network-free. The model
    remains fully convolutional, so pretrained 384px weights transfer cleanly to
    the unified ``256x256`` input.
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
    """Return the post-BN/SiLU head layer used for Grad-CAM / HiResCAM."""

    return model.bn2
