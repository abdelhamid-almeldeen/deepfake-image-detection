"""Model-specific `256x256` preprocessing and artifact-preserving training augmentations.

TODO(Phase 1/2): Resolve per-backbone `timm` mean/std (`0.5` vs. ImageNet stats) and build
train/eval transform pipelines without destructive compression or blur.
"""
