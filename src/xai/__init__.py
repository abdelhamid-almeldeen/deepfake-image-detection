"""On-demand Explainable AI (Grad-CAM, SwinV2 attention) and 8GB RAM cleanup utilities."""

from __future__ import annotations

from src.xai.gradcam import generate_gradcam
from src.xai.memory_utils import (
    MemorySnapshot,
    XAIResult,
    cleanup_memory,
    clear_model_gradients,
    count_registered_hooks,
    encode_png_base64,
    get_process_rss_mb,
    normalize_heatmap,
    render_heatmap_overlay,
    track_peak_ram,
)
from src.xai.swin_attention import generate_swin_attention

__all__ = [
    "MemorySnapshot",
    "XAIResult",
    "cleanup_memory",
    "clear_model_gradients",
    "count_registered_hooks",
    "encode_png_base64",
    "generate_gradcam",
    "generate_swin_attention",
    "get_process_rss_mb",
    "normalize_heatmap",
    "render_heatmap_overlay",
    "track_peak_ram",
]
