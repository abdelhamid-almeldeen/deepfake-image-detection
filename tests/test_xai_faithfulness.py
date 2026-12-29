"""Real-checkpoint XAI faithfulness and non-collapse regression tests (Issue #19).

Skipped automatically when stripped ``*_inference.pt`` checkpoints or curated
``artifacts/samples/*.png`` images are absent (e.g. clean CI checkouts). Models
are loaded sequentially (single-model cache discipline per ``AGENTS.md`` §5).
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from PIL import Image

from src.data.transforms import build_eval_transform
from src.models import factory
from src.xai import (
    cleanup_memory,
    clear_model_gradients,
    count_registered_hooks,
    generate_gradcam,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CKPT_DIR = REPO_ROOT / "artifacts" / "checkpoints"
SAMPLES_DIR = REPO_ROOT / "artifacts" / "samples"

LOCKED_MODELS = ("efficientnetv2_m", "convnext_small", "swinv2_small")
BENCHMARK_SAMPLES = ("real_004", "fake_004", "fake_005", "fake_001")
FACIAL_FOCUS_MIN_RATIO = {
    "efficientnetv2_m": (0.5, ("real_004", "fake_004", "fake_005")),
}
MIN_MEAN_OCC_CORR = {
    "efficientnetv2_m": 0.0,
    "convnext_small": 0.44,
    "swinv2_small": 0.0,
}
ALL_CURATED_SAMPLES = tuple(f"{cls}_{idx:03d}" for cls in ("real", "fake") for idx in range(1, 7))


def _load_sample(sample_id: str) -> Image.Image:
    path = SAMPLES_DIR / f"{sample_id}.png"
    if not path.is_file():
        pytest.skip(f"Missing curated sample {path}.")
    with Image.open(path) as img:
        return img.convert("RGB")


def _select_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _pearson_corr(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    if af.std() < 1e-12 or bf.std() < 1e-12:
        return 0.0
    return float(np.corrcoef(af, bf)[0, 1])


def _center_border_ratio(heatmap: np.ndarray) -> float:
    center = heatmap[64:192, 64:192]
    mask = np.ones_like(heatmap, dtype=bool)
    mask[16:-16, 16:-16] = False
    border_mean = float(heatmap[mask].mean())
    if border_mean < 1e-8:
        return float("inf") if float(center.mean()) > 0.0 else 0.0
    return float(center.mean()) / border_mean


def _occlusion_sensitivity_map(
    model: torch.nn.Module,
    tensor: torch.Tensor,
    target_class: int,
    *,
    device: torch.device,
    patch: int = 32,
    stride: int = 32,
) -> np.ndarray:
    """Compute positive 32x32 zero-baseline logit-margin drop occlusion sensitivity."""

    height, width = int(tensor.shape[2]), int(tensor.shape[3])
    rows = list(range(0, height - patch + 1, stride))
    cols = list(range(0, width - patch + 1, stride))
    with torch.no_grad():
        base_logits = model(tensor.to(device))
        base_margin = float(
            (base_logits[0, target_class] - base_logits[0, 1 - target_class]).item()
        )
        occluded_batches: list[torch.Tensor] = []
        for r in rows:
            for c in cols:
                occ = tensor.clone()
                occ[:, :, r : r + patch, c : c + patch] = 0.0
                occluded_batches.append(occ)

        drops = np.zeros((len(rows), len(cols)), dtype=np.float32)
        chunk = 16
        for start in range(0, len(occluded_batches), chunk):
            batch = torch.cat(occluded_batches[start : start + chunk], dim=0).to(device)
            logits = model(batch)
            margins = (
                (logits[:, target_class] - logits[:, 1 - target_class])
                .detach()
                .cpu()
                .numpy()
            )
            for offset, margin in enumerate(margins):
                idx = start + offset
                drops[idx // len(cols), idx % len(cols)] = base_margin - float(margin)

    upsampled = cv2.resize(drops, (256, 256), interpolation=cv2.INTER_LINEAR)
    return np.maximum(upsampled, 0.0).astype(np.float32, copy=False)


def _model_eval_context(short_name: str):
    ckpt_path = CKPT_DIR / f"{short_name}_inference.pt"
    if not ckpt_path.is_file():
        pytest.skip(f"Missing inference checkpoint {ckpt_path}.")
    device = _select_device()
    model, _metadata = factory.load_inference_checkpoint(ckpt_path, map_location=device)
    model.eval()
    mean, std = factory.resolve_normalization(model)
    transform = build_eval_transform(mean, std, image_size=factory.IMAGE_SIZE)
    return model, transform, device


@pytest.mark.parametrize("short_name", LOCKED_MODELS)
def test_real_checkpoint_xai_faithfulness_and_non_collapse(short_name: str):
    model, transform, device = _model_eval_context(short_name)
    try:
        # 1. Non-flat, finite, leak-free maps across all 12 curated samples.
        heatmaps: dict[str, np.ndarray] = {}
        for sample_id in ALL_CURATED_SAMPLES:
            image = _load_sample(sample_id)
            result = generate_gradcam(model, image, device=device)
            assert result.heatmap.shape == (256, 256)
            assert np.isfinite(result.heatmap).all()
            assert float(result.heatmap.max() - result.heatmap.min()) > 1e-4, (
                f"{short_name} produced a flat heatmap on {sample_id}."
            )
            assert count_registered_hooks(model) == 0
            assert all(param.grad is None for param in model.parameters())
            heatmaps[sample_id] = result.heatmap

        # 2. Prevent static-blob collapse (old SwinV2 layers[-1] scored +1.000).
        real_vs_fake_corr = _pearson_corr(heatmaps["real_004"], heatmaps["fake_004"])
        assert real_vs_fake_corr < 0.90, (
            f"{short_name} collapsed to a static blob: Corr(real_004, fake_004)={real_vs_fake_corr:.3f}."
        )

        # 3. Positive mean 32x32 Occlusion Sensitivity correlation (old EffV2 scored -0.161).
        occ_corrs: list[float] = []
        for sample_id in BENCHMARK_SAMPLES:
            image = _load_sample(sample_id)
            tensor = transform(image).unsqueeze(0)
            with torch.no_grad():
                logits = model(tensor.to(device))
                pred = int(torch.argmax(logits, dim=1).item())
            occ_map = _occlusion_sensitivity_map(model, tensor, pred, device=device)
            occ_corrs.append(_pearson_corr(heatmaps[sample_id], occ_map))

        mean_occ_corr = float(np.mean(occ_corrs))
        min_occ_corr = MIN_MEAN_OCC_CORR[short_name]
        assert mean_occ_corr > 0.0 and mean_occ_corr >= min_occ_corr, (
            f"{short_name} mean occlusion correlation {mean_occ_corr:.3f} must exceed 0.0 "
            f"and meet threshold >= {min_occ_corr:.2f} "
            f"({dict(zip(BENCHMARK_SAMPLES, [round(c, 3) for c in occ_corrs]))})."
        )

        # 4. Facial focus check (EfficientNetV2-M focuses on the face rather than borders).
        focus_rule = FACIAL_FOCUS_MIN_RATIO.get(short_name)
        if focus_rule is not None:
            min_ratio, sample_ids = focus_rule
            for sample_id in sample_ids:
                ratio = _center_border_ratio(heatmaps[sample_id])
                assert ratio > min_ratio, (
                    f"{short_name} center/border ratio on {sample_id} was {ratio:.3f} <= {min_ratio}."
                )
    finally:
        clear_model_gradients(model)
        del model
        cleanup_memory()
