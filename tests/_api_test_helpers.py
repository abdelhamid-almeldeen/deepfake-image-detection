"""Shared test helpers for Phase 5 FastAPI HTTP API Seam test modules."""

from __future__ import annotations

import asyncio
import base64
import io
from pathlib import Path
from typing import Any

import httpx
import torch
from PIL import Image

from src.models import factory
from src.training.export import export_inference_checkpoint

LOCKED_MODELS = ("efficientnetv2_m", "convnext_small", "swinv2_small")


def export_test_checkpoint(
    short_name: str,
    checkpoints_dir: Path,
    *,
    seed: int = 101,
) -> Path:
    torch.manual_seed(seed)
    model = factory.build_model(short_name, pretrained=False)
    metadata = factory.model_metadata(model)
    raw_ckpt = checkpoints_dir / f"{short_name}_raw.pt"
    torch.save(
        {
            **metadata,
            "model_state_dict": model.state_dict(),
            "best_val_roc_auc": 0.91,
            "best_epoch": 3,
        },
        raw_ckpt,
    )
    exported = export_inference_checkpoint(
        raw_ckpt,
        output_path=checkpoints_dir / f"{short_name}_inference.pt",
    )
    raw_ckpt.unlink()
    return exported


def api_request(app: Any, method: str, url: str, **kwargs: Any) -> httpx.Response:
    async def _send() -> httpx.Response:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            return await client.request(method, url, **kwargs)

    return asyncio.run(_send())


def decode_base64_png(payload: str | None) -> Image.Image:
    assert isinstance(payload, str) and len(payload) > 0
    img = Image.open(io.BytesIO(base64.b64decode(payload)))
    img.load()
    assert img.format == "PNG"
    assert img.mode == "RGB"
    assert img.size == (256, 256)
    return img
