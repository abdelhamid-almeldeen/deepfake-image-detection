"""Local FastAPI HTTP API Seam tests for Phase 5a (Issue #6).

Drives ``src.app.main.create_app`` through ``httpx.AsyncClient`` +
``httpx.ASGITransport`` using lightweight ``pretrained=False`` inference
checkpoints, synthetic PIL images, corrupted/empty uploads, and static frontend
build fixtures.
"""

from __future__ import annotations

import asyncio
import base64
import io
from pathlib import Path
from typing import Any
import weakref

import httpx
import numpy as np
import pytest
import torch
from PIL import Image

from src.app import inference_service as inference_service_module
from src.app.main import create_app
from src.models import factory
from src.training.export import export_inference_checkpoint
from src.xai import gradcam as gradcam_module
from src.xai.memory_utils import count_registered_hooks

LOCKED_MODELS = ("efficientnetv2_m", "convnext_small", "swinv2_small")


def _export_test_checkpoint(short_name: str, checkpoints_dir: Path) -> Path:
    torch.manual_seed(101)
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


def _request(app: Any, method: str, url: str, **kwargs: Any) -> httpx.Response:
    async def _send() -> httpx.Response:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            return await client.request(method, url, **kwargs)

    return asyncio.run(_send())


def _synthetic_image_bytes(
    *,
    seed: int = 17,
    size: tuple[int, int] = (256, 256),
    mode: str = "RGB",
    image_format: str = "PNG",
) -> bytes:
    rng = np.random.default_rng(seed)
    channels = 4 if mode == "RGBA" else 3
    pixels = rng.integers(0, 256, (size[1], size[0], channels), dtype=np.uint8)
    img = Image.fromarray(pixels, mode=mode)
    buf = io.BytesIO()
    img.save(buf, format=image_format)
    return buf.getvalue()


def _decode_base64_png(payload: str | None) -> Image.Image:
    assert isinstance(payload, str) and len(payload) > 0
    img = Image.open(io.BytesIO(base64.b64decode(payload)))
    img.load()
    assert img.format == "PNG"
    assert img.mode == "RGB"
    assert img.size == (256, 256)
    return img


@pytest.fixture(scope="module")
def all_test_checkpoints(tmp_path_factory: pytest.TempPathFactory) -> Path:
    checkpoints_dir = tmp_path_factory.mktemp("phase5a_checkpoints")
    for short_name in LOCKED_MODELS:
        _export_test_checkpoint(short_name, checkpoints_dir)
    return checkpoints_dir


def test_health_reports_readiness_device_checkpoints_cache_and_ram(
    tmp_path: Path,
    all_test_checkpoints: Path,
) -> None:
    empty_ckpts = tmp_path / "empty_ckpts"
    empty_ckpts.mkdir()
    app_empty = create_app(
        checkpoints_dir=empty_ckpts,
        frontend_dist_dir=tmp_path / "missing_dist",
        device="cpu",
    )
    resp_empty = _request(app_empty, "GET", "/api/health")
    assert resp_empty.status_code == 200
    body_empty = resp_empty.json()
    assert body_empty["status"] == "ok"
    assert body_empty["ready"] is False
    assert body_empty["device"] == "cpu"
    assert body_empty["cached_model"] is None
    assert isinstance(body_empty["ram_mb"], (int, float))
    assert body_empty["ram_mb"] > 0.0
    assert body_empty["image_size"] == 256
    assert [m["short_name"] for m in body_empty["models"]] == list(LOCKED_MODELS)
    assert all(m["checkpoint_available"] is False for m in body_empty["models"])

    partial_ckpts = tmp_path / "partial_ckpts"
    partial_ckpts.mkdir()
    (partial_ckpts / "swinv2_small_inference.pt").symlink_to(
        all_test_checkpoints / "swinv2_small_inference.pt"
    )
    app_partial = create_app(
        checkpoints_dir=partial_ckpts,
        frontend_dist_dir=tmp_path / "missing_dist",
        device="cpu",
    )
    resp_partial = _request(app_partial, "GET", "/api/health")
    assert resp_partial.status_code == 200
    body_partial = resp_partial.json()
    assert body_partial["ready"] is True
    by_name = {m["short_name"]: m for m in body_partial["models"]}
    assert by_name["swinv2_small"]["checkpoint_available"] is True
    assert by_name["swinv2_small"]["supports_swin_attention"] is True
    assert by_name["efficientnetv2_m"]["checkpoint_available"] is False
    assert by_name["efficientnetv2_m"]["supports_swin_attention"] is False
    assert by_name["convnext_small"]["checkpoint_available"] is False
    assert by_name["convnext_small"]["supports_swin_attention"] is False
    assert by_name["efficientnetv2_m"]["model_name"] == "tf_efficientnetv2_m.in21k_ft_in1k"
    assert by_name["convnext_small"]["model_name"] == "convnext_small.fb_in22k_ft_in1k"
    assert by_name["swinv2_small"]["model_name"] == "swinv2_small_window8_256.ms_in1k"


def test_predict_none_returns_probabilities_telemetry_and_updates_cached_model(
    tmp_path: Path,
    all_test_checkpoints: Path,
) -> None:
    app = create_app(
        checkpoints_dir=all_test_checkpoints,
        frontend_dist_dir=tmp_path / "missing_dist",
        device="cpu",
    )
    image_bytes = _synthetic_image_bytes(size=(320, 200), mode="RGBA", image_format="PNG")

    resp = _request(
        app,
        "POST",
        "/api/predict",
        files={"file": ("sample.png", image_bytes, "image/png")},
        data={"model": "convnext_small", "xai": "none"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["model"] == "convnext_small"
    assert body["model_name"] == "convnext_small.fb_in22k_ft_in1k"
    assert body["predicted_class"] in ("real", "fake")
    assert set(body["probabilities"]) == {"real", "fake"}
    assert sum(body["probabilities"].values()) == pytest.approx(1.0, abs=1e-4)
    assert body["confidence"] == pytest.approx(max(body["probabilities"].values()), abs=1e-6)
    assert body["xai_method"] == "none"
    assert body["inference_latency_ms"] > 0.0
    assert body["xai_latency_ms"] == 0.0
    assert body["peak_ram_mb"] > 0.0
    assert body["device"] == "cpu"
    assert body["original_base64"] is None
    assert body["heatmap_base64"] is None
    assert body["overlay_base64"] is None

    health = _request(app, "GET", "/api/health").json()
    assert health["cached_model"] == "convnext_small"


def test_predict_rejects_invalid_uploads_and_missing_checkpoints(
    tmp_path: Path,
    all_test_checkpoints: Path,
) -> None:
    partial_ckpts = tmp_path / "partial"
    partial_ckpts.mkdir()
    (partial_ckpts / "convnext_small_inference.pt").symlink_to(
        all_test_checkpoints / "convnext_small_inference.pt"
    )
    app = create_app(
        checkpoints_dir=partial_ckpts,
        frontend_dist_dir=tmp_path / "missing_dist",
        device="cpu",
    )
    valid_bytes = _synthetic_image_bytes()

    # Empty upload -> 400
    resp_empty = _request(
        app,
        "POST",
        "/api/predict",
        files={"file": ("empty.png", b"", "image/png")},
        data={"model": "convnext_small", "xai": "none"},
    )
    assert resp_empty.status_code == 400
    assert resp_empty.json()["error"] == "empty_file"
    assert resp_empty.json()["message"]

    # Corrupted upload -> 400
    resp_corrupt = _request(
        app,
        "POST",
        "/api/predict",
        files={"file": ("bad.png", b"\x89PNG\r\n\x1a\nnot-valid-png", "image/png")},
        data={"model": "convnext_small", "xai": "none"},
    )
    assert resp_corrupt.status_code == 400
    assert resp_corrupt.json()["error"] == "invalid_image"

    # Unknown model -> 422
    resp_unknown_model = _request(
        app,
        "POST",
        "/api/predict",
        files={"file": ("ok.png", valid_bytes, "image/png")},
        data={"model": "resnet50", "xai": "none"},
    )
    assert resp_unknown_model.status_code == 422
    assert resp_unknown_model.json()["message"]

    # Invalid alpha -> 422
    resp_bad_alpha = _request(
        app,
        "POST",
        "/api/predict",
        files={"file": ("ok.png", valid_bytes, "image/png")},
        data={"model": "convnext_small", "xai": "none", "alpha": "1.5"},
    )
    assert resp_bad_alpha.status_code == 422

    # Unknown XAI method -> 422 invalid_xai_method
    resp_bad_xai = _request(
        app,
        "POST",
        "/api/predict",
        files={"file": ("ok.png", valid_bytes, "image/png")},
        data={"model": "convnext_small", "xai": "invalid"},
    )
    assert resp_bad_xai.status_code == 422
    assert resp_bad_xai.json()["error"] == "invalid_xai_method"

    # Warm convnext_small first, then request missing checkpoint -> 503 without losing cache
    assert (
        _request(
            app,
            "POST",
            "/api/predict",
            files={"file": ("ok.png", valid_bytes, "image/png")},
            data={"model": "convnext_small", "xai": "none"},
        ).status_code
        == 200
    )
    resp_missing = _request(
        app,
        "POST",
        "/api/predict",
        files={"file": ("ok.png", valid_bytes, "image/png")},
        data={"model": "efficientnetv2_m", "xai": "none"},
    )
    assert resp_missing.status_code == 503
    missing_body = resp_missing.json()
    assert missing_body["error"] == "checkpoint_unavailable"
    assert "efficientnetv2_m_inference.pt" in missing_body["message"]
    assert _request(app, "GET", "/api/health").json()["cached_model"] == "convnext_small"

    # Oversized payload and decompression-bomb pixel limit -> 400
    app_tight_bytes = create_app(
        checkpoints_dir=partial_ckpts,
        frontend_dist_dir=tmp_path / "missing_dist",
        device="cpu",
        max_upload_bytes=128,
    )
    resp_oversize = _request(
        app_tight_bytes,
        "POST",
        "/api/predict",
        files={"file": ("big.png", valid_bytes, "image/png")},
        data={"model": "convnext_small", "xai": "none"},
    )
    assert resp_oversize.status_code == 400
    assert resp_oversize.json()["error"] == "payload_too_large"

    app_tight_pixels = create_app(
        checkpoints_dir=partial_ckpts,
        frontend_dist_dir=tmp_path / "missing_dist",
        device="cpu",
        max_image_pixels=1000,
    )
    resp_bomb = _request(
        app_tight_pixels,
        "POST",
        "/api/predict",
        files={"file": ("bomb.png", _synthetic_image_bytes(size=(100, 100)), "image/png")},
        data={"model": "convnext_small", "xai": "none"},
    )
    assert resp_bomb.status_code == 400
    assert resp_bomb.json()["error"] == "image_too_large"


@pytest.mark.parametrize("short_name", LOCKED_MODELS)
def test_predict_gradcam_across_all_locked_models(
    tmp_path: Path,
    all_test_checkpoints: Path,
    short_name: str,
) -> None:
    app = create_app(
        checkpoints_dir=all_test_checkpoints,
        frontend_dist_dir=tmp_path / "missing_dist",
        device="cpu",
    )
    resp = _request(
        app,
        "POST",
        "/api/predict",
        files={"file": ("test.png", _synthetic_image_bytes(size=(300, 240)), "image/png")},
        data={"model": short_name, "xai": "gradcam", "alpha": "0.5"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["model"] == short_name
    assert body["xai_method"] == "gradcam"
    assert set(body["probabilities"]) == {"real", "fake"}
    assert sum(body["probabilities"].values()) == pytest.approx(1.0, abs=1e-4)
    assert body["inference_latency_ms"] > 0.0
    assert body["xai_latency_ms"] > 0.0
    assert body["peak_ram_mb"] > 0.0

    _decode_base64_png(body["original_base64"])
    _decode_base64_png(body["heatmap_base64"])
    _decode_base64_png(body["overlay_base64"])
    assert body["heatmap_base64"] != body["original_base64"]


def test_predict_swin_attention_succeeds_for_swinv2_and_rejects_cnns(
    tmp_path: Path,
    all_test_checkpoints: Path,
) -> None:
    app = create_app(
        checkpoints_dir=all_test_checkpoints,
        frontend_dist_dir=tmp_path / "missing_dist",
        device="cpu",
    )
    image_bytes = _synthetic_image_bytes()

    resp_ok = _request(
        app,
        "POST",
        "/api/predict",
        files={"file": ("test.png", image_bytes, "image/png")},
        data={"model": "swinv2_small", "xai": "swin_attention", "alpha": "0.45"},
    )
    assert resp_ok.status_code == 200
    body_ok = resp_ok.json()
    assert body_ok["model"] == "swinv2_small"
    assert body_ok["xai_method"] == "swin_attention"
    assert body_ok["inference_latency_ms"] > 0.0
    assert body_ok["xai_latency_ms"] > 0.0
    assert body_ok["peak_ram_mb"] > 0.0
    _decode_base64_png(body_ok["original_base64"])
    _decode_base64_png(body_ok["heatmap_base64"])
    _decode_base64_png(body_ok["overlay_base64"])

    for cnn_name in ("efficientnetv2_m", "convnext_small"):
        resp_bad = _request(
            app,
            "POST",
            "/api/predict",
            files={"file": ("test.png", image_bytes, "image/png")},
            data={"model": cnn_name, "xai": "swin_attention"},
        )
        assert resp_bad.status_code == 422
        assert resp_bad.json()["error"] == "unsupported_xai_combination"


def test_single_model_cache_eviction_and_zero_leaked_hooks_on_success_and_failure(
    tmp_path: Path,
    all_test_checkpoints: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loaded_refs: list[tuple[str, weakref.ref[torch.nn.Module]]] = []
    real_loader = factory.load_inference_checkpoint

    def _tracking_loader(path: Path | str, map_location: str | torch.device = "cpu"):
        model, metadata = real_loader(path, map_location=map_location)
        loaded_refs.append((metadata["short_name"], weakref.ref(model)))
        return model, metadata

    monkeypatch.setattr(factory, "load_inference_checkpoint", _tracking_loader)

    cleanup_calls = {"count": 0}
    real_cleanup = inference_service_module.cleanup_memory

    def _counting_cleanup() -> None:
        cleanup_calls["count"] += 1
        real_cleanup()

    monkeypatch.setattr(inference_service_module, "cleanup_memory", _counting_cleanup)

    app = create_app(
        checkpoints_dir=all_test_checkpoints,
        frontend_dist_dir=tmp_path / "missing_dist",
        device="cpu",
    )
    image_bytes = _synthetic_image_bytes()

    sequence = [
        ("efficientnetv2_m", "gradcam"),
        ("convnext_small", "gradcam"),
        ("swinv2_small", "swin_attention"),
        ("swinv2_small", "gradcam"),
        ("efficientnetv2_m", "none"),
    ]
    for model_name, xai_mode in sequence:
        resp = _request(
            app,
            "POST",
            "/api/predict",
            files={"file": ("img.png", image_bytes, "image/png")},
            data={"model": model_name, "xai": xai_mode},
        )
        assert resp.status_code == 200
        health = _request(app, "GET", "/api/health").json()
        assert health["cached_model"] == model_name

        # Only the most recently loaded model should still be alive in memory.
        alive = [(name, ref()) for name, ref in loaded_refs if ref() is not None]
        assert len(alive) == 1
        assert alive[0][0] == model_name
        live_model = alive[0][1]
        assert live_model is not None
        assert count_registered_hooks(live_model) == 0
        assert all(param.grad is None for param in live_model.parameters())
        del alive, live_model

    # Switching 3 times (efficientnetv2_m -> convnext_small -> swinv2_small -> efficientnetv2_m)
    # should load 4 model instances total (the 4th step reuses cached swinv2_small).
    assert [name for name, _ in loaded_refs] == [
        "efficientnetv2_m",
        "convnext_small",
        "swinv2_small",
        "efficientnetv2_m",
    ]
    assert cleanup_calls["count"] >= len(sequence)

    # Forced failure inside Grad-CAM must still leave zero leaked hooks and None grads.
    def _boom(*_args: Any, **_kwargs: Any):
        raise RuntimeError("injected XAI failure")

    monkeypatch.setattr(gradcam_module, "render_heatmap_overlay", _boom)
    resp_fail = _request(
        app,
        "POST",
        "/api/predict",
        files={"file": ("img.png", image_bytes, "image/png")},
        data={"model": "efficientnetv2_m", "xai": "gradcam"},
    )
    assert resp_fail.status_code == 500
    assert resp_fail.json()["error"] == "xai_failed"

    alive_after_fail = [ref() for _, ref in loaded_refs if ref() is not None]
    assert len(alive_after_fail) == 1
    assert count_registered_hooks(alive_after_fail[0]) == 0
    assert all(param.grad is None for param in alive_after_fail[0].parameters())


def test_static_frontend_serving_and_absent_dist_fallback(
    tmp_path: Path,
    all_test_checkpoints: Path,
) -> None:
    empty_ckpts = tmp_path / "empty_ckpts"
    empty_ckpts.mkdir()

    # 1. Absent frontend/dist -> informative fallback at /, while /api/health works
    missing_dist = tmp_path / "missing_dist"
    app_fallback = create_app(
        checkpoints_dir=empty_ckpts,
        frontend_dist_dir=missing_dist,
        device="cpu",
    )
    resp_root_missing = _request(app_fallback, "GET", "/")
    assert resp_root_missing.status_code == 200
    assert "npm run build" in resp_root_missing.text
    assert "/api/health" in resp_root_missing.text
    assert _request(app_fallback, "GET", "/api/health").status_code == 200

    # 2. Built frontend/dist fixture -> serves index.html and /assets/* without shadowing /api/*
    dist_dir = tmp_path / "frontend_dist"
    assets_dir = dist_dir / "assets"
    assets_dir.mkdir(parents=True)
    (dist_dir / "index.html").write_text(
        "<!doctype html><html><body><div id='root'>Deepfake XAI UI</div></body></html>",
        encoding="utf-8",
    )
    (assets_dir / "app-123.js").write_text("console.log('phase5a-ui');", encoding="utf-8")

    app_static = create_app(
        checkpoints_dir=all_test_checkpoints,
        frontend_dist_dir=dist_dir,
        device="cpu",
    )
    resp_index = _request(app_static, "GET", "/")
    assert resp_index.status_code == 200
    assert "text/html" in resp_index.headers["content-type"]
    assert "Deepfake XAI UI" in resp_index.text

    resp_asset = _request(app_static, "GET", "/assets/app-123.js")
    assert resp_asset.status_code == 200
    assert "phase5a-ui" in resp_asset.text

    # /api/* routes remain active and unknown /api/* routes return 404 JSON, not index.html
    assert _request(app_static, "GET", "/api/health").status_code == 200
    resp_api_404 = _request(app_static, "GET", "/api/nonexistent")
    assert resp_api_404.status_code == 404
    assert resp_api_404.json()["error"] == "http_404"

    resp_predict = _request(
        app_static,
        "POST",
        "/api/predict",
        files={"file": ("test.png", _synthetic_image_bytes(), "image/png")},
        data={"model": "convnext_small", "xai": "none"},
    )
    assert resp_predict.status_code == 200




