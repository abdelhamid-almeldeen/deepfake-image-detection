"""Local FastAPI HTTP API Seam tests for Phase 5b (Issue #7).

Drives ``src.app.main.create_app`` through ``httpx.AsyncClient`` +
``httpx.ASGITransport`` using lightweight ``pretrained=False`` inference
checkpoints, synthetic PIL images, and Phase 3 curated sample fixtures.
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any
import weakref

import numpy as np
import pytest
import torch
from PIL import Image

from src.app import inference_service as inference_service_module
from src.app.main import create_app
from src.models import factory
from src.xai.memory_utils import cleanup_memory, count_registered_hooks, get_process_rss_mb
from tests._api_test_helpers import (
    LOCKED_MODELS,
    api_request as _request,
    decode_base64_png as _decode_base64_png,
    export_test_checkpoint as _export_test_checkpoint,
)


def _write_synthetic_png(path: Path, *, seed: int, size: tuple[int, int] = (256, 256)) -> bytes:
    rng = np.random.default_rng(seed)
    pixels = rng.integers(0, 256, (size[1], size[0], 3), dtype=np.uint8)
    img = Image.fromarray(pixels, mode="RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    raw = buf.getvalue()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    return raw


def _build_curated_samples_dir(base_dir: Path) -> Path:
    samples_dir = base_dir / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)
    _write_synthetic_png(samples_dir / "real_001.png", seed=11)
    _write_synthetic_png(samples_dir / "fake_001.png", seed=29)

    index_payload = {
        "generated_at": "2026-12-14T00:00:00+00:00",
        "count": 2,
        "samples": [
            {
                "id": "real_001",
                "sample_id": "test_0001",
                "label": 0,
                "label_name": "real",
                "filename": "real_001.png",
                "width": 256,
                "height": 256,
                "category": "clear",
                "predictions": {
                    "convnext_small": {
                        "predicted_label": 0,
                        "predicted_label_name": "real",
                        "prob_real": 0.91,
                        "prob_fake": 0.09,
                        "correct": True,
                    }
                },
            },
            {
                "id": "fake_001",
                "sample_id": "test_0002",
                "label": 1,
                "label_name": "fake",
                "filename": "fake_001.png",
                "width": 256,
                "height": 256,
                "category": "challenging",
                "predictions": {
                    "convnext_small": {
                        "predicted_label": 0,
                        "predicted_label_name": "real",
                        "prob_real": 0.62,
                        "prob_fake": 0.38,
                        "correct": False,
                    }
                },
            },
        ],
    }
    (samples_dir / "index.json").write_text(json.dumps(index_payload), encoding="utf-8")
    return samples_dir


@pytest.fixture(scope="module")
def all_test_checkpoints(tmp_path_factory: pytest.TempPathFactory) -> Path:
    checkpoints_dir = tmp_path_factory.mktemp("phase5b_checkpoints")
    for short_name in LOCKED_MODELS:
        _export_test_checkpoint(short_name, checkpoints_dir)
    return checkpoints_dir


def test_samples_listing_and_graceful_empty_degradation(
    tmp_path: Path,
    all_test_checkpoints: Path,
) -> None:
    # 1. Missing samples_dir -> 200 with count=0, samples=[]
    app_missing = create_app(
        checkpoints_dir=all_test_checkpoints,
        samples_dir=tmp_path / "does_not_exist",
        frontend_dist_dir=tmp_path / "missing_dist",
        device="cpu",
    )
    resp_missing = _request(app_missing, "GET", "/api/samples")
    assert resp_missing.status_code == 200
    assert resp_missing.json() == {"count": 0, "samples": [], "generated_at": None}

    # 2. Empty index.json -> 200 with count=0, samples=[]
    empty_samples = tmp_path / "empty_samples"
    empty_samples.mkdir()
    (empty_samples / "index.json").write_text(
        json.dumps({"generated_at": "2026-12-14T00:00:00+00:00", "count": 0, "samples": []}),
        encoding="utf-8",
    )
    app_empty = create_app(
        checkpoints_dir=all_test_checkpoints,
        samples_dir=empty_samples,
        frontend_dist_dir=tmp_path / "missing_dist",
        device="cpu",
    )
    resp_empty = _request(app_empty, "GET", "/api/samples")
    assert resp_empty.status_code == 200
    body_empty = resp_empty.json()
    assert body_empty["count"] == 0
    assert body_empty["samples"] == []

    # 3. Populated curated samples matching Phase 3 index.json schema
    samples_dir = _build_curated_samples_dir(tmp_path)
    app_ok = create_app(
        checkpoints_dir=all_test_checkpoints,
        samples_dir=samples_dir,
        frontend_dist_dir=tmp_path / "missing_dist",
        device="cpu",
    )
    resp_ok = _request(app_ok, "GET", "/api/samples")
    assert resp_ok.status_code == 200
    body_ok = resp_ok.json()
    assert body_ok["count"] == 2
    assert len(body_ok["samples"]) == 2
    first = body_ok["samples"][0]
    assert first["id"] == "real_001"
    assert first["label"] == 0
    assert first["label_name"] == "real"
    assert first["filename"] == "real_001.png"
    assert first["image_url"] == "/api/samples/real_001/image"
    assert first["width"] == 256
    assert first["height"] == 256
    assert first["category"] == "clear"
    assert "convnext_small" in first["predictions"]

    # 4. Malformed entries (e.g., invalid label, boolean label, non-positive dims, bad label_name)
    # are skipped gracefully without crashing GET /api/samples with 500.
    index_path = samples_dir / "index.json"
    malformed_payload = json.loads(index_path.read_text(encoding="utf-8"))
    malformed_payload["samples"].extend(
        [
            {
                "id": "bad_label_out_of_range",
                "label": 2,
                "label_name": "fake",
                "filename": "real_001.png",
                "width": 256,
                "height": 256,
            },
            {
                "id": "bad_bool_label",
                "label": True,
                "filename": "real_001.png",
                "width": 256,
                "height": 256,
            },
            {
                "id": "bad_zero_width",
                "label": 0,
                "label_name": "real",
                "filename": "real_001.png",
                "width": 0,
                "height": 256,
            },
            {
                "id": "bad_label_name",
                "label": 0,
                "label_name": "wrong",
                "filename": "real_001.png",
                "width": 256,
                "height": 256,
            },
        ]
    )
    index_path.write_text(json.dumps(malformed_payload), encoding="utf-8")
    resp_filtered = _request(app_ok, "GET", "/api/samples")
    assert resp_filtered.status_code == 200
    filtered_body = resp_filtered.json()
    assert filtered_body["count"] == 2
    assert [item["id"] for item in filtered_body["samples"]] == ["real_001", "fake_001"]


def test_sample_image_serving_unknown_and_path_traversal(
    tmp_path: Path,
    all_test_checkpoints: Path,
) -> None:
    samples_dir = _build_curated_samples_dir(tmp_path)
    secret_file = tmp_path / "outside.png"
    _write_synthetic_png(secret_file, seed=99)

    # Inject a tampered entry attempting path traversal inside index.json
    index_path = samples_dir / "index.json"
    index_data = json.loads(index_path.read_text(encoding="utf-8"))
    index_data["samples"].append(
        {
            "id": "escape_attempt",
            "label": 0,
            "label_name": "real",
            "filename": "../outside.png",
            "width": 256,
            "height": 256,
        }
    )
    index_path.write_text(json.dumps(index_data), encoding="utf-8")

    app = create_app(
        checkpoints_dir=all_test_checkpoints,
        samples_dir=samples_dir,
        frontend_dist_dir=tmp_path / "missing_dist",
        device="cpu",
    )

    # Valid sample PNG retrieval
    resp_ok = _request(app, "GET", "/api/samples/fake_001/image")
    assert resp_ok.status_code == 200
    assert resp_ok.headers["content-type"].startswith("image/png")
    img = Image.open(io.BytesIO(resp_ok.content))
    img.load()
    assert img.size == (256, 256)

    # Unknown sample ID -> structured 404
    resp_missing = _request(app, "GET", "/api/samples/does_not_exist/image")
    assert resp_missing.status_code == 404
    assert resp_missing.json()["error"] == "sample_not_found"

    # Unsafe IDs / traversal attempts -> blocked with 400 or 404
    for bad_url in (
        "/api/samples/..%2Foutside/image",
        "/api/samples/escape_attempt/image",
        "/api/samples/..%5Coutside/image",
    ):
        resp_bad = _request(app, "GET", bad_url)
        assert resp_bad.status_code in (400, 404)
        assert "error" in resp_bad.json()


def test_predict_accepts_sample_id_and_validates_input_source(
    tmp_path: Path,
    all_test_checkpoints: Path,
) -> None:
    samples_dir = _build_curated_samples_dir(tmp_path)
    app = create_app(
        checkpoints_dir=all_test_checkpoints,
        samples_dir=samples_dir,
        frontend_dist_dir=tmp_path / "missing_dist",
        device="cpu",
    )

    # 1. Missing both file and sample_id -> 400 or 422 structured error
    resp_neither = _request(
        app,
        "POST",
        "/api/predict",
        data={"model": "convnext_small", "xai": "none"},
    )
    assert resp_neither.status_code in (400, 422)
    assert resp_neither.json()["error"] == "missing_input_source"

    # 2. Providing both file and sample_id -> 400 or 422 structured error
    sample_bytes = (samples_dir / "real_001.png").read_bytes()
    resp_both = _request(
        app,
        "POST",
        "/api/predict",
        files={"file": ("real_001.png", sample_bytes, "image/png")},
        data={"sample_id": "real_001", "model": "convnext_small", "xai": "none"},
    )
    assert resp_both.status_code in (400, 422)
    assert resp_both.json()["error"] == "ambiguous_input_source"

    # 3. Unknown sample_id -> 404
    resp_unknown = _request(
        app,
        "POST",
        "/api/predict",
        data={"sample_id": "missing_999", "model": "convnext_small", "xai": "none"},
    )
    assert resp_unknown.status_code == 404
    assert resp_unknown.json()["error"] == "sample_not_found"

    # 4. Valid single-model prediction from curated sample_id
    resp_ok = _request(
        app,
        "POST",
        "/api/predict",
        data={"sample_id": "real_001", "model": "convnext_small", "xai": "gradcam"},
    )
    assert resp_ok.status_code == 200
    body = resp_ok.json()
    assert body["model"] == "convnext_small"
    assert body["predicted_class"] in ("real", "fake")
    assert sum(body["probabilities"].values()) == pytest.approx(1.0, abs=1e-4)
    assert body["xai_method"] == "gradcam"
    _decode_base64_png(body["original_base64"])
    _decode_base64_png(body["heatmap_base64"])
    _decode_base64_png(body["overlay_base64"])


def test_predict_all_sequential_comparison_with_gradcam_and_sample_source(
    tmp_path: Path,
    all_test_checkpoints: Path,
) -> None:
    samples_dir = _build_curated_samples_dir(tmp_path)
    app = create_app(
        checkpoints_dir=all_test_checkpoints,
        samples_dir=samples_dir,
        frontend_dist_dir=tmp_path / "missing_dist",
        device="cpu",
    )
    upload_bytes = (samples_dir / "real_001.png").read_bytes()

    # 1. model="all" + xai="swin_attention" -> 422 unsupported_xai_combination
    resp_invalid = _request(
        app,
        "POST",
        "/api/predict",
        files={"file": ("real_001.png", upload_bytes, "image/png")},
        data={"model": "all", "xai": "swin_attention"},
    )
    assert resp_invalid.status_code == 422
    assert resp_invalid.json()["error"] == "unsupported_xai_combination"

    # 2. model="all" + xai="none" with uploaded file
    resp_none = _request(
        app,
        "POST",
        "/api/predict",
        files={"file": ("real_001.png", upload_bytes, "image/png")},
        data={"model": "all", "xai": "none"},
    )
    assert resp_none.status_code == 200
    body_none = resp_none.json()
    assert body_none["model"] == "all"
    assert body_none["source"] == "upload"
    assert body_none["sample_id"] is None
    assert body_none["xai_method"] == "none"
    assert body_none["device"] == "cpu"
    assert body_none["unavailable_models"] == []
    assert [r["model"] for r in body_none["results"]] == list(LOCKED_MODELS)
    assert body_none["total_inference_latency_ms"] == pytest.approx(
        sum(r["inference_latency_ms"] for r in body_none["results"]),
        abs=1e-2,
    )
    assert body_none["total_xai_latency_ms"] == 0.0
    assert body_none["overall_peak_ram_mb"] > 0.0

    # 3. model="all" + xai="gradcam" with curated sample_id
    resp_cam = _request(
        app,
        "POST",
        "/api/predict",
        data={"sample_id": "fake_001", "model": "all", "xai": "gradcam", "alpha": "0.5"},
    )
    assert resp_cam.status_code == 200
    body_cam = resp_cam.json()
    assert body_cam["model"] == "all"
    assert body_cam["source"] == "sample"
    assert body_cam["sample_id"] == "fake_001"
    assert body_cam["xai_method"] == "gradcam"
    assert body_cam["unavailable_models"] == []
    assert [r["model"] for r in body_cam["results"]] == list(LOCKED_MODELS)
    for item in body_cam["results"]:
        assert item["xai_method"] == "gradcam"
        assert item["xai_latency_ms"] > 0.0
        _decode_base64_png(item["original_base64"])
        _decode_base64_png(item["heatmap_base64"])
        _decode_base64_png(item["overlay_base64"])
    assert body_cam["total_xai_latency_ms"] == pytest.approx(
        sum(r["xai_latency_ms"] for r in body_cam["results"]),
        abs=1e-2,
    )
    assert body_cam["overall_peak_ram_mb"] >= max(
        r["peak_ram_mb"] for r in body_cam["results"]
    )


def test_predict_all_handles_partial_and_total_missing_checkpoints(
    tmp_path: Path,
    all_test_checkpoints: Path,
) -> None:
    samples_dir = _build_curated_samples_dir(tmp_path)

    # All 3 missing -> 503 checkpoint_unavailable
    empty_ckpts = tmp_path / "empty_ckpts"
    empty_ckpts.mkdir()
    app_empty = create_app(
        checkpoints_dir=empty_ckpts,
        samples_dir=samples_dir,
        frontend_dist_dir=tmp_path / "missing_dist",
        device="cpu",
    )
    resp_503 = _request(
        app_empty,
        "POST",
        "/api/predict",
        data={"sample_id": "real_001", "model": "all", "xai": "none"},
    )
    assert resp_503.status_code == 503
    assert resp_503.json()["error"] == "checkpoint_unavailable"

    # Partial missing (2 available, 1 missing) -> 200 with results + unavailable_models
    partial_ckpts = tmp_path / "partial_ckpts"
    partial_ckpts.mkdir()
    for present in ("efficientnetv2_m", "swinv2_small"):
        (partial_ckpts / f"{present}_inference.pt").symlink_to(
            all_test_checkpoints / f"{present}_inference.pt"
        )
    app_partial = create_app(
        checkpoints_dir=partial_ckpts,
        samples_dir=samples_dir,
        frontend_dist_dir=tmp_path / "missing_dist",
        device="cpu",
    )
    resp_partial = _request(
        app_partial,
        "POST",
        "/api/predict",
        data={"sample_id": "real_001", "model": "all", "xai": "gradcam"},
    )
    assert resp_partial.status_code == 200
    body_partial = resp_partial.json()
    assert [r["model"] for r in body_partial["results"]] == ["efficientnetv2_m", "swinv2_small"]
    assert len(body_partial["unavailable_models"]) == 1
    unavailable = body_partial["unavailable_models"][0]
    assert unavailable["model"] == "convnext_small"
    assert "convnext_small_inference.pt" in unavailable["reason"]


def test_predict_all_single_model_cache_hooks_and_bounded_rss(
    tmp_path: Path,
    all_test_checkpoints: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    samples_dir = _build_curated_samples_dir(tmp_path)
    loaded_refs: list[tuple[str, weakref.ref[torch.nn.Module]]] = []
    max_simultaneous_live = {"value": 0}
    real_loader = factory.load_inference_checkpoint

    def _alive_models() -> list[torch.nn.Module]:
        return [ref() for _, ref in loaded_refs if ref() is not None]  # type: ignore[misc]

    def _tracking_loader(path: Path | str, map_location: str | torch.device = "cpu"):
        # Prior model must already be evicted before next checkpoint loads.
        assert len(_alive_models()) == 0
        model, metadata = real_loader(path, map_location=map_location)
        loaded_refs.append((metadata["short_name"], weakref.ref(model)))
        max_simultaneous_live["value"] = max(max_simultaneous_live["value"], len(_alive_models()))
        return model, metadata

    monkeypatch.setattr(factory, "load_inference_checkpoint", _tracking_loader)

    cleanup_calls = {"count": 0}
    real_cleanup = inference_service_module.cleanup_memory

    def _counting_cleanup() -> None:
        cleanup_calls["count"] += 1
        real_cleanup()

    monkeypatch.setattr(inference_service_module, "cleanup_memory", _counting_cleanup)

    real_gradcam = inference_service_module.generate_gradcam
    hook_checks: list[tuple[int, int]] = []

    def _wrapped_gradcam(model: torch.nn.Module, *args: Any, **kwargs: Any):
        max_simultaneous_live["value"] = max(max_simultaneous_live["value"], len(_alive_models()))
        result = real_gradcam(model, *args, **kwargs)
        hook_checks.append((len(_alive_models()), count_registered_hooks(model)))
        return result

    monkeypatch.setattr(inference_service_module, "generate_gradcam", _wrapped_gradcam)

    app = create_app(
        checkpoints_dir=all_test_checkpoints,
        samples_dir=samples_dir,
        frontend_dist_dir=tmp_path / "missing_dist",
        device="cpu",
    )

    # Warm up one full 3-model Grad-CAM pass before measuring steady-state RSS delta.
    warmup_resp = _request(
        app,
        "POST",
        "/api/predict",
        data={"sample_id": "real_001", "model": "all", "xai": "gradcam"},
    )
    assert warmup_resp.status_code == 200
    assert len(_alive_models()) <= 1
    assert _request(app, "GET", "/api/health").json()["cached_model"] is None
    cleanup_memory()
    baseline_rss = get_process_rss_mb()
    assert baseline_rss > 0.0

    steady_rss_samples: list[float] = []
    for _run in range(2):
        resp = _request(
            app,
            "POST",
            "/api/predict",
            data={"sample_id": "real_001", "model": "all", "xai": "gradcam"},
        )
        assert resp.status_code == 200
        assert len(_alive_models()) <= 1
        assert _request(app, "GET", "/api/health").json()["cached_model"] is None
        cleanup_memory()
        steady_rss_samples.append(get_process_rss_mb())

    assert [name for name, _ in loaded_refs] == list(LOCKED_MODELS) * 3
    assert max_simultaneous_live["value"] == 1
    assert cleanup_calls["count"] >= 9
    assert hook_checks == [(1, 0)] * 9
    assert all(rss - baseline_rss < 256.0 for rss in steady_rss_samples)

    # Forced XAI failure on the 2nd model must still release hooks, grads, and cached refs.
    seen_models_hooks: list[int] = []
    real_clear_grads = inference_service_module.clear_model_gradients

    def _checking_clear_grads(model: torch.nn.Module) -> None:
        real_clear_grads(model)
        seen_models_hooks.append(count_registered_hooks(model))
        assert all(param.grad is None for param in model.parameters())

    monkeypatch.setattr(inference_service_module, "clear_model_gradients", _checking_clear_grads)

    def _boom_on_second(model: torch.nn.Module, *args: Any, **kwargs: Any):
        if len(loaded_refs) == 11:  # 9 from 3 passes + efficientnetv2_m (10) + convnext_small (11)
            raise RuntimeError("injected mid-comparison XAI failure")
        return real_gradcam(model, *args, **kwargs)

    monkeypatch.setattr(inference_service_module, "generate_gradcam", _boom_on_second)
    resp_fail = _request(
        app,
        "POST",
        "/api/predict",
        data={"sample_id": "fake_001", "model": "all", "xai": "gradcam"},
    )
    assert resp_fail.status_code == 500
    assert resp_fail.json()["error"] == "xai_failed"
    assert len(_alive_models()) == 0
    assert len(seen_models_hooks) >= 2
    assert all(count == 0 for count in seen_models_hooks)
    assert _request(app, "GET", "/api/health").json()["cached_model"] is None
