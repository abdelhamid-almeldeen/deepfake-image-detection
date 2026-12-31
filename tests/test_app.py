"""FastAPI HTTP API Seam tests for EXIF auto-orientation & YuNet auto face cropping (Issue #17)."""

from __future__ import annotations

import io
import json
from pathlib import Path
import shutil
import subprocess
from typing import Any
import weakref

import numpy as np
import pytest
import torch
from PIL import Image, ImageChops

from src.app import inference_service as inference_service_module
from src.app.main import create_app
from src.data.transforms import EnsureRGBSize
from src.xai.memory_utils import count_registered_hooks
from tests._api_test_helpers import (
    LOCKED_MODELS,
    api_request as _request,
    decode_base64_png as _decode_base64_png,
    export_test_checkpoint as _export_test_checkpoint,
)
from tests.test_face_crop import _draw_synthetic_face


def _image_to_png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _portrait_image(*, size: tuple[int, int] = (720, 880), face_cx: int = 360, face_cy: int = 260, face_size: int = 190) -> Image.Image:
    # Distinct solid background vs face makes cropped vs full-frame pixel comparison unmistakable.
    canvas = Image.new("RGB", size, (30, 140, 210))
    _draw_synthetic_face(canvas, cx=face_cx, cy=face_cy, size=face_size)
    return canvas


def _exif_portrait_jpeg_bytes() -> bytes:
    # Create an upright portrait, rotate pixels 90° CCW so viewer Rotation 6 (90° CW) restores upright.
    upright = _portrait_image(size=(640, 820), face_cx=320, face_cy=240, face_size=180)
    stored = upright.rotate(90, expand=True)
    exif = stored.getexif()
    exif[274] = 6  # Rotate 90 CW on decode
    buf = io.BytesIO()
    stored.save(buf, format="JPEG", exif=exif.tobytes())
    upright.close()
    stored.close()
    return buf.getvalue()


def _mean_abs_diff(a: Image.Image, b: Image.Image) -> float:
    diff = np.asarray(ImageChops.difference(a, b), dtype=np.float32)
    return float(diff.mean())


def _build_face_samples_dir(base_dir: Path) -> Path:
    samples_dir = base_dir / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)
    sample_img = _portrait_image(size=(512, 512), face_cx=256, face_cy=220, face_size=150)
    (samples_dir / "fake_001.png").write_bytes(_image_to_png_bytes(sample_img))
    sample_img.close()
    index_payload = {
        "generated_at": "2026-12-22T00:00:00+00:00",
        "count": 1,
        "samples": [
            {
                "id": "fake_001",
                "sample_id": "test_0001",
                "label": 1,
                "label_name": "fake",
                "filename": "fake_001.png",
                "width": 512,
                "height": 512,
                "category": "clear",
                "predictions": {},
            }
        ],
    }
    (samples_dir / "index.json").write_text(json.dumps(index_payload), encoding="utf-8")
    return samples_dir


@pytest.fixture(scope="module")
def app_checkpoints(tmp_path_factory: pytest.TempPathFactory) -> Path:
    checkpoints_dir = tmp_path_factory.mktemp("issue17_checkpoints")
    for short_name in LOCKED_MODELS:
        _export_test_checkpoint(short_name, checkpoints_dir, seed=202)
    return checkpoints_dir


def test_predict_upload_auto_crops_portrait_and_aligns_xai_while_disabled_keeps_full_frame(
    tmp_path: Path,
    app_checkpoints: Path,
) -> None:
    app = create_app(
        checkpoints_dir=app_checkpoints,
        frontend_dist_dir=tmp_path / "missing_dist",
        device="cpu",
    )
    portrait = _portrait_image()
    raw_png = _image_to_png_bytes(portrait)

    # Default auto_face_crop=True crops the face and runs Grad-CAM on the exact crop.
    resp_cropped = _request(
        app,
        "POST",
        "/api/predict",
        data={"model": "convnext_small", "xai": "gradcam"},
        files={"file": ("portrait.png", raw_png, "image/png")},
    )
    assert resp_cropped.status_code == 200, resp_cropped.text
    body_cropped = resp_cropped.json()
    assert body_cropped["face_crop_applied"] is True
    assert body_cropped["face_crop_status"] == "cropped"
    box = body_cropped["face_crop_box"]
    assert isinstance(box, list) and len(box) == 4
    x1, y1, x2, y2 = box
    assert 0 <= x1 < x2 <= portrait.width and 0 <= y1 < y2 <= portrait.height

    orig_cropped_xai = _decode_base64_png(body_cropped["original_base64"])
    heatmap_img = _decode_base64_png(body_cropped["heatmap_base64"])
    overlay_img = _decode_base64_png(body_cropped["overlay_base64"])
    assert np.asarray(heatmap_img).std() > 0.0
    assert np.asarray(overlay_img).std() > 0.0

    expected_cropped = EnsureRGBSize(256)(portrait.crop((x1, y1, x2, y2)))
    expected_full = EnsureRGBSize(256)(portrait)
    assert _mean_abs_diff(orig_cropped_xai, expected_cropped) == 0.0
    assert _mean_abs_diff(orig_cropped_xai, expected_full) > 5.0

    # Zero leaked hooks on the cached model after Grad-CAM.
    cached_model = app.state.inference_service._cached_model
    assert cached_model is not None
    assert count_registered_hooks(cached_model) == 0

    # auto_face_crop=false keeps the full frame.
    resp_disabled = _request(
        app,
        "POST",
        "/api/predict",
        data={"model": "convnext_small", "xai": "gradcam", "auto_face_crop": "false"},
        files={"file": ("portrait.png", raw_png, "image/png")},
    )
    assert resp_disabled.status_code == 200, resp_disabled.text
    body_disabled = resp_disabled.json()
    assert body_disabled["face_crop_applied"] is False
    assert body_disabled["face_crop_status"] == "disabled"
    assert body_disabled["face_crop_box"] is None
    orig_disabled = _decode_base64_png(body_disabled["original_base64"])
    assert _mean_abs_diff(orig_disabled, expected_full) == 0.0

    expected_cropped.close()
    expected_full.close()
    portrait.close()


def test_predict_exif_rotated_tight_and_no_face_uploads(
    tmp_path: Path,
    app_checkpoints: Path,
) -> None:
    app = create_app(
        checkpoints_dir=app_checkpoints,
        frontend_dist_dir=tmp_path / "missing_dist",
        device="cpu",
    )

    # EXIF-rotated portrait gets oriented upright and cropped cleanly.
    resp_exif = _request(
        app,
        "POST",
        "/api/predict",
        data={"model": "efficientnetv2_m", "xai": "none"},
        files={"file": ("exif_portrait.jpg", _exif_portrait_jpeg_bytes(), "image/jpeg")},
    )
    assert resp_exif.status_code == 200, resp_exif.text
    body_exif = resp_exif.json()
    assert body_exif["face_crop_applied"] is True
    assert body_exif["face_crop_status"] == "cropped"
    exif_box = body_exif["face_crop_box"]
    assert isinstance(exif_box, list) and len(exif_box) == 4
    ex1, ey1, ex2, ey2 = exif_box
    # Upright portrait is (640, 820) with face centered at (320, 240).
    assert 0 <= ex1 < ex2 <= 640
    assert 0 <= ey1 < ey2 <= 820
    assert (ex2 - ex1) == (ey2 - ey1)
    assert ex1 < 320 < ex2 and ey1 < 240 < ey2

    # Tight already-cropped square face returns skipped_already_cropped.
    tight = Image.new("RGB", (256, 256), (225, 222, 215))
    _draw_synthetic_face(tight, cx=128, cy=134, size=210)
    resp_tight = _request(
        app,
        "POST",
        "/api/predict",
        data={"model": "efficientnetv2_m", "xai": "none"},
        files={"file": ("tight.png", _image_to_png_bytes(tight), "image/png")},
    )
    tight.close()
    assert resp_tight.status_code == 200
    assert resp_tight.json()["face_crop_applied"] is False
    assert resp_tight.json()["face_crop_status"] == "skipped_already_cropped"

    # Non-face noise upload degrades gracefully with HTTP 200 + no_face_detected.
    rng = np.random.default_rng(13)
    noise = Image.fromarray(rng.integers(0, 256, (300, 400, 3), dtype=np.uint8), mode="RGB")
    resp_none = _request(
        app,
        "POST",
        "/api/predict",
        data={"model": "efficientnetv2_m", "xai": "none"},
        files={"file": ("noise.png", _image_to_png_bytes(noise), "image/png")},
    )
    noise.close()
    assert resp_none.status_code == 200
    assert resp_none.json()["face_crop_applied"] is False
    assert resp_none.json()["face_crop_status"] == "no_face_detected"
    assert resp_none.json()["face_crop_box"] is None


def test_curated_sample_always_bypasses_auto_face_crop(
    tmp_path: Path,
    app_checkpoints: Path,
) -> None:
    samples_dir = _build_face_samples_dir(tmp_path)
    app = create_app(
        checkpoints_dir=app_checkpoints,
        samples_dir=samples_dir,
        frontend_dist_dir=tmp_path / "missing_dist",
        device="cpu",
    )

    resp_single = _request(
        app,
        "POST",
        "/api/predict",
        data={
            "sample_id": "fake_001",
            "model": "swinv2_small",
            "xai": "swin_attention",
            "auto_face_crop": "true",
        },
    )
    assert resp_single.status_code == 200, resp_single.text
    single_body = resp_single.json()
    assert single_body["face_crop_applied"] is False
    assert single_body["face_crop_status"] == "sample_bypassed"
    assert single_body["face_crop_box"] is None
    _decode_base64_png(single_body["overlay_base64"])

    resp_compare = _request(
        app,
        "POST",
        "/api/predict",
        data={
            "sample_id": "fake_001",
            "model": "all",
            "xai": "gradcam",
            "auto_face_crop": "true",
        },
    )
    assert resp_compare.status_code == 200, resp_compare.text
    compare_body = resp_compare.json()
    assert compare_body["source"] == "sample"
    assert compare_body["face_crop_applied"] is False
    assert compare_body["face_crop_status"] == "sample_bypassed"
    assert compare_body["face_crop_box"] is None
    assert "ensemble" in compare_body
    ensemble = compare_body["ensemble"]
    assert ensemble["models_evaluated"] == 3
    assert ensemble["strategy"] == "mean_probability"
    assert ensemble["verdict"] in ("real", "fake", "uncertain")
    assert ensemble["agreement"] in ("unanimous", "split")
    assert ensemble["votes"]["real"] + ensemble["votes"]["fake"] == 3
    assert ensemble["probabilities"]["real"] + ensemble["probabilities"]["fake"] == pytest.approx(1.0)
    assert "ensemble" not in single_body
    for item in compare_body["results"]:
        assert item["face_crop_applied"] is False
        assert item["face_crop_status"] == "sample_bypassed"
        assert item["face_crop_box"] is None


def test_predict_all_crops_once_preserves_single_model_cache_and_zero_hooks(
    tmp_path: Path,
    app_checkpoints: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = create_app(
        checkpoints_dir=app_checkpoints,
        frontend_dist_dir=tmp_path / "missing_dist",
        device="cpu",
    )
    portrait = _portrait_image()
    raw_png = _image_to_png_bytes(portrait)

    live_refs: list[weakref.ReferenceType[Any]] = []
    max_simultaneous_live = 0
    hook_counts_after_xai: list[int] = []
    crop_calls = 0
    real_loader = inference_service_module.factory.load_inference_checkpoint
    real_crop = app.state.inference_service.face_cropper.crop
    real_gradcam = inference_service_module.generate_gradcam

    def tracked_loader(checkpoint_path: Path, *, map_location: str | torch.device | None = None):
        nonlocal max_simultaneous_live
        alive_before = [ref for ref in live_refs if ref() is not None]
        max_simultaneous_live = max(max_simultaneous_live, len(alive_before))
        model, meta = real_loader(checkpoint_path, map_location=map_location)
        live_refs.append(weakref.ref(model))
        alive_after = [ref for ref in live_refs if ref() is not None]
        max_simultaneous_live = max(max_simultaneous_live, len(alive_after))
        return model, meta

    def tracked_crop(image: Image.Image, *, enabled: bool = True):
        nonlocal crop_calls
        crop_calls += 1
        return real_crop(image, enabled=enabled)

    def tracked_gradcam(model: torch.nn.Module, *args: Any, **kwargs: Any):
        try:
            return real_gradcam(model, *args, **kwargs)
        finally:
            hook_counts_after_xai.append(count_registered_hooks(model))

    monkeypatch.setattr(
        inference_service_module.factory,
        "load_inference_checkpoint",
        tracked_loader,
    )
    monkeypatch.setattr(
        app.state.inference_service.face_cropper,
        "crop",
        tracked_crop,
    )
    monkeypatch.setattr(
        inference_service_module,
        "generate_gradcam",
        tracked_gradcam,
    )

    resp = _request(
        app,
        "POST",
        "/api/predict",
        data={"model": "all", "xai": "gradcam", "auto_face_crop": "true"},
        files={"file": ("portrait.png", raw_png, "image/png")},
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert len(body["results"]) == 3
    ensemble = body["ensemble"]
    expected_fake = sum(item["probabilities"]["fake"] for item in body["results"]) / 3.0
    assert ensemble["strategy"] == "mean_probability"
    assert ensemble["models_evaluated"] == 3
    assert ensemble["probabilities"]["fake"] == pytest.approx(expected_fake, abs=1e-9)
    assert ensemble["probabilities"]["real"] == pytest.approx(1.0 - expected_fake, abs=1e-9)
    assert ensemble["confidence"] == pytest.approx(max(expected_fake, 1.0 - expected_fake), abs=1e-9)
    assert ensemble["votes"]["real"] + ensemble["votes"]["fake"] == 3
    assert isinstance(ensemble["rationale"], str) and ensemble["rationale"].strip()
    assert body["face_crop_applied"] is True
    assert body["face_crop_status"] == "cropped"
    top_box = body["face_crop_box"]
    assert isinstance(top_box, list) and len(top_box) == 4
    expected_cropped = EnsureRGBSize(256)(portrait.crop(tuple(top_box)))

    for item in body["results"]:
        assert item["face_crop_applied"] is True
        assert item["face_crop_status"] == "cropped"
        assert item["face_crop_box"] == top_box
        orig = _decode_base64_png(item["original_base64"])
        assert _mean_abs_diff(orig, expected_cropped) == 0.0
        _decode_base64_png(item["heatmap_base64"])
        _decode_base64_png(item["overlay_base64"])

    assert crop_calls == 1
    assert max_simultaneous_live <= 1
    assert len(hook_counts_after_xai) == 3
    assert all(count == 0 for count in hook_counts_after_xai)
    assert all(ref() is None for ref in live_refs)
    assert app.state.inference_service.cached_model_name is None

    expected_cropped.close()
    portrait.close()


def test_rebuilt_frontend_dist_serves_face_crop_and_ensemble_ui(
    app_checkpoints: Path,
) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    frontend_dir = repo_root / "frontend"
    dist_dir = frontend_dir / "dist"
    if not (dist_dir / "index.html").is_file() and shutil.which("npm") is not None:
        if not (frontend_dir / "node_modules").is_dir():
            subprocess.run(["npm", "ci"], cwd=frontend_dir, check=True)
        subprocess.run(["npm", "run", "build"], cwd=frontend_dir, check=True)
    if not (dist_dir / "index.html").is_file():
        raise AssertionError(f"Expected built frontend bundle at {dist_dir / 'index.html'}.")

    app = create_app(
        checkpoints_dir=app_checkpoints,
        frontend_dist_dir=dist_dir,
        device="cpu",
    )
    root_resp = _request(app, "GET", "/")
    assert root_resp.status_code == 200
    assert "text/html" in root_resp.headers["content-type"]

    asset_files = sorted((dist_dir / "assets").glob("*.js"))
    assert len(asset_files) >= 1
    js_resp = _request(app, "GET", f"/assets/{asset_files[0].name}")
    assert js_resp.status_code == 200
    assert "Auto Face Crop" in js_resp.text
    assert "Face Auto-Cropped" in js_resp.text
    assert "Unified Ensemble Verdict" in js_resp.text
    assert "Needs Review (Uncertain)" in js_resp.text
