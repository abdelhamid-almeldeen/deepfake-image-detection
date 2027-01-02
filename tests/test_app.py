"""FastAPI HTTP API Seam tests for EXIF auto-orientation & YuNet auto face cropping (Issue #17)."""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any
import weakref
import zlib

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


def test_rebuilt_frontend_dist_serves_face_crop_ensemble_and_multiface_ui(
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
    assert "Multi-Face Forensic Analysis" in js_resp.text
    assert "Whole-Image Roll-Up Verdict" in js_resp.text
    assert "Inspect XAI for Face #" in js_resp.text
    assert "Export PDF Report" in js_resp.text
    assert "/api/report/pdf" in js_resp.text


def _group_image_with_tiny_face() -> Image.Image:
    # 3 valid faces (drawn out of order) + 1 tiny face (<48px) on a neutral studio canvas.
    canvas = Image.new("RGB", (1480, 620), (225, 222, 215))
    _draw_synthetic_face(canvas, cx=1080, cy=310, size=180)
    _draw_synthetic_face(canvas, cx=240, cy=290, size=160)
    _draw_synthetic_face(canvas, cx=660, cy=300, size=150)
    _draw_synthetic_face(canvas, cx=1360, cy=120, size=32)
    return canvas


def test_predict_faces_model_outer_cache_loads_each_checkpoint_once_and_skips_tiny(
    tmp_path: Path,
    app_checkpoints: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = create_app(
        checkpoints_dir=app_checkpoints,
        frontend_dist_dir=tmp_path / "missing_dist",
        device="cpu",
    )
    group = _group_image_with_tiny_face()
    raw_png = _image_to_png_bytes(group)

    live_refs: list[weakref.ReferenceType[Any]] = []
    max_simultaneous_live = 0
    load_calls = 0
    hook_counts: list[int] = []
    real_loader = inference_service_module.factory.load_inference_checkpoint

    def tracked_loader(checkpoint_path: Path, *, map_location: str | torch.device | None = None):
        nonlocal load_calls, max_simultaneous_live
        alive_before = [ref for ref in live_refs if ref() is not None]
        max_simultaneous_live = max(max_simultaneous_live, len(alive_before))
        load_calls += 1
        model, meta = real_loader(checkpoint_path, map_location=map_location)
        live_refs.append(weakref.ref(model))
        orig_forward = model.forward

        def wrapped_forward(*args: Any, **kwargs: Any):
            try:
                return orig_forward(*args, **kwargs)
            finally:
                hook_counts.append(count_registered_hooks(model))

        model.forward = wrapped_forward  # type: ignore[method-assign]
        alive_after = [ref for ref in live_refs if ref() is not None]
        max_simultaneous_live = max(max_simultaneous_live, len(alive_after))
        return model, meta

    monkeypatch.setattr(
        inference_service_module.factory,
        "load_inference_checkpoint",
        tracked_loader,
    )

    resp = _request(
        app,
        "POST",
        "/api/predict/faces",
        data={"model": "all", "auto_face_crop": "true", "min_face_size_px": "48"},
        files={"file": ("group.png", raw_png, "image/png")},
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()

    assert body["model"] == "all"
    assert body["source"] == "upload"
    assert body["face_detection_status"] == "multi_face"
    assert body["min_face_size_px"] == 48
    assert body["image_width"] == 1480
    assert body["image_height"] == 620
    assert body["faces_evaluated"] == 3
    assert body["skipped_tiny_faces"] == 1
    assert body["faces_detected_total"] == 4
    assert body["unavailable_models"] == []

    # Preview JPEG downscaled to max side <= 1280 preserving aspect ratio.
    assert isinstance(body["oriented_preview_base64"], str)
    import base64

    preview_bytes = base64.b64decode(body["oriented_preview_base64"])
    with Image.open(io.BytesIO(preview_bytes)) as preview_img:
        assert preview_img.format == "JPEG"
        assert max(preview_img.size) == 1280
        assert preview_img.width / preview_img.height == pytest.approx(1480 / 620, abs=0.02)

    assert [f["face_index"] for f in body["faces"]] == [1, 2, 3]
    for face in body["faces"]:
        assert len(face["results"]) == 3
        assert all(item["xai_method"] == "none" for item in face["results"])
        expected_fake = sum(item["probabilities"]["fake"] for item in face["results"]) / 3.0
        assert face["ensemble"]["probabilities"]["fake"] == pytest.approx(expected_fake, abs=1e-9)

    overall = body["overall_verdict"]
    assert overall is not None
    all_indices = sorted(
        overall["manipulated_face_indices"]
        + overall["uncertain_face_indices"]
        + overall["real_face_indices"]
    )
    assert all_indices == [1, 2, 3]

    # Model-Outer proof: 3 models loaded EXACTLY ONCE across 3 faces (NOT 9!).
    assert load_calls == 3
    assert max_simultaneous_live <= 1
    assert len(hook_counts) == 9
    assert all(count == 0 for count in hook_counts)
    assert all(ref() is None for ref in live_refs)
    assert app.state.inference_service.cached_model_name is None
    group.close()


def test_predict_crop_box_aligns_xai_and_rejects_invalid_or_sample_conflict(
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
    group = _group_image_with_tiny_face()
    raw_png = _image_to_png_bytes(group)

    # First detect faces to get exact crop_box for Face #2.
    faces_resp = _request(
        app,
        "POST",
        "/api/predict/faces",
        data={"model": "convnext_small", "auto_face_crop": "true"},
        files={"file": ("group.png", raw_png, "image/png")},
    )
    assert faces_resp.status_code == 200, faces_resp.text
    face2_box = faces_resp.json()["faces"][1]["box"]
    box_str = ",".join(str(v) for v in face2_box)

    pred_resp = _request(
        app,
        "POST",
        "/api/predict",
        data={"model": "convnext_small", "xai": "gradcam", "crop_box": box_str},
        files={"file": ("group.png", raw_png, "image/png")},
    )
    assert pred_resp.status_code == 200, pred_resp.text
    pred_body = pred_resp.json()
    assert pred_body["face_crop_applied"] is True
    assert pred_body["face_crop_status"] == "cropped"
    assert pred_body["face_crop_box"] == face2_box
    orig_xai = _decode_base64_png(pred_body["original_base64"])
    expected_face2 = EnsureRGBSize(256)(group.crop(tuple(face2_box)))
    assert _mean_abs_diff(orig_xai, expected_face2) == 0.0
    assert np.asarray(_decode_base64_png(pred_body["heatmap_base64"])).std() > 0.0
    cached_model = app.state.inference_service._cached_model
    assert cached_model is not None
    assert count_registered_hooks(cached_model) == 0
    expected_face2.close()

    for bad_box in ("1,2,3", "a,b,c,d", "10,10,5,50", "-1,0,100,100", "0,0,9999,100", "0,0,10.5,100"):
        bad_resp = _request(
            app,
            "POST",
            "/api/predict",
            data={"model": "convnext_small", "xai": "none", "crop_box": bad_box},
            files={"file": ("group.png", raw_png, "image/png")},
        )
        assert bad_resp.status_code == 422, (bad_box, bad_resp.text)
        assert bad_resp.json()["error"] == "invalid_crop_box"

    conflict_resp = _request(
        app,
        "POST",
        "/api/predict",
        data={
            "sample_id": "fake_001",
            "model": "convnext_small",
            "xai": "none",
            "crop_box": "0,0,128,128",
        },
    )
    assert conflict_resp.status_code == 422, conflict_resp.text
    group.close()


def test_encode_oriented_preview_handles_large_rgba_image_without_closing_caller() -> None:
    import base64

    rgba = Image.new("RGBA", (1600, 1200), (40, 120, 200, 180))
    try:
        preview_b64 = inference_service_module._encode_oriented_preview_jpeg_base64(rgba)
        raw_jpeg = base64.b64decode(preview_b64)
        with Image.open(io.BytesIO(raw_jpeg)) as decoded:
            assert decoded.format == "JPEG"
            assert decoded.mode == "RGB"
            assert max(decoded.size) == 1280
            assert decoded.size == (1280, 960)
        # Caller's original RGBA image must remain open and intact.
        assert rgba.getpixel((0, 0)) == (40, 120, 200, 180)
    finally:
        rgba.close()


def test_predict_crop_box_model_all_skips_yunet_aligns_xai_and_cleans_cache(
    tmp_path: Path,
    app_checkpoints: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = create_app(
        checkpoints_dir=app_checkpoints,
        frontend_dist_dir=tmp_path / "missing_dist",
        device="cpu",
    )
    group = _group_image_with_tiny_face()
    raw_png = _image_to_png_bytes(group)

    faces_resp = _request(
        app,
        "POST",
        "/api/predict/faces",
        data={"model": "convnext_small", "auto_face_crop": "true"},
        files={"file": ("group.png", raw_png, "image/png")},
    )
    assert faces_resp.status_code == 200, faces_resp.text
    face2_box = faces_resp.json()["faces"][1]["box"]
    box_str = ",".join(str(v) for v in face2_box)

    # Clear cached model so we verify clean eviction after model="all".
    app.state.inference_service.evict()

    crop_calls = 0
    hook_counts_after_xai: list[int] = []
    real_crop = app.state.inference_service.face_cropper.crop
    real_gradcam = inference_service_module.generate_gradcam

    def tracked_crop(image: Image.Image, *, enabled: bool = True):
        nonlocal crop_calls
        crop_calls += 1
        return real_crop(image, enabled=enabled)

    def tracked_gradcam(model: torch.nn.Module, *args: Any, **kwargs: Any):
        try:
            return real_gradcam(model, *args, **kwargs)
        finally:
            hook_counts_after_xai.append(count_registered_hooks(model))

    monkeypatch.setattr(app.state.inference_service.face_cropper, "crop", tracked_crop)
    monkeypatch.setattr(inference_service_module, "generate_gradcam", tracked_gradcam)

    resp = _request(
        app,
        "POST",
        "/api/predict",
        data={"model": "all", "xai": "gradcam", "crop_box": box_str},
        files={"file": ("group.png", raw_png, "image/png")},
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["model"] == "all"
    assert body["face_crop_applied"] is True
    assert body["face_crop_status"] == "cropped"
    assert body["face_crop_box"] == face2_box
    assert len(body["results"]) == 3
    assert "ensemble" in body
    expected_fake = sum(item["probabilities"]["fake"] for item in body["results"]) / 3.0
    assert body["ensemble"]["probabilities"]["fake"] == pytest.approx(expected_fake, abs=1e-9)

    expected_face2 = EnsureRGBSize(256)(group.crop(tuple(face2_box)))
    for item in body["results"]:
        assert item["face_crop_box"] == face2_box
        orig = _decode_base64_png(item["original_base64"])
        assert _mean_abs_diff(orig, expected_face2) == 0.0
        assert np.asarray(_decode_base64_png(item["heatmap_base64"])).std() > 0.0
        assert np.asarray(_decode_base64_png(item["overlay_base64"])).std() > 0.0

    assert crop_calls == 0
    assert len(hook_counts_after_xai) == 3
    assert all(count == 0 for count in hook_counts_after_xai)
    assert app.state.inference_service.cached_model_name is None

    expected_face2.close()
    group.close()


def test_predict_faces_sample_bypassed_and_param_validation(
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

    resp_sample = _request(
        app,
        "POST",
        "/api/predict/faces",
        data={"sample_id": "fake_001", "model": "all", "auto_face_crop": "true"},
    )
    assert resp_sample.status_code == 200, resp_sample.text
    body = resp_sample.json()
    assert body["source"] == "sample"
    assert body["sample_id"] == "fake_001"
    assert body["face_detection_status"] == "sample_bypassed"
    assert body["faces_evaluated"] == 0
    assert body["faces"] == []
    assert body["overall_verdict"] is None

    portrait = _portrait_image()
    raw_png = _image_to_png_bytes(portrait)
    portrait.close()

    resp_min = _request(
        app,
        "POST",
        "/api/predict/faces",
        data={"model": "all", "min_face_size_px": "0"},
        files={"file": ("portrait.png", raw_png, "image/png")},
    )
    assert resp_min.status_code == 422

    resp_model = _request(
        app,
        "POST",
        "/api/predict/faces",
        data={"model": "unknown_arch"},
        files={"file": ("portrait.png", raw_png, "image/png")},
    )
    assert resp_model.status_code == 422


def test_report_pdf_exports_all_three_modes_without_loading_models(
    tmp_path: Path,
    app_checkpoints: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    samples_dir = _build_face_samples_dir(tmp_path)
    app = create_app(
        checkpoints_dir=app_checkpoints,
        samples_dir=samples_dir,
        frontend_dist_dir=tmp_path / "missing_dist",
        device="cpu",
    )

    portrait = _portrait_image()
    portrait_png = _image_to_png_bytes(portrait)
    portrait.close()

    group = _group_image_with_tiny_face()
    group_png = _image_to_png_bytes(group)
    group.close()

    # Run predictions first to obtain real serialized API payloads.
    single_resp = _request(
        app,
        "POST",
        "/api/predict",
        data={"model": "convnext_small", "xai": "gradcam"},
        files={"file": ("portrait.png", portrait_png, "image/png")},
    )
    assert single_resp.status_code == 200, single_resp.text
    single_payload = single_resp.json()

    compare_resp = _request(
        app,
        "POST",
        "/api/predict",
        data={"sample_id": "fake_001", "model": "all", "xai": "gradcam"},
    )
    assert compare_resp.status_code == 200, compare_resp.text
    compare_payload = compare_resp.json()

    faces_resp = _request(
        app,
        "POST",
        "/api/predict/faces",
        data={"model": "efficientnetv2_m", "auto_face_crop": "true"},
        files={"file": ("group.png", group_png, "image/png")},
    )
    assert faces_resp.status_code == 200, faces_resp.text
    faces_payload = faces_resp.json()
    face2_box = ",".join(str(v) for v in faces_payload["faces"][1]["box"])

    face2_xai_resp = _request(
        app,
        "POST",
        "/api/predict",
        data={"model": "efficientnetv2_m", "xai": "gradcam", "crop_box": face2_box},
        files={"file": ("group.png", group_png, "image/png")},
    )
    assert face2_xai_resp.status_code == 200, face2_xai_resp.text
    face2_xai_payload = face2_xai_resp.json()

    # Evict cached model and forbid any model loading during PDF exports.
    app.state.inference_service.evict()
    assert app.state.inference_service.cached_model_name is None

    def fail_if_loaded(*_args: Any, **_kwargs: Any):
        raise AssertionError("PDF export must not load PyTorch checkpoints!")

    monkeypatch.setattr(
        inference_service_module.factory,
        "load_inference_checkpoint",
        fail_if_loaded,
    )

    def assert_pdf_response(
        resp: Any,
        *,
        expected_cached_model: str | None = None,
    ) -> None:
        assert resp.status_code == 200, resp.text
        assert resp.headers["content-type"] == "application/pdf"
        disposition = resp.headers["content-disposition"]
        assert disposition.startswith('attachment; filename="forensic-report-')
        assert disposition.endswith('.pdf"')
        assert resp.content.startswith(b"%PDF-")
        assert b"%%EOF" in resp.content[-128:]
        assert app.state.inference_service.cached_model_name == expected_cached_model

    def extract_pdf_text(pdf_bytes: bytes) -> str:
        chunks = [pdf_bytes]
        for match in re.finditer(rb"stream\r?\n(.*?)\r?\n?endstream", pdf_bytes, re.DOTALL):
            stream_data = match.group(1)
            try:
                chunks.append(zlib.decompress(stream_data))
                continue
            except zlib.error:
                pass
            try:
                chunks.append(zlib.decompress(base64.a85decode(stream_data, adobe=True)))
            except (ValueError, zlib.error):
                continue
        return b"\n".join(chunks).decode("latin-1", errors="ignore")

    pdf_single = _request(
        app,
        "POST",
        "/api/report/pdf",
        data={
            "report_payload": json.dumps(
                {"mode": "single", "single_result": single_payload}
            )
        },
        files={"file": ("portrait.png", portrait_png, "image/png")},
    )
    assert_pdf_response(pdf_single)

    pdf_compare = _request(
        app,
        "POST",
        "/api/report/pdf",
        data={
            "sample_id": "fake_001",
            "report_payload": json.dumps(
                {"mode": "compare", "compare_result": compare_payload}
            ),
        },
    )
    assert_pdf_response(pdf_compare)
    compare_pdf_text = extract_pdf_text(pdf_compare.content)
    assert "Sample Ground Truth" in compare_pdf_text
    assert "(FAKE)" in compare_pdf_text

    pdf_multi = _request(
        app,
        "POST",
        "/api/report/pdf",
        data={
            "report_payload": json.dumps(
                {
                    "mode": "multi_face",
                    "multi_face_result": faces_payload,
                    "face_xai_results": {"2": face2_xai_payload},
                }
            )
        },
        files={"file": ("group.png", group_png, "image/png")},
    )
    assert_pdf_response(pdf_multi)

    # Warm-cache preservation: an already-loaded model must stay resident with 0 hooks.
    monkeypatch.undo()
    warm_resp = _request(
        app,
        "POST",
        "/api/predict",
        data={"model": "convnext_small", "xai": "none"},
        files={"file": ("portrait.png", portrait_png, "image/png")},
    )
    assert warm_resp.status_code == 200, warm_resp.text
    warm_model = app.state.inference_service._cached_model
    assert app.state.inference_service.cached_model_name == "convnext_small"
    assert warm_model is not None

    monkeypatch.setattr(
        inference_service_module.factory,
        "load_inference_checkpoint",
        fail_if_loaded,
    )
    pdf_warm = _request(
        app,
        "POST",
        "/api/report/pdf",
        data={
            "report_payload": json.dumps(
                {"mode": "single", "single_result": warm_resp.json()}
            )
        },
        files={"file": ("portrait.png", portrait_png, "image/png")},
    )
    assert_pdf_response(pdf_warm, expected_cached_model="convnext_small")
    assert app.state.inference_service._cached_model is warm_model
    assert count_registered_hooks(warm_model) == 0


def test_report_pdf_validation_errors_return_structured_422(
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
    portrait = _portrait_image()
    portrait_png = _image_to_png_bytes(portrait)
    portrait.close()

    # Malformed JSON
    r_bad_json = _request(
        app,
        "POST",
        "/api/report/pdf",
        data={"sample_id": "fake_001", "report_payload": "{not-json"},
    )
    assert r_bad_json.status_code == 422
    assert r_bad_json.json()["error"] == "invalid_report_payload"

    # Mode / payload mismatch
    r_mismatch = _request(
        app,
        "POST",
        "/api/report/pdf",
        data={
            "sample_id": "fake_001",
            "report_payload": json.dumps({"mode": "single"}),
        },
    )
    assert r_mismatch.status_code == 422
    assert r_mismatch.json()["error"] == "invalid_report_payload"

    # Missing both file and sample_id
    r_missing = _request(
        app,
        "POST",
        "/api/report/pdf",
        data={"report_payload": json.dumps({"mode": "single"})},
    )
    assert r_missing.status_code == 422
    assert r_missing.json()["error"] == "missing_input_source"

    # Both file and sample_id supplied
    r_both = _request(
        app,
        "POST",
        "/api/report/pdf",
        data={"sample_id": "fake_001", "report_payload": json.dumps({"mode": "single"})},
        files={"file": ("portrait.png", portrait_png, "image/png")},
    )
    assert r_both.status_code == 422
    assert r_both.json()["error"] == "ambiguous_input_source"

    # Malformed short face.box in multi_face payload must return 422 (not HTTP 500).
    short_box_payload = {
        "mode": "multi_face",
        "multi_face_result": {
            "model": "convnext_small",
            "source": "upload",
            "sample_id": None,
            "device": "cpu",
            "image_width": 640,
            "image_height": 480,
            "oriented_preview_base64": None,
            "face_detection_status": "single_face",
            "min_face_size_px": 48,
            "faces_detected_total": 1,
            "faces_evaluated": 1,
            "skipped_tiny_faces": 0,
            "overall_verdict": {
                "verdict": "fake",
                "manipulated_face_indices": [1],
                "uncertain_face_indices": [],
                "real_face_indices": [],
                "rationale": "Flagged FAKE.",
            },
            "faces": [
                {
                    "face_index": 1,
                    "box": [1, 2],
                    "raw_box": [10, 20, 110, 120],
                    "detection_score": 0.9,
                    "results": [
                        {
                            "model": "convnext_small",
                            "model_name": "convnext_small.fb_in22k_ft_in1k",
                            "predicted_class": "fake",
                            "probabilities": {"real": 0.1, "fake": 0.9},
                            "confidence": 0.9,
                            "xai_method": "none",
                            "inference_latency_ms": 10.0,
                            "xai_latency_ms": 0.0,
                            "peak_ram_mb": 200.0,
                            "device": "cpu",
                        }
                    ],
                    "ensemble": {
                        "verdict": "fake",
                        "probabilities": {"real": 0.1, "fake": 0.9},
                        "confidence": 0.9,
                        "strategy": "mean_probability",
                        "models_evaluated": 1,
                        "votes": {"real": 0, "fake": 1},
                        "agreement": "single_model",
                        "uncertainty_reason": None,
                        "rationale": "Single backbone predicts FAKE.",
                    },
                }
            ],
            "unavailable_models": [],
            "total_inference_latency_ms": 10.0,
            "overall_peak_ram_mb": 200.0,
        },
    }
    r_short_box = _request(
        app,
        "POST",
        "/api/report/pdf",
        data={"report_payload": json.dumps(short_box_payload)},
        files={"file": ("portrait.png", portrait_png, "image/png")},
    )
    assert r_short_box.status_code == 422, r_short_box.text
    assert r_short_box.json()["error"] == "invalid_report_payload"
