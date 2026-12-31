"""Unit & seam tests for EXIF auto-orientation and offline YuNet auto face cropping."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from src.app.face_crop import (
    DEFAULT_MIN_FACE_SIZE_PX,
    DEFAULT_YUNET_MODEL_PATH,
    DetectedFace,
    FaceCropResult,
    FaceCropper,
    MultiFaceDetectionResult,
)
from src.app.inference_service import ServiceError, decode_uploaded_image


def _make_exif_rotated_jpeg_bytes(
    *,
    stored_size: tuple[int, int] = (160, 80),
    orientation: int = 6,
) -> bytes:
    """Create a JPEG whose stored pixels are horizontal (160x80) with top half red,
    bottom half blue, tagged with EXIF Orientation=6 (90° CW display rotation -> 80x160).
    """

    w, h = stored_size
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    arr[: h // 2, :, :] = [220, 20, 20]
    arr[h // 2 :, :, :] = [20, 40, 220]
    img = Image.fromarray(arr, mode="RGB")
    exif = img.getexif()
    exif[274] = orientation
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif.tobytes())
    return buf.getvalue()


def _draw_synthetic_face(canvas: Image.Image, cx: int, cy: int, size: int) -> Image.Image:
    """Draw a high-contrast frontal face deterministically detected by YuNet."""

    draw = ImageDraw.Draw(canvas)
    rx, ry = int(size * 0.42), int(size * 0.52)
    draw.ellipse((cx - rx - 6, cy - ry - 14, cx + rx + 6, cy + ry), fill=(55, 42, 34))
    draw.ellipse((cx - rx, cy - ry, cx + rx, cy + ry), fill=(215, 178, 148))
    ey = cy - int(ry * 0.18)
    ex_off = int(rx * 0.42)
    ew = max(4, int(size * 0.09))
    eh = max(3, int(size * 0.06))
    draw.rectangle(
        (cx - ex_off - ew, ey - int(size * 0.11), cx - ex_off + ew, ey - int(size * 0.07)),
        fill=(45, 32, 24),
    )
    draw.rectangle(
        (cx + ex_off - ew, ey - int(size * 0.11), cx + ex_off + ew, ey - int(size * 0.07)),
        fill=(45, 32, 24),
    )
    draw.ellipse((cx - ex_off - ew, ey - eh, cx - ex_off + ew, ey + eh), fill=(242, 242, 242))
    draw.ellipse((cx + ex_off - ew, ey - eh, cx + ex_off + ew, ey + eh), fill=(242, 242, 242))
    pr = max(2, ew // 2)
    draw.ellipse((cx - ex_off - pr, ey - pr, cx - ex_off + pr, ey + pr), fill=(30, 24, 20))
    draw.ellipse((cx + ex_off - pr, ey - pr, cx + ex_off + pr, ey + pr), fill=(30, 24, 20))
    draw.polygon(
        [
            (cx, cy - int(ry * 0.05)),
            (cx - int(size * 0.06), cy + int(ry * 0.22)),
            (cx + int(size * 0.06), cy + int(ry * 0.22)),
        ],
        fill=(185, 140, 112),
    )
    draw.arc(
        (cx - int(rx * 0.42), cy + int(ry * 0.32), cx + int(rx * 0.42), cy + int(ry * 0.62)),
        0,
        180,
        fill=(155, 65, 65),
        width=max(2, size // 45),
    )
    return canvas


def test_decode_uploaded_image_applies_exif_transpose_and_enforces_limits() -> None:
    raw_bytes = _make_exif_rotated_jpeg_bytes(stored_size=(160, 80), orientation=6)

    decoded = decode_uploaded_image(raw_bytes, max_image_pixels=1_000_000)
    try:
        assert decoded.mode == "RGB"
        assert decoded.size == (80, 160)
        left_pixel = decoded.getpixel((10, 80))
        right_pixel = decoded.getpixel((70, 80))
        assert left_pixel[2] > 180 and left_pixel[0] < 60
        assert right_pixel[0] > 180 and right_pixel[2] < 60
    finally:
        decoded.close()

    with pytest.raises(ServiceError) as exc_info:
        decode_uploaded_image(raw_bytes, max_image_pixels=10_000)
    assert exc_info.value.status_code == 400
    assert exc_info.value.error == "image_too_large"


def test_bundled_yunet_weights_exist_and_crop_portrait_face() -> None:
    assert DEFAULT_YUNET_MODEL_PATH.is_file()
    cropper = FaceCropper()
    portrait = Image.new("RGB", (800, 960), (225, 222, 215))
    _draw_synthetic_face(portrait, cx=400, cy=280, size=200)

    result = cropper.crop(portrait)
    assert isinstance(result, FaceCropResult)
    assert result.applied is True
    assert result.status == "cropped"
    assert result.box is not None and len(result.box) == 4
    x1, y1, x2, y2 = result.box
    assert 0 <= x1 < x2 <= 800
    assert 0 <= y1 < y2 <= 960
    # Balanced square crop strictly smaller than original portrait and encloses face center (400, 280).
    assert (x2 - x1) == (y2 - y1)
    assert 210 <= (x2 - x1) <= 450
    assert x1 < 400 < x2 and y1 < 280 < y2
    assert result.image.size == (x2 - x1, y2 - y1)
    result.image.close()


def test_face_cropper_picks_largest_primary_face() -> None:
    cropper = FaceCropper()
    scene = Image.new("RGB", (1000, 700), (220, 220, 215))
    _draw_synthetic_face(scene, cx=200, cy=350, size=110)  # smaller secondary face
    _draw_synthetic_face(scene, cx=720, cy=320, size=220)  # larger primary face

    result = cropper.crop(scene)
    assert result.applied is True
    assert result.status == "cropped"
    assert result.box is not None
    x1, y1, x2, y2 = result.box
    assert x1 < 720 < x2 and y1 < 320 < y2
    assert x1 > 400
    result.image.close()


def test_face_cropper_skips_already_tight_face_crop() -> None:
    cropper = FaceCropper()
    tight = Image.new("RGB", (256, 256), (225, 222, 215))
    _draw_synthetic_face(tight, cx=128, cy=134, size=210)

    result = cropper.crop(tight)
    assert result.applied is False
    assert result.status == "skipped_already_cropped"
    assert result.box is None
    assert result.image is tight


def test_face_cropper_no_face_missing_detector_and_disabled_fallbacks(tmp_path: Path) -> None:
    cropper = FaceCropper()
    rng = np.random.default_rng(7)
    noise = Image.fromarray(rng.integers(0, 256, (400, 600, 3), dtype=np.uint8), mode="RGB")

    res_none = cropper.crop(noise)
    assert res_none.applied is False
    assert res_none.status == "no_face_detected"
    assert res_none.box is None
    assert res_none.image is noise

    res_disabled = cropper.crop(noise, enabled=False)
    assert res_disabled.applied is False
    assert res_disabled.status == "disabled"
    assert res_disabled.box is None
    assert res_disabled.image is noise

    missing_detector = FaceCropper(model_path=tmp_path / "missing_yunet.onnx")
    portrait = Image.new("RGB", (800, 960), (225, 222, 215))
    _draw_synthetic_face(portrait, cx=400, cy=280, size=200)
    res_missing = missing_detector.crop(portrait)
    assert res_missing.applied is False
    assert res_missing.status == "no_face_detected"
    assert res_missing.box is None
    assert res_missing.image is portrait


def test_face_cropper_high_res_downscale_and_edge_clamping() -> None:
    cropper = FaceCropper(max_detect_dim=640)
    # 1280x1400 portrait with face placed near top-right corner so padding must clamp to image bounds.
    large = Image.new("RGB", (1280, 1400), (215, 215, 210))
    _draw_synthetic_face(large, cx=1120, cy=140, size=200)

    result = cropper.crop(large)
    assert result.applied is True
    assert result.status == "cropped"
    assert result.box is not None
    x1, y1, x2, y2 = result.box
    assert 0 <= x1 < x2 <= 1280
    assert 0 <= y1 < y2 <= 1400
    assert (x2 - x1) == (y2 - y1)
    assert x1 < 1120 < x2 and y1 < 140 < y2
    result.image.close()
    large.close()


@pytest.mark.parametrize("blank_value", ["", "   "])
def test_face_cropper_treats_blank_env_override_as_unset(
    monkeypatch: pytest.MonkeyPatch,
    blank_value: str,
) -> None:
    monkeypatch.setenv("DEEPFAKE_YUNET_MODEL_PATH", blank_value)
    cropper = FaceCropper()
    assert cropper.model_path == DEFAULT_YUNET_MODEL_PATH

    portrait = Image.new("RGB", (800, 960), (225, 222, 215))
    _draw_synthetic_face(portrait, cx=400, cy=280, size=200)
    result = cropper.crop(portrait)
    assert result.applied is True
    assert result.status == "cropped"
    result.image.close()
    portrait.close()


def test_detect_faces_three_face_group_sorted_left_to_right() -> None:
    assert DEFAULT_MIN_FACE_SIZE_PX == 48
    cropper = FaceCropper()
    group = Image.new("RGB", (1400, 600), (225, 222, 215))
    # Draw right, left, middle out of order to verify deterministic x1-then-y1 sort.
    _draw_synthetic_face(group, cx=1120, cy=310, size=180)
    _draw_synthetic_face(group, cx=260, cy=290, size=160)
    _draw_synthetic_face(group, cx=690, cy=300, size=150)

    result = cropper.detect_faces(group)
    try:
        assert isinstance(result, MultiFaceDetectionResult)
        assert result.status == "multi_face"
        assert result.image_width == 1400
        assert result.image_height == 600
        assert result.skipped_tiny_faces == 0
        assert result.skipped_tiny_boxes == []
        assert len(result.faces) == 3
        assert [f.face_index for f in result.faces] == [1, 2, 3]
        raw_x1s = [f.raw_box[0] for f in result.faces]
        assert raw_x1s == sorted(raw_x1s)
        for face, expected_cx in zip(result.faces, (260, 690, 1120)):
            assert isinstance(face, DetectedFace)
            x1, y1, x2, y2 = face.box
            assert 0 <= x1 < x2 <= 1400
            assert 0 <= y1 < y2 <= 600
            assert (x2 - x1) == (y2 - y1)
            assert x1 < expected_cx < x2
            assert 0.0 <= face.score <= 1.0
            assert face.image.size == (x2 - x1, y2 - y1)
    finally:
        for face in result.faces:
            face.image.close()
        group.close()


def test_detect_faces_skips_tiny_face_below_min_size_threshold() -> None:
    cropper = FaceCropper()
    scene = Image.new("RGB", (1100, 600), (225, 222, 215))
    _draw_synthetic_face(scene, cx=320, cy=300, size=180)
    _draw_synthetic_face(scene, cx=760, cy=300, size=160)
    # Tiny distant face (<48px) must be skipped transparently.
    _draw_synthetic_face(scene, cx=980, cy=140, size=32)

    result = cropper.detect_faces(scene, min_face_size_px=48)
    try:
        assert result.status == "multi_face"
        assert len(result.faces) == 2
        assert result.skipped_tiny_faces == 1
        assert len(result.skipped_tiny_boxes) == 1
        tx1, ty1, tx2, ty2 = result.skipped_tiny_boxes[0]
        assert 0 <= tx1 < tx2 <= 1100
        assert 0 <= ty1 < ty2 <= 600
        assert min(tx2 - tx1, ty2 - ty1) < 48
        assert [f.face_index for f in result.faces] == [1, 2]
        assert result.faces[0].box[0] < result.faces[1].box[0]
    finally:
        for face in result.faces:
            face.image.close()
        scene.close()


def test_detect_faces_no_face_disabled_and_single_already_cropped_copy_safety() -> None:
    cropper = FaceCropper()
    rng = np.random.default_rng(19)
    noise = Image.fromarray(rng.integers(0, 256, (360, 480, 3), dtype=np.uint8), mode="RGB")

    res_none = cropper.detect_faces(noise)
    assert res_none.status == "no_face_detected"
    assert res_none.faces == []
    assert res_none.skipped_tiny_faces == 0
    assert res_none.image_width == 480
    assert res_none.image_height == 360

    res_disabled = cropper.detect_faces(noise, enabled=False)
    assert res_disabled.status == "disabled"
    assert res_disabled.faces == []
    noise.close()

    tight = Image.new("RGB", (256, 256), (225, 222, 215))
    _draw_synthetic_face(tight, cx=128, cy=134, size=210)
    res_tight = cropper.detect_faces(tight)
    assert res_tight.status == "skipped_already_cropped"
    assert len(res_tight.faces) == 1
    face = res_tight.faces[0]
    assert face.face_index == 1
    assert face.box == [0, 0, 256, 256]
    # Returned face image must be an independent copy so callers can close it safely.
    assert face.image is not tight
    face.image.close()
    assert tight.getpixel((128, 134)) is not None
    tight.close()


def test_detect_faces_six_face_group_has_no_arbitrary_cap() -> None:
    cropper = FaceCropper()
    wide = Image.new("RGB", (1800, 600), (225, 222, 215))
    centers = [150, 450, 750, 1050, 1350, 1650]
    for cx in centers:
        _draw_synthetic_face(wide, cx=cx, cy=300, size=140)

    result = cropper.detect_faces(wide)
    try:
        assert result.status == "multi_face"
        assert len(result.faces) == 6
        assert [f.face_index for f in result.faces] == [1, 2, 3, 4, 5, 6]
        assert result.skipped_tiny_faces == 0
        raw_x1s = [f.raw_box[0] for f in result.faces]
        assert raw_x1s == sorted(raw_x1s)
    finally:
        for face in result.faces:
            face.image.close()
        wide.close()
