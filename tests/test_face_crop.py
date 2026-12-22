"""Unit & seam tests for EXIF auto-orientation and offline YuNet auto face cropping."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from src.app.face_crop import (
    DEFAULT_YUNET_MODEL_PATH,
    FaceCropResult,
    FaceCropper,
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
