"""Lightweight offline YuNet face detection and smart square auto-cropping."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import threading
from typing import Literal

import cv2
import numpy as np
from PIL import Image

FaceCropStatus = Literal[
    "cropped",
    "skipped_already_cropped",
    "no_face_detected",
    "disabled",
    "sample_bypassed",
]

DEFAULT_YUNET_MODEL_PATH = (
    Path(__file__).resolve().parent / "assets" / "face_detection_yunet_2023mar.onnx"
)
ENV_YUNET_MODEL_PATH = "DEEPFAKE_YUNET_MODEL_PATH"


@dataclass(slots=True)
class FaceCropResult:
    """Outcome of applying optional face auto-cropping to an oriented RGB image."""

    image: Image.Image
    applied: bool
    status: FaceCropStatus
    box: list[int] | None = None


class FaceCropper:
    """Offline OpenCV YuNet face detector and balanced square cropper."""

    def __init__(
        self,
        *,
        model_path: str | Path | None = None,
        score_threshold: float = 0.6,
        nms_threshold: float = 0.3,
        top_k: int = 5000,
        padding_ratio: float = 0.22,
        already_cropped_area_ratio: float = 0.45,
        max_square_aspect_ratio: float = 1.20,
        max_detect_dim: int = 960,
    ) -> None:
        if model_path is not None:
            resolved = Path(model_path)
        else:
            env_path = os.environ.get(ENV_YUNET_MODEL_PATH, "").strip()
            resolved = Path(env_path) if env_path else DEFAULT_YUNET_MODEL_PATH
        self.model_path = resolved
        self.score_threshold = float(score_threshold)
        self.nms_threshold = float(nms_threshold)
        self.top_k = int(top_k)
        self.padding_ratio = float(padding_ratio)
        self.already_cropped_area_ratio = float(already_cropped_area_ratio)
        self.max_square_aspect_ratio = float(max_square_aspect_ratio)
        self.max_detect_dim = int(max_detect_dim)
        self._lock = threading.Lock()
        self._detector: cv2.FaceDetectorYN | None = None
        self._detector_init_attempted = False

    def _get_detector_locked(self) -> cv2.FaceDetectorYN | None:
        if self._detector is not None:
            return self._detector
        if self._detector_init_attempted:
            return None
        self._detector_init_attempted = True
        if not self.model_path.is_file():
            return None
        try:
            self._detector = cv2.FaceDetectorYN.create(
                str(self.model_path),
                "",
                (320, 320),
                self.score_threshold,
                self.nms_threshold,
                self.top_k,
            )
        except Exception:
            self._detector = None
        return self._detector

    def _detect_primary_face(self, image: Image.Image) -> tuple[float, float, float, float] | None:
        rgb_image = image if image.mode == "RGB" else image.convert("RGB")
        try:
            rgb_arr = np.asarray(rgb_image, dtype=np.uint8)
        finally:
            if rgb_image is not image:
                rgb_image.close()

        bgr = cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2BGR)
        img_h, img_w = bgr.shape[:2]
        if img_w <= 0 or img_h <= 0:
            return None

        scale = 1.0
        longest = max(img_w, img_h)
        if self.max_detect_dim > 0 and longest > self.max_detect_dim:
            scale = self.max_detect_dim / float(longest)
            det_w = max(1, int(round(img_w * scale)))
            det_h = max(1, int(round(img_h * scale)))
            det_input = cv2.resize(bgr, (det_w, det_h), interpolation=cv2.INTER_AREA)
        else:
            det_w, det_h = img_w, img_h
            det_input = bgr

        with self._lock:
            detector = self._get_detector_locked()
            if detector is None:
                return None
            try:
                detector.setInputSize((det_w, det_h))
                _retval, faces = detector.detect(det_input)
            except Exception:
                return None

        if faces is None or len(faces) == 0:
            return None

        best_box: tuple[float, float, float, float] | None = None
        best_area = 0.0
        for row in faces:
            if len(row) < 15:
                continue
            score = float(row[14])
            if not np.isfinite(score) or score < self.score_threshold:
                continue
            fx = float(row[0]) / scale
            fy = float(row[1]) / scale
            fw = float(row[2]) / scale
            fh = float(row[3]) / scale
            if not (
                np.isfinite(fx)
                and np.isfinite(fy)
                and np.isfinite(fw)
                and np.isfinite(fh)
            ):
                continue
            if fw <= 0.0 or fh <= 0.0:
                continue
            area = fw * fh
            if area > best_area:
                best_area = area
                best_box = (fx, fy, fw, fh)
        return best_box

    def crop(self, image: Image.Image, *, enabled: bool = True) -> FaceCropResult:
        """Detect the primary face and return a padded square crop, or fall back safely."""

        if not enabled:
            return FaceCropResult(image=image, applied=False, status="disabled", box=None)

        img_w, img_h = image.size
        if img_w <= 0 or img_h <= 0:
            return FaceCropResult(image=image, applied=False, status="no_face_detected", box=None)

        box = self._detect_primary_face(image)
        if box is None:
            return FaceCropResult(image=image, applied=False, status="no_face_detected", box=None)

        fx, fy, fw, fh = box
        img_area = float(img_w * img_h)
        face_area_ratio = (fw * fh) / img_area
        aspect_ratio = max(img_w / float(img_h), img_h / float(img_w))
        if (
            face_area_ratio >= self.already_cropped_area_ratio
            and aspect_ratio <= self.max_square_aspect_ratio
        ):
            return FaceCropResult(
                image=image,
                applied=False,
                status="skipped_already_cropped",
                box=None,
            )

        base_side = max(fw, fh)
        side = int(round(base_side * (1.0 + 2.0 * self.padding_ratio)))
        side = max(1, min(side, img_w, img_h))

        cx = fx + fw * 0.5
        cy = fy + fh * 0.5
        x1 = max(0, min(int(round(cx - side * 0.5)), img_w - side))
        y1 = max(0, min(int(round(cy - side * 0.5)), img_h - side))
        x2 = x1 + side
        y2 = y1 + side

        crop_area_ratio = ((x2 - x1) * (y2 - y1)) / img_area
        if crop_area_ratio >= 0.98:
            return FaceCropResult(
                image=image,
                applied=False,
                status="skipped_already_cropped",
                box=None,
            )

        cropped = image.crop((x1, y1, x2, y2))
        return FaceCropResult(
            image=cropped,
            applied=True,
            status="cropped",
            box=[x1, y1, x2, y2],
        )
