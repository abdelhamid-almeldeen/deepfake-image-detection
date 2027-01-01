"""Lightweight offline YuNet face detection and smart square auto-cropping."""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
from pathlib import Path
import threading
from typing import Literal

import cv2
import numpy as np
from PIL import Image

DEFAULT_MIN_FACE_SIZE_PX = 48

FaceCropStatus = Literal[
    "cropped",
    "skipped_already_cropped",
    "no_face_detected",
    "disabled",
    "sample_bypassed",
]
MultiFaceStatus = Literal[
    "multi_face",
    "single_face",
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


@dataclass(slots=True)
class RawDetection:
    """Raw YuNet detection rectangle in oriented source-image pixel coordinates."""

    x: float
    y: float
    w: float
    h: float
    score: float


@dataclass(slots=True)
class DetectedFace:
    """Single valid face crop and its oriented-image coordinates."""

    face_index: int
    box: list[int]
    raw_box: list[int]
    score: float
    image: Image.Image


@dataclass(slots=True)
class MultiFaceDetectionResult:
    """Outcome of multi-face YuNet detection with tiny-face filtering."""

    faces: list[DetectedFace]
    skipped_tiny_faces: int
    skipped_tiny_boxes: list[list[int]]
    image_width: int
    image_height: int
    status: MultiFaceStatus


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

    def _detect_all_raw_faces(self, image: Image.Image) -> list[RawDetection]:
        rgb_image = image if image.mode == "RGB" else image.convert("RGB")
        try:
            rgb_arr = np.asarray(rgb_image, dtype=np.uint8)
        finally:
            if rgb_image is not image:
                rgb_image.close()

        bgr = cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2BGR)
        img_h, img_w = bgr.shape[:2]
        if img_w <= 0 or img_h <= 0:
            return []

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
                return []
            try:
                detector.setInputSize((det_w, det_h))
                _retval, faces = detector.detect(det_input)
            except Exception:
                return []

        if faces is None or len(faces) == 0:
            return []

        detections: list[RawDetection] = []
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
            detections.append(
                RawDetection(
                    x=fx,
                    y=fy,
                    w=fw,
                    h=fh,
                    score=min(1.0, max(0.0, score)),
                )
            )
        return detections

    def _detect_primary_face(self, image: Image.Image) -> RawDetection | None:
        detections = self._detect_all_raw_faces(image)
        if not detections:
            return None
        return max(detections, key=lambda det: det.w * det.h)

    @staticmethod
    def _clamp_raw_box(
        fx: float,
        fy: float,
        fw: float,
        fh: float,
        img_w: int,
        img_h: int,
    ) -> list[int]:
        x1 = max(0, min(int(math.floor(fx)), img_w - 1))
        y1 = max(0, min(int(math.floor(fy)), img_h - 1))
        x2 = max(x1 + 1, min(int(math.ceil(fx + fw)), img_w))
        y2 = max(y1 + 1, min(int(math.ceil(fy + fh)), img_h))
        return [x1, y1, x2, y2]

    def _compute_square_crop_box(
        self,
        fx: float,
        fy: float,
        fw: float,
        fh: float,
        img_w: int,
        img_h: int,
    ) -> tuple[int, int, int, int]:
        base_side = max(fw, fh)
        side = int(round(base_side * (1.0 + 2.0 * self.padding_ratio)))
        side = max(1, min(side, img_w, img_h))

        cx = fx + fw * 0.5
        cy = fy + fh * 0.5
        x1 = max(0, min(int(round(cx - side * 0.5)), img_w - side))
        y1 = max(0, min(int(round(cy - side * 0.5)), img_h - side))
        return (x1, y1, x1 + side, y1 + side)

    def _is_already_cropped(
        self,
        fw: float,
        fh: float,
        crop_box: tuple[int, int, int, int],
        img_w: int,
        img_h: int,
    ) -> bool:
        img_area = float(img_w * img_h)
        face_area_ratio = (fw * fh) / img_area
        aspect_ratio = max(img_w / float(img_h), img_h / float(img_w))
        if (
            face_area_ratio >= self.already_cropped_area_ratio
            and aspect_ratio <= self.max_square_aspect_ratio
        ):
            return True
        x1, y1, x2, y2 = crop_box
        crop_area_ratio = ((x2 - x1) * (y2 - y1)) / img_area
        return crop_area_ratio >= 0.98

    def crop(self, image: Image.Image, *, enabled: bool = True) -> FaceCropResult:
        """Detect the primary face and return a padded square crop, or fall back safely."""

        if not enabled:
            return FaceCropResult(image=image, applied=False, status="disabled", box=None)

        img_w, img_h = image.size
        if img_w <= 0 or img_h <= 0:
            return FaceCropResult(image=image, applied=False, status="no_face_detected", box=None)

        det = self._detect_primary_face(image)
        if det is None:
            return FaceCropResult(image=image, applied=False, status="no_face_detected", box=None)

        crop_box = self._compute_square_crop_box(det.x, det.y, det.w, det.h, img_w, img_h)
        if self._is_already_cropped(det.w, det.h, crop_box, img_w, img_h):
            return FaceCropResult(
                image=image,
                applied=False,
                status="skipped_already_cropped",
                box=None,
            )

        cropped = image.crop(crop_box)
        return FaceCropResult(
            image=cropped,
            applied=True,
            status="cropped",
            box=list(crop_box),
        )

    def detect_faces(
        self,
        image: Image.Image,
        *,
        enabled: bool = True,
        min_face_size_px: int = DEFAULT_MIN_FACE_SIZE_PX,
    ) -> MultiFaceDetectionResult:
        """Detect all valid faces left-to-right, skipping faces smaller than min_face_size_px."""

        if isinstance(min_face_size_px, bool) or int(min_face_size_px) < 1:
            raise ValueError(f"min_face_size_px must be an integer >= 1; got {min_face_size_px!r}.")
        min_size = int(min_face_size_px)
        img_w, img_h = image.size

        if not enabled:
            return MultiFaceDetectionResult(
                faces=[],
                skipped_tiny_faces=0,
                skipped_tiny_boxes=[],
                image_width=img_w,
                image_height=img_h,
                status="disabled",
            )

        if img_w <= 0 or img_h <= 0:
            return MultiFaceDetectionResult(
                faces=[],
                skipped_tiny_faces=0,
                skipped_tiny_boxes=[],
                image_width=img_w,
                image_height=img_h,
                status="no_face_detected",
            )

        detections = self._detect_all_raw_faces(image)
        valid: list[tuple[list[int], RawDetection]] = []
        skipped_tiny_boxes: list[list[int]] = []
        for det in detections:
            raw_box = self._clamp_raw_box(det.x, det.y, det.w, det.h, img_w, img_h)
            if min(det.w, det.h) < min_size:
                skipped_tiny_boxes.append(raw_box)
                continue
            valid.append((raw_box, det))

        if not valid:
            return MultiFaceDetectionResult(
                faces=[],
                skipped_tiny_faces=len(skipped_tiny_boxes),
                skipped_tiny_boxes=skipped_tiny_boxes,
                image_width=img_w,
                image_height=img_h,
                status="no_face_detected",
            )

        valid.sort(key=lambda entry: (entry[0][0], entry[0][1], entry[0][2], entry[0][3]))

        if len(valid) == 1:
            raw_box, det = valid[0]
            crop_box = self._compute_square_crop_box(det.x, det.y, det.w, det.h, img_w, img_h)
            if self._is_already_cropped(det.w, det.h, crop_box, img_w, img_h):
                return MultiFaceDetectionResult(
                    faces=[
                        DetectedFace(
                            face_index=1,
                            box=[0, 0, img_w, img_h],
                            raw_box=raw_box,
                            score=det.score,
                            image=image.copy(),
                        )
                    ],
                    skipped_tiny_faces=len(skipped_tiny_boxes),
                    skipped_tiny_boxes=skipped_tiny_boxes,
                    image_width=img_w,
                    image_height=img_h,
                    status="skipped_already_cropped",
                )
            return MultiFaceDetectionResult(
                faces=[
                    DetectedFace(
                        face_index=1,
                        box=list(crop_box),
                        raw_box=raw_box,
                        score=det.score,
                        image=image.crop(crop_box),
                    )
                ],
                skipped_tiny_faces=len(skipped_tiny_boxes),
                skipped_tiny_boxes=skipped_tiny_boxes,
                image_width=img_w,
                image_height=img_h,
                status="single_face",
            )

        detected_faces: list[DetectedFace] = []
        for idx, (raw_box, det) in enumerate(valid, start=1):
            crop_box = self._compute_square_crop_box(det.x, det.y, det.w, det.h, img_w, img_h)
            detected_faces.append(
                DetectedFace(
                    face_index=idx,
                    box=list(crop_box),
                    raw_box=raw_box,
                    score=det.score,
                    image=image.crop(crop_box),
                )
            )
        return MultiFaceDetectionResult(
            faces=detected_faces,
            skipped_tiny_faces=len(skipped_tiny_boxes),
            skipped_tiny_boxes=skipped_tiny_boxes,
            image_width=img_w,
            image_height=img_h,
            status="multi_face",
        )
