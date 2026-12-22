"""Thread-safe Single-Model Cache inference & on-demand XAI service for 8GB M2 RAM."""

from __future__ import annotations

import io
import math
from pathlib import Path
import threading
import time
from typing import Any, Literal
import warnings

from PIL import Image, ImageOps, UnidentifiedImageError
import torch
import torch.nn as nn

from src.app.face_crop import FaceCropResult, FaceCropper
from src.app.schemas import (
    ComparePredictResponse,
    HealthResponse,
    ModelStatusSchema,
    PredictResponse,
    UnavailableModelSchema,
)
from src.data.transforms import EnsureRGBSize
from src.models import factory
from src.xai import (
    XAIResult,
    cleanup_memory,
    clear_model_gradients,
    count_registered_hooks,
    encode_png_base64,
    generate_gradcam,
    generate_swin_attention,
    get_process_rss_mb,
    track_peak_ram,
)
from src.xai.memory_utils import (
    build_prediction_summary,
    prepare_input_tensor,
)

MODEL_DISPLAY_NAMES: dict[str, str] = {
    "efficientnetv2_m": "EfficientNetV2-M",
    "convnext_small": "ConvNeXt-Small",
    "swinv2_small": "SwinV2-Small",
}
VALID_XAI_METHODS = ("none", "gradcam", "swin_attention")


class ServiceError(Exception):
    """Structured domain error mapped to HTTP status codes by FastAPI."""

    def __init__(
        self,
        *,
        status_code: int,
        error: str,
        message: str,
        detail: Any | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = int(status_code)
        self.error = str(error)
        self.message = str(message)
        self.detail = message if detail is None else detail


def resolve_runtime_device(device: str | torch.device | None = None) -> torch.device:
    """Resolve explicit device or pick Apple Silicon MPS when available, else CPU."""

    if device is not None:
        resolved = torch.device(device)
        if resolved.type == "mps":
            mps_backend = getattr(torch.backends, "mps", None)
            if mps_backend is None or not mps_backend.is_available():
                raise ValueError("Requested device 'mps', but MPS is unavailable on this host.")
        return resolved

    mps_backend = getattr(torch.backends, "mps", None)
    if mps_backend is not None and mps_backend.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def decode_uploaded_image(
    raw_bytes: bytes,
    *,
    max_image_pixels: int,
) -> Image.Image:
    """Safely validate and decode uploaded image bytes into an RGB PIL image."""

    if not raw_bytes:
        raise ServiceError(
            status_code=400,
            error="empty_file",
            message="Uploaded image file is empty.",
        )

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(raw_bytes)) as opened:
                width, height = opened.size
                if width <= 0 or height <= 0:
                    raise ServiceError(
                        status_code=400,
                        error="invalid_image",
                        message="Uploaded image has non-positive dimensions.",
                    )
                if width * height > int(max_image_pixels):
                    raise ServiceError(
                        status_code=400,
                        error="image_too_large",
                        message=(
                            f"Image dimensions ({width}x{height} = {width * height} px) "
                            f"exceed the safety limit of {max_image_pixels} pixels."
                        ),
                    )
                opened.load()
                oriented = ImageOps.exif_transpose(opened)
                try:
                    t_width, t_height = oriented.size
                    if t_width <= 0 or t_height <= 0:
                        raise ServiceError(
                            status_code=400,
                            error="invalid_image",
                            message="Uploaded image has non-positive dimensions.",
                        )
                    if t_width * t_height > int(max_image_pixels):
                        raise ServiceError(
                            status_code=400,
                            error="image_too_large",
                            message=(
                                f"Image dimensions ({t_width}x{t_height} = {t_width * t_height} px) "
                                f"exceed the safety limit of {max_image_pixels} pixels."
                            ),
                        )
                    return oriented.convert("RGB")
                finally:
                    if oriented is not None and oriented is not opened:
                        oriented.close()
    except ServiceError:
        raise
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise ServiceError(
            status_code=400,
            error="image_too_large",
            message="Uploaded image exceeds safe pixel decompression limits.",
        ) from exc
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise ServiceError(
            status_code=400,
            error="invalid_image",
            message=f"Unsupported or corrupted image file: {exc}",
        ) from exc


class InferenceService:
    """Thread-safe Single-Model Cache managing sequential inference and XAI."""

    def __init__(
        self,
        *,
        checkpoints_dir: str | Path,
        device: str | torch.device | None = None,
        face_detector_model_path: str | Path | None = None,
    ) -> None:
        self.checkpoints_dir = Path(checkpoints_dir)
        self.device = resolve_runtime_device(device)
        self.face_cropper = FaceCropper(model_path=face_detector_model_path)
        self._lock = threading.RLock()
        self._cached_short_name: str | None = None
        self._cached_model: nn.Module | None = None

    @property
    def cached_model_name(self) -> str | None:
        with self._lock:
            return self._cached_short_name

    def checkpoint_path(self, short_name: str) -> Path:
        spec = factory.lookup_spec(short_name)
        return self.checkpoints_dir / f"{spec.short_name}_inference.pt"

    def model_statuses(self) -> list[ModelStatusSchema]:
        statuses: list[ModelStatusSchema] = []
        for short_name, spec in factory.MODEL_SPECS.items():
            ckpt_available = self.checkpoint_path(short_name).is_file()
            statuses.append(
                ModelStatusSchema(
                    short_name=short_name,  # type: ignore[arg-type]
                    display_name=MODEL_DISPLAY_NAMES[short_name],
                    model_name=spec.model_name,
                    checkpoint_available=ckpt_available,
                    supports_gradcam=True,
                    supports_swin_attention=(short_name == "swinv2_small"),
                )
            )
        return statuses

    def health(self) -> HealthResponse:
        models = self.model_statuses()
        with self._lock:
            cached = self._cached_short_name
        return HealthResponse(
            status="ok",
            ready=any(item.checkpoint_available for item in models),
            device=str(self.device),
            cached_model=cached,  # type: ignore[arg-type]
            ram_mb=round(get_process_rss_mb(), 2),
            image_size=factory.IMAGE_SIZE,
            models=models,
        )

    def evict(self) -> None:
        """Evict any cached model and reclaim memory."""

        with self._lock:
            self._evict_locked()

    def _evict_locked(self) -> None:
        old_model = self._cached_model
        self._cached_model = None
        self._cached_short_name = None
        if old_model is not None:
            clear_model_gradients(old_model)
            del old_model
            cleanup_memory()

    def _validate_common_params(self, xai: str, alpha: float) -> tuple[str, float]:
        normalized_xai = str(xai).strip().lower()
        if normalized_xai not in VALID_XAI_METHODS:
            raise ServiceError(
                status_code=422,
                error="invalid_xai_method",
                message=(
                    f"Unsupported XAI method {xai!r}; expected one of {VALID_XAI_METHODS}."
                ),
            )

        alpha_val = float(alpha)
        if not math.isfinite(alpha_val) or not 0.0 <= alpha_val <= 1.0:
            raise ServiceError(
                status_code=422,
                error="invalid_alpha",
                message=f"alpha must be finite and within [0.0, 1.0]; got {alpha!r}.",
            )
        return normalized_xai, alpha_val

    def _validate_request(
        self,
        model_id: str,
        xai: str,
        alpha: float,
    ) -> tuple[factory.ModelSpec, str, float]:
        try:
            spec = factory.lookup_spec(model_id)
        except ValueError as exc:
            raise ServiceError(
                status_code=422,
                error="invalid_model",
                message=str(exc),
            ) from exc

        normalized_xai, alpha_val = self._validate_common_params(xai, alpha)
        if normalized_xai == "swin_attention" and spec.short_name != "swinv2_small":
            raise ServiceError(
                status_code=422,
                error="unsupported_xai_combination",
                message=(
                    f"XAI method 'swin_attention' is only supported for 'swinv2_small', "
                    f"not {spec.short_name!r}."
                ),
            )

        return spec, normalized_xai, alpha_val

    def _get_or_load_model_locked(self, spec: factory.ModelSpec) -> nn.Module:
        if self._cached_short_name == spec.short_name and self._cached_model is not None:
            return self._cached_model

        ckpt_path = self.checkpoint_path(spec.short_name)
        if not ckpt_path.is_file():
            raise ServiceError(
                status_code=503,
                error="checkpoint_unavailable",
                message=(
                    f"Inference checkpoint for {spec.short_name!r} was not found at "
                    f"{ckpt_path}. Download or export {ckpt_path.name} first."
                ),
            )

        self._evict_locked()
        try:
            model, _metadata = factory.load_inference_checkpoint(
                ckpt_path,
                map_location=self.device,
            )
        except Exception as exc:
            self._evict_locked()
            raise ServiceError(
                status_code=503,
                error="checkpoint_load_failed",
                message=f"Failed to load checkpoint {ckpt_path.name}: {exc}",
            ) from exc

        model.eval()
        self._cached_short_name = spec.short_name
        self._cached_model = model
        return model

    def _generate_xai_result(
        self,
        *,
        model: nn.Module,
        spec: factory.ModelSpec,
        image: Image.Image,
        prepared: torch.Tensor,
        predicted_class: int,
        xai_method: str,
        alpha: float,
    ) -> XAIResult | None:
        if xai_method == "none":
            return None
        try:
            if xai_method == "gradcam":
                return generate_gradcam(
                    model,
                    image,
                    input_tensor=prepared,
                    target_class=predicted_class,
                    alpha=alpha,
                    device=self.device,
                )
            if xai_method == "swin_attention":
                return generate_swin_attention(
                    model,
                    image,
                    input_tensor=prepared,
                    alpha=alpha,
                    device=self.device,
                )
        except Exception as exc:
            raise ServiceError(
                status_code=500,
                error="xai_failed",
                message=f"XAI ({xai_method}) generation failed for {spec.short_name!r}: {exc}",
            ) from exc
        raise ServiceError(
            status_code=422,
            error="invalid_xai_method",
            message=f"Unsupported XAI method {xai_method!r}; expected one of {VALID_XAI_METHODS}.",
        )

    def _prepare_evaluation_image(
        self,
        image: Image.Image,
        *,
        source: Literal["upload", "sample"],
        auto_face_crop: bool,
    ) -> FaceCropResult:
        if source == "sample":
            return FaceCropResult(
                image=image,
                applied=False,
                status="sample_bypassed",
                box=None,
            )
        return self.face_cropper.crop(image, enabled=bool(auto_face_crop))

    def _predict_locked(
        self,
        *,
        spec: factory.ModelSpec,
        image: Image.Image,
        normalized_xai: str,
        alpha_val: float,
        crop_result: FaceCropResult | None = None,
    ) -> PredictResponse:
        model = self._get_or_load_model_locked(spec)
        prepared: torch.Tensor | None = None
        logits: torch.Tensor | None = None
        xai_result: XAIResult | None = None
        standardized_original: Image.Image | None = None
        inference_latency_ms = 0.0
        xai_latency_ms = 0.0
        xai_peak_ram_mb = 0.0
        original_b64: str | None = None
        heatmap_b64: str | None = None
        overlay_b64: str | None = None

        with track_peak_ram() as mem:
            try:
                t0 = time.perf_counter()
                prepared = prepare_input_tensor(model, image, device=self.device)
                with torch.no_grad():
                    logits = model(prepared)
                    mem.sample()
                    predicted_class, probabilities = build_prediction_summary(logits)
                inference_latency_ms = float((time.perf_counter() - t0) * 1000.0)
                del logits
                logits = None

                xai_result = self._generate_xai_result(
                    model=model,
                    spec=spec,
                    image=image,
                    prepared=prepared,
                    predicted_class=predicted_class,
                    xai_method=normalized_xai,
                    alpha=alpha_val,
                )

                if xai_result is not None:
                    xai_latency_ms = float(xai_result.latency_ms)
                    xai_peak_ram_mb = float(xai_result.peak_ram_mb)
                    standardized_original = EnsureRGBSize(factory.IMAGE_SIZE)(image)
                    original_b64 = encode_png_base64(standardized_original)
                    heatmap_b64 = encode_png_base64(xai_result.heatmap_image)
                    overlay_b64 = encode_png_base64(xai_result.overlay_image)
                    mem.sample()
            finally:
                if standardized_original is not None and standardized_original is not image:
                    standardized_original.close()
                if xai_result is not None:
                    xai_result.heatmap_image.close()
                    xai_result.overlay_image.close()
                del prepared, logits, xai_result, standardized_original
                clear_model_gradients(model)
                cleanup_memory()
                if count_registered_hooks(model) != 0:
                    self._evict_locked()

        peak_ram_mb = max(mem.peak_rss_mb, xai_peak_ram_mb)
        predicted_label = factory.CLASS_NAMES[predicted_class]
        confidence = max(probabilities["real"], probabilities["fake"])
        crop_meta = (
            crop_result
            if crop_result is not None
            else FaceCropResult(image=image, applied=False, status="disabled", box=None)
        )
        return PredictResponse(
            model=spec.short_name,  # type: ignore[arg-type]
            model_name=spec.model_name,
            predicted_class=predicted_label,  # type: ignore[arg-type]
            probabilities=probabilities,  # type: ignore[arg-type]
            confidence=confidence,
            xai_method=normalized_xai,  # type: ignore[arg-type]
            inference_latency_ms=round(inference_latency_ms, 3),
            xai_latency_ms=round(xai_latency_ms, 3),
            peak_ram_mb=round(peak_ram_mb, 2),
            device=str(self.device),
            original_base64=original_b64,
            heatmap_base64=heatmap_b64,
            overlay_base64=overlay_b64,
            face_crop_applied=crop_meta.applied,
            face_crop_status=crop_meta.status,
            face_crop_box=crop_meta.box,
        )

    def predict(
        self,
        *,
        image: Image.Image,
        model_id: str,
        xai: str = "none",
        alpha: float = 0.45,
        source: Literal["upload", "sample"] = "upload",
        auto_face_crop: bool = True,
    ) -> PredictResponse:
        """Run thread-safe single-model inference and optional on-demand XAI."""

        spec, normalized_xai, alpha_val = self._validate_request(model_id, xai, alpha)
        with self._lock:
            crop_result = self._prepare_evaluation_image(
                image,
                source=source,
                auto_face_crop=auto_face_crop,
            )
            try:
                return self._predict_locked(
                    spec=spec,
                    image=crop_result.image,
                    normalized_xai=normalized_xai,
                    alpha_val=alpha_val,
                    crop_result=crop_result,
                )
            finally:
                if crop_result.image is not image:
                    crop_result.image.close()

    def predict_all(
        self,
        *,
        image: Image.Image,
        xai: str = "none",
        alpha: float = 0.45,
        source: Literal["upload", "sample"] = "upload",
        sample_id: str | None = None,
        auto_face_crop: bool = True,
    ) -> ComparePredictResponse:
        """Run sequential 3-model inference + optional Grad-CAM under strict Single-Model Cache."""

        normalized_xai, alpha_val = self._validate_common_params(xai, alpha)
        if normalized_xai == "swin_attention":
            raise ServiceError(
                status_code=422,
                error="unsupported_xai_combination",
                message=(
                    "XAI method 'swin_attention' is only supported for 'swinv2_small', "
                    "not when comparing all 3 models ('all'). Use 'gradcam' or 'none'."
                ),
            )

        with self._lock:
            if not any(self.checkpoint_path(name).is_file() for name in factory.MODEL_SPECS):
                raise ServiceError(
                    status_code=503,
                    error="checkpoint_unavailable",
                    message=(
                        f"No inference checkpoints (*_inference.pt) were found in "
                        f"{self.checkpoints_dir}. Export or download checkpoints first."
                    ),
                )

            results: list[PredictResponse] = []
            unavailable: list[UnavailableModelSchema] = []
            crop_result = self._prepare_evaluation_image(
                image,
                source=source,
                auto_face_crop=auto_face_crop,
            )

            try:
                with track_peak_ram() as overall_mem:
                    for short_name, spec in factory.MODEL_SPECS.items():
                        self._evict_locked()
                        ckpt_path = self.checkpoint_path(short_name)
                        if not ckpt_path.is_file():
                            unavailable.append(
                                UnavailableModelSchema(
                                    model=short_name,  # type: ignore[arg-type]
                                    display_name=MODEL_DISPLAY_NAMES[short_name],
                                    model_name=spec.model_name,
                                    reason=(
                                        f"Inference checkpoint {ckpt_path.name} not found in "
                                        f"{self.checkpoints_dir}."
                                    ),
                                )
                            )
                            continue

                        try:
                            item = self._predict_locked(
                                spec=spec,
                                image=crop_result.image,
                                normalized_xai=normalized_xai,
                                alpha_val=alpha_val,
                                crop_result=crop_result,
                            )
                            results.append(item)
                        except ServiceError as exc:
                            if exc.error in ("checkpoint_unavailable", "checkpoint_load_failed"):
                                unavailable.append(
                                    UnavailableModelSchema(
                                        model=short_name,  # type: ignore[arg-type]
                                        display_name=MODEL_DISPLAY_NAMES[short_name],
                                        model_name=spec.model_name,
                                        reason=exc.message,
                                    )
                                )
                            else:
                                raise
                        finally:
                            self._evict_locked()
                            overall_mem.sample()

                if not results:
                    raise ServiceError(
                        status_code=503,
                        error="checkpoint_unavailable",
                        message="All candidate inference checkpoints failed to load.",
                        detail=[entry.model_dump() for entry in unavailable],
                    )

                total_inf = round(sum(item.inference_latency_ms for item in results), 3)
                total_xai = round(sum(item.xai_latency_ms for item in results), 3)
                peak_ram = round(
                    max([item.peak_ram_mb for item in results] + [overall_mem.peak_rss_mb]),
                    2,
                )
                return ComparePredictResponse(
                    model="all",
                    source=source,
                    sample_id=sample_id,
                    xai_method=normalized_xai,  # type: ignore[arg-type]
                    device=str(self.device),
                    results=results,
                    unavailable_models=unavailable,
                    total_inference_latency_ms=total_inf,
                    total_xai_latency_ms=total_xai,
                    overall_peak_ram_mb=peak_ram,
                    face_crop_applied=crop_result.applied,
                    face_crop_status=crop_result.status,
                    face_crop_box=crop_result.box,
                )
            finally:
                if crop_result.image is not image:
                    crop_result.image.close()
