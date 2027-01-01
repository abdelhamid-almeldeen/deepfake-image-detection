"""FastAPI application factory and REST endpoints for Phase 5a."""

from __future__ import annotations

from contextlib import asynccontextmanager
import json
import os
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException
import torch

from src.app.face_crop import DEFAULT_MIN_FACE_SIZE_PX
from src.app.inference_service import (
    InferenceService,
    ServiceError,
    decode_uploaded_image,
    parse_crop_box,
)
from src.app.pdf_report import build_forensic_pdf_report
from src.app.reports import load_reports_summary, resolve_report_plot_path
from src.app.samples import load_samples_catalog, resolve_sample_image_path
from src.app.schemas import (
    ComparePredictResponse,
    ErrorResponse,
    ForensicPdfReportRequest,
    HealthResponse,
    MultiFacePredictResponse,
    PredictResponse,
    ReportsResponse,
    SamplesResponse,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CHECKPOINTS_DIR = REPO_ROOT / "artifacts" / "checkpoints"
DEFAULT_SAMPLES_DIR = REPO_ROOT / "artifacts" / "samples"
DEFAULT_REPORTS_DIR = REPO_ROOT / "artifacts" / "reports"
DEFAULT_FRONTEND_DIST_DIR = REPO_ROOT / "frontend" / "dist"
DEFAULT_MAX_UPLOAD_BYTES = 20 * 1024 * 1024
DEFAULT_MAX_IMAGE_PIXELS = 25_000_000


async def _read_upload_bounded(file: UploadFile, max_upload_bytes: int) -> bytes:
    chunks: list[bytes] = []
    total = 0
    chunk_size = min(1024 * 1024, max(1024, int(max_upload_bytes)))
    while True:
        chunk = await file.read(chunk_size)
        if not chunk:
            break
        total += len(chunk)
        if total > int(max_upload_bytes):
            raise ServiceError(
                status_code=400,
                error="payload_too_large",
                message=(
                    f"Uploaded file exceeds the maximum allowed size of "
                    f"{max_upload_bytes} bytes."
                ),
            )
        chunks.append(chunk)
    return b"".join(chunks)


def create_app(
    *,
    checkpoints_dir: str | Path | None = None,
    samples_dir: str | Path | None = None,
    reports_dir: str | Path | None = None,
    frontend_dist_dir: str | Path | None = None,
    device: str | torch.device | None = None,
    face_detector_model_path: str | Path | None = None,
    max_upload_bytes: int = DEFAULT_MAX_UPLOAD_BYTES,
    max_image_pixels: int = DEFAULT_MAX_IMAGE_PIXELS,
) -> FastAPI:
    """Build a configured FastAPI instance with injectable paths and device."""

    resolved_checkpoints = Path(
        checkpoints_dir
        if checkpoints_dir is not None
        else os.environ.get("DEEPFAKE_CHECKPOINTS_DIR", DEFAULT_CHECKPOINTS_DIR)
    )
    resolved_samples = Path(
        samples_dir
        if samples_dir is not None
        else os.environ.get("DEEPFAKE_SAMPLES_DIR", DEFAULT_SAMPLES_DIR)
    )
    resolved_reports = Path(
        reports_dir
        if reports_dir is not None
        else os.environ.get("DEEPFAKE_REPORTS_DIR", DEFAULT_REPORTS_DIR)
    )
    resolved_frontend_dist = Path(
        frontend_dist_dir
        if frontend_dist_dir is not None
        else os.environ.get("DEEPFAKE_FRONTEND_DIST_DIR", DEFAULT_FRONTEND_DIST_DIR)
    )

    service = InferenceService(
        checkpoints_dir=resolved_checkpoints,
        device=device,
        face_detector_model_path=face_detector_model_path,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        try:
            yield
        finally:
            service.evict()

    application = FastAPI(
        title="Deepfake Image Detection & Explainability API",
        version="0.1.0",
        lifespan=lifespan,
    )
    application.state.inference_service = service
    application.state.samples_dir = resolved_samples
    application.state.reports_dir = resolved_reports
    application.state.frontend_dist_dir = resolved_frontend_dist
    application.state.max_upload_bytes = int(max_upload_bytes)
    application.state.max_image_pixels = int(max_image_pixels)

    @application.exception_handler(ServiceError)
    async def handle_service_error(_request: Request, exc: ServiceError) -> JSONResponse:
        payload = ErrorResponse(
            error=exc.error,
            message=exc.message,
            detail=exc.detail,
        )
        return JSONResponse(status_code=exc.status_code, content=payload.model_dump())

    @application.exception_handler(RequestValidationError)
    async def handle_validation_error(
        _request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        errors = exc.errors()
        summary = "; ".join(
            f"{'.'.join(str(part) for part in item.get('loc', ()))}: {item.get('msg', 'invalid')}"
            for item in errors
        )
        payload = ErrorResponse(
            error="validation_error",
            message=summary or "Request validation failed.",
            detail=errors,
        )
        return JSONResponse(status_code=422, content=payload.model_dump())

    @application.exception_handler(StarletteHTTPException)
    async def handle_http_exception(
        _request: Request,
        exc: StarletteHTTPException,
    ) -> JSONResponse:
        detail_text = exc.detail if isinstance(exc.detail, str) else "HTTP error"
        payload = ErrorResponse(
            error=f"http_{exc.status_code}",
            message=detail_text,
            detail=exc.detail,
        )
        return JSONResponse(status_code=exc.status_code, content=payload.model_dump())

    @application.get("/api/health", response_model=HealthResponse)
    def get_health() -> HealthResponse:
        return service.health()

    @application.get("/api/samples", response_model=SamplesResponse)
    def get_samples() -> SamplesResponse:
        return load_samples_catalog(resolved_samples)

    @application.get("/api/samples/{sample_id}/image")
    def get_sample_image(sample_id: str) -> FileResponse:
        image_path = resolve_sample_image_path(resolved_samples, sample_id)
        return FileResponse(image_path, media_type="image/png")

    @application.get("/api/reports", response_model=ReportsResponse)
    def get_reports() -> ReportsResponse:
        return load_reports_summary(resolved_reports)

    @application.get("/api/reports/plots/{filename}")
    def get_report_plot(filename: str) -> FileResponse:
        plot_path = resolve_report_plot_path(resolved_reports, filename)
        return FileResponse(plot_path, media_type="image/png")

    async def _load_source_bytes(
        file: UploadFile | None,
        sample_id: str | None,
    ) -> tuple[bytes, str, str | None]:
        normalized_sample_id = (
            sample_id.strip() if sample_id is not None and sample_id.strip() else None
        )
        try:
            if file is not None and normalized_sample_id is not None:
                raise ServiceError(
                    status_code=422,
                    error="ambiguous_input_source",
                    message="Provide either an uploaded 'file' or a 'sample_id', not both.",
                )
            if file is None and normalized_sample_id is None:
                raise ServiceError(
                    status_code=422,
                    error="missing_input_source",
                    message="Provide either an uploaded 'file' or a curated 'sample_id'.",
                )

            if file is not None:
                raw_bytes = await _read_upload_bounded(file, max_upload_bytes)
                return raw_bytes, "upload", None
            assert normalized_sample_id is not None
            sample_path = resolve_sample_image_path(
                resolved_samples,
                normalized_sample_id,
            )
            return sample_path.read_bytes(), "sample", normalized_sample_id
        finally:
            if file is not None:
                await file.close()

    @application.post("/api/predict", response_model=PredictResponse | ComparePredictResponse)
    async def post_predict(
        file: UploadFile | None = File(None),
        sample_id: str | None = Form(None),
        model: str = Form(...),
        xai: str = Form("none"),
        alpha: float = Form(0.45),
        auto_face_crop: bool = Form(True),
        crop_box: str | None = Form(None),
    ) -> PredictResponse | ComparePredictResponse:
        normalized_crop_box = (
            crop_box.strip() if crop_box is not None and crop_box.strip() else None
        )
        raw_bytes, source_kind, normalized_sample_id = await _load_source_bytes(
            file,
            sample_id,
        )
        if normalized_crop_box is not None and normalized_sample_id is not None:
            raise ServiceError(
                status_code=422,
                error="invalid_crop_box",
                message="crop_box cannot be combined with sample_id; curated samples are always uncropped.",
            )

        image = decode_uploaded_image(raw_bytes, max_image_pixels=max_image_pixels)
        try:
            parsed_crop_box = (
                parse_crop_box(
                    normalized_crop_box,
                    image_width=image.width,
                    image_height=image.height,
                )
                if normalized_crop_box is not None
                else None
            )
            if model.strip().lower() == "all":
                return await run_in_threadpool(
                    service.predict_all,
                    image=image,
                    xai=xai,
                    alpha=alpha,
                    source=source_kind,  # type: ignore[arg-type]
                    sample_id=normalized_sample_id,
                    auto_face_crop=auto_face_crop,
                    crop_box=parsed_crop_box,
                )
            return await run_in_threadpool(
                service.predict,
                image=image,
                model_id=model,
                xai=xai,
                alpha=alpha,
                source=source_kind,  # type: ignore[arg-type]
                auto_face_crop=auto_face_crop,
                crop_box=parsed_crop_box,
            )
        finally:
            image.close()

    @application.post("/api/predict/faces", response_model=MultiFacePredictResponse)
    async def post_predict_faces(
        file: UploadFile | None = File(None),
        sample_id: str | None = Form(None),
        model: str = Form("all"),
        auto_face_crop: bool = Form(True),
        min_face_size_px: int = Form(DEFAULT_MIN_FACE_SIZE_PX),
    ) -> MultiFacePredictResponse:
        raw_bytes, source_kind, normalized_sample_id = await _load_source_bytes(
            file,
            sample_id,
        )
        image = decode_uploaded_image(raw_bytes, max_image_pixels=max_image_pixels)
        try:
            return await run_in_threadpool(
                service.predict_faces,
                image=image,
                model_id=model,
                source=source_kind,  # type: ignore[arg-type]
                sample_id=normalized_sample_id,
                auto_face_crop=auto_face_crop,
                min_face_size_px=min_face_size_px,
            )
        finally:
            image.close()

    @application.post("/api/report/pdf")
    async def post_report_pdf(
        file: UploadFile | None = File(None),
        sample_id: str | None = Form(None),
        report_payload: str = Form(...),
    ) -> Response:
        upload_label = (
            Path(file.filename).name.strip()
            if file is not None and file.filename and file.filename.strip()
            else "upload"
        )
        raw_bytes, source_kind, normalized_sample_id = await _load_source_bytes(
            file,
            sample_id,
        )
        try:
            parsed_json = json.loads(report_payload)
        except json.JSONDecodeError as exc:
            raise ServiceError(
                status_code=422,
                error="invalid_report_payload",
                message=f"report_payload must be valid JSON: {exc.msg}.",
            ) from exc
        if not isinstance(parsed_json, dict):
            raise ServiceError(
                status_code=422,
                error="invalid_report_payload",
                message="report_payload must be a JSON object.",
            )
        try:
            report_request = ForensicPdfReportRequest.model_validate(parsed_json)
        except ValidationError as exc:
            safe_errors = [
                {
                    "loc": list(item.get("loc", ())),
                    "msg": str(item.get("msg", "invalid")),
                    "type": str(item.get("type", "value_error")),
                }
                for item in exc.errors()
            ]
            summary = "; ".join(
                f"{'.'.join(str(part) for part in item['loc'])}: {item['msg']}"
                for item in safe_errors
            )
            raise ServiceError(
                status_code=422,
                error="invalid_report_payload",
                message=summary or "report_payload failed schema validation.",
                detail=safe_errors,
            ) from exc

        sample_ground_truth: str | None = None
        source_label = upload_label
        if source_kind == "sample" and normalized_sample_id is not None:
            source_label = normalized_sample_id
            catalog = load_samples_catalog(resolved_samples)
            for item in catalog.samples:
                if item.id == normalized_sample_id:
                    sample_ground_truth = item.label_name
                    break

        image = decode_uploaded_image(raw_bytes, max_image_pixels=max_image_pixels)
        try:
            pdf_bytes, filename = await run_in_threadpool(
                build_forensic_pdf_report,
                raw_bytes=raw_bytes,
                oriented_image=image,
                source=source_kind,  # type: ignore[arg-type]
                source_label=source_label,
                request=report_request,
                sample_ground_truth=sample_ground_truth,
            )
        finally:
            image.close()

        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    _configure_frontend_serving(application, resolved_frontend_dist)
    return application


def _configure_frontend_serving(application: FastAPI, dist_dir: Path) -> None:
    """Serve built Vite static assets at ``/`` or an informative fallback page."""

    dist_root = dist_dir.resolve()
    index_html = dist_root / "index.html"
    if index_html.is_file():
        assets_dir = dist_root / "assets"
        if assets_dir.is_dir():
            application.mount(
                "/assets",
                StaticFiles(directory=str(assets_dir)),
                name="frontend-assets",
            )

        @application.get("/{full_path:path}", include_in_schema=False)
        def serve_spa(full_path: str):
            normalized = full_path.lstrip("/")
            if normalized == "api" or normalized.startswith("api/"):
                raise HTTPException(status_code=404, detail="API endpoint not found.")
            if normalized:
                candidate = (dist_root / normalized).resolve()
                if candidate.is_relative_to(dist_root) and candidate.is_file():
                    return FileResponse(candidate)
            return FileResponse(index_html)

        return

    fallback_html = (
        "<!doctype html>"
        "<html lang='en'>"
        "<head><meta charset='utf-8'><title>Deepfake Detection API</title></head>"
        "<body style='font-family:system-ui,sans-serif;max-width:680px;margin:3rem auto;padding:0 1.25rem;line-height:1.6'>"
        "<h1>Deepfake Image Detection &amp; XAI Backend</h1>"
        "<p>FastAPI is running, but the production React bundle was not found in <code>frontend/dist/</code>.</p>"
        "<p>Build the static frontend with:</p>"
        "<pre style='background:#f4f4f5;padding:0.75rem 1rem;border-radius:6px'>cd frontend && npm install && npm run build</pre>"
        "<p>API endpoints: <a href='/api/health'>/api/health</a> · <a href='/docs'>/docs</a></p>"
        "</body>"
        "</html>"
    )

    @application.get("/", response_class=HTMLResponse, include_in_schema=False)
    def fallback_root() -> HTMLResponse:
        return HTMLResponse(content=fallback_html, status_code=200)


app = create_app()
