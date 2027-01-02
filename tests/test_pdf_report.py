"""Offline TDD unit tests for ForensicPdfReportRequest and ReportLab PDF generation (Issue #25)."""

from __future__ import annotations

import base64
import hashlib
import io
import re

from PIL import Image
from pydantic import ValidationError
import pytest

from src.app.inference_service import ServiceError
from src.app.pdf_report import build_forensic_pdf_report
from src.app.schemas import (
    ComparePredictResponse,
    EnsembleVerdictSchema,
    FaceAnalysisSchema,
    ForensicPdfReportRequest,
    MultiFaceOverallVerdictSchema,
    MultiFacePredictResponse,
    PredictResponse,
)


def _make_png_b64(color: tuple[int, int, int], size: tuple[int, int] = (256, 256)) -> str:
    img = Image.new("RGB", size, color)
    try:
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("ascii")
    finally:
        img.close()


def _make_predict_response(
    model: str = "convnext_small",
    model_name: str = "ConvNeXt-Small",
    predicted_class: str = "fake",
    fake_prob: float = 0.88,
    *,
    xai_method: str = "gradcam",
    with_xai_images: bool = True,
    face_crop_box: list[int] | None = None,
    face_crop_status: str = "cropped",
) -> PredictResponse:
    real_prob = round(1.0 - fake_prob, 6)
    confidence = max(real_prob, fake_prob)
    orig = _make_png_b64((210, 195, 180)) if with_xai_images else None
    heatmap = _make_png_b64((180, 45, 55)) if with_xai_images else None
    overlay = _make_png_b64((142, 31, 45)) if with_xai_images else None
    return PredictResponse(
        model=model,  # type: ignore[arg-type]
        model_name=model_name,
        predicted_class=predicted_class,  # type: ignore[arg-type]
        probabilities={"real": real_prob, "fake": fake_prob},
        confidence=confidence,
        xai_method=xai_method,  # type: ignore[arg-type]
        inference_latency_ms=42.5,
        xai_latency_ms=118.2 if xai_method != "none" else 0.0,
        peak_ram_mb=512.4,
        device="mps",
        original_base64=orig,
        heatmap_base64=heatmap,
        overlay_base64=overlay,
        face_crop_applied=face_crop_box is not None,
        face_crop_status=face_crop_status,  # type: ignore[arg-type]
        face_crop_box=face_crop_box,
    )


def _make_compare_response(
    *,
    with_xai_images: bool = True,
    source: str = "upload",
    sample_id: str | None = None,
) -> ComparePredictResponse:
    results = [
        _make_predict_response(
            "efficientnetv2_m",
            "tf_efficientnetv2_m.in21k_ft_in1k",
            "fake",
            0.91,
            with_xai_images=with_xai_images,
        ),
        _make_predict_response(
            "convnext_small",
            "convnext_small.fb_in22k_ft_in1k",
            "fake",
            0.86,
            with_xai_images=with_xai_images,
        ),
        _make_predict_response(
            "swinv2_small",
            "swinv2_small_window8_256.ms_in1k",
            "real",
            0.34,
            with_xai_images=with_xai_images,
        ),
    ]
    mean_fake = sum(r.probabilities["fake"] for r in results) / 3.0
    ensemble = EnsembleVerdictSchema(
        verdict="fake",
        probabilities={"real": 1.0 - mean_fake, "fake": mean_fake},
        confidence=mean_fake,
        strategy="mean_probability",
        models_evaluated=3,
        votes={"real": 1, "fake": 2},
        agreement="split",
        uncertainty_reason=None,
        rationale="Split 2 FAKE / 1 REAL across 3 backbones (mean P(fake)=0.703); inspect dissenting model's XAI map.",
    )
    return ComparePredictResponse(
        model="all",
        source=source,  # type: ignore[arg-type]
        sample_id=sample_id,
        xai_method="gradcam" if with_xai_images else "none",
        device="mps",
        ensemble=ensemble,
        results=results,
        unavailable_models=[],
        total_inference_latency_ms=138.4,
        total_xai_latency_ms=340.7 if with_xai_images else 0.0,
        overall_peak_ram_mb=742.0,
        face_crop_applied=source == "upload",
        face_crop_status="sample_bypassed" if source == "sample" else "cropped",
        face_crop_box=None if source == "sample" else [120, 40, 360, 280],
    )


def _make_multi_face_response() -> MultiFacePredictResponse:
    faces = [
        FaceAnalysisSchema(
            face_index=1,
            box=[40, 60, 260, 280],
            raw_box=[70, 80, 230, 260],
            detection_score=0.94,
            results=[
                _make_predict_response(
                    "efficientnetv2_m",
                    "tf_efficientnetv2_m.in21k_ft_in1k",
                    "real",
                    0.12,
                    xai_method="none",
                    with_xai_images=False,
                )
            ],
            ensemble=EnsembleVerdictSchema(
                verdict="real",
                probabilities={"real": 0.88, "fake": 0.12},
                confidence=0.88,
                strategy="mean_probability",
                models_evaluated=1,
                votes={"real": 1, "fake": 0},
                agreement="single_model",
                rationale="Single backbone predicts REAL (mean P(fake)=0.120).",
            ),
        ),
        FaceAnalysisSchema(
            face_index=2,
            box=[340, 50, 560, 270],
            raw_box=[370, 70, 530, 250],
            detection_score=0.97,
            results=[
                _make_predict_response(
                    "efficientnetv2_m",
                    "tf_efficientnetv2_m.in21k_ft_in1k",
                    "fake",
                    0.95,
                    xai_method="none",
                    with_xai_images=False,
                )
            ],
            ensemble=EnsembleVerdictSchema(
                verdict="fake",
                probabilities={"real": 0.05, "fake": 0.95},
                confidence=0.95,
                strategy="mean_probability",
                models_evaluated=1,
                votes={"real": 0, "fake": 1},
                agreement="single_model",
                rationale="Single backbone predicts FAKE (mean P(fake)=0.950).",
            ),
        ),
        FaceAnalysisSchema(
            face_index=3,
            box=[640, 65, 860, 285],
            raw_box=[670, 85, 830, 265],
            detection_score=0.89,
            results=[
                _make_predict_response(
                    "efficientnetv2_m",
                    "tf_efficientnetv2_m.in21k_ft_in1k",
                    "fake",
                    0.51,
                    xai_method="none",
                    with_xai_images=False,
                )
            ],
            ensemble=EnsembleVerdictSchema(
                verdict="uncertain",
                probabilities={"real": 0.49, "fake": 0.51},
                confidence=0.51,
                strategy="mean_probability",
                models_evaluated=1,
                votes={"real": 0, "fake": 1},
                agreement="single_model",
                uncertainty_reason="ambiguous_probability",
                rationale="Ambiguous probability band across 1/1 backbone (1 FAKE, mean P(fake)=0.510).",
            ),
        ),
    ]
    return MultiFacePredictResponse(
        model="efficientnetv2_m",
        source="upload",
        sample_id=None,
        device="mps",
        image_width=960,
        image_height=420,
        oriented_preview_base64=None,
        face_detection_status="multi_face",
        min_face_size_px=48,
        faces_detected_total=4,
        faces_evaluated=3,
        skipped_tiny_faces=1,
        overall_verdict=MultiFaceOverallVerdictSchema(
            verdict="fake",
            manipulated_face_indices=[2],
            uncertain_face_indices=[3],
            real_face_indices=[1],
            rationale="Flagged FAKE because Face #2 shows synthetic manipulation; Face #3 is uncertain.",
        ),
        faces=faces,
        unavailable_models=[],
        total_inference_latency_ms=112.0,
        overall_peak_ram_mb=610.5,
    )


def _assert_valid_pdf(pdf_bytes: bytes, filename: str, sha256_prefix: str) -> None:
    assert pdf_bytes.startswith(b"%PDF-")
    assert b"%%EOF" in pdf_bytes[-128:]
    assert len(pdf_bytes) > 1000
    assert re.fullmatch(
        rf"forensic-report-{sha256_prefix}-\d{{8}}-\d{{6}}\.pdf",
        filename,
    ), filename


def test_request_schema_enforces_exact_mode_pairing_and_face_xai_keys() -> None:
    single = _make_predict_response()
    compare = _make_compare_response()
    multi = _make_multi_face_response()

    with pytest.raises(ValidationError):
        ForensicPdfReportRequest(mode="single", compare_result=compare)
    with pytest.raises(ValidationError):
        ForensicPdfReportRequest(mode="compare", single_result=single)
    with pytest.raises(ValidationError):
        ForensicPdfReportRequest(mode="multi_face", single_result=single, multi_face_result=multi)
    with pytest.raises(ValidationError):
        ForensicPdfReportRequest(mode="multi_face", multi_face_result=multi, face_xai_results={"0": single})
    with pytest.raises(ValidationError):
        ForensicPdfReportRequest(mode="multi_face", multi_face_result=multi, face_xai_results={"abc": single})
    with pytest.raises(ValidationError):
        ForensicPdfReportRequest(mode="multi_face", multi_face_result=multi, face_xai_results={"02": single})
    with pytest.raises(ValidationError):
        FaceAnalysisSchema(
            face_index=1,
            box=[1, 2],
            raw_box=[1, 2, 3, 4],
            detection_score=0.9,
            results=multi.faces[0].results,
            ensemble=multi.faces[0].ensemble,
        )
    with pytest.raises(ValidationError):
        FaceAnalysisSchema(
            face_index=1,
            box=[1, 2, 3, 4],
            raw_box=[1, 2, 3, 4, 5],
            detection_score=0.9,
            results=multi.faces[0].results,
            ensemble=multi.faces[0].ensemble,
        )

    valid = ForensicPdfReportRequest(
        mode="multi_face",
        multi_face_result=multi,
        face_xai_results={"2": single},
    )
    assert valid.mode == "multi_face"


def test_build_single_mode_pdf_contains_digest_verdict_and_model_name() -> None:
    raw = b"single-mode-evidence-bytes-issue-25"
    sha256_hex = hashlib.sha256(raw).hexdigest()
    img = Image.new("RGB", (480, 360), (200, 210, 220))
    try:
        req = ForensicPdfReportRequest(
            mode="single",
            generated_at="2027-01-01T20:30:00Z",
            single_result=_make_predict_response(
                "convnext_small",
                "convnext_small.fb_in22k_ft_in1k",
                "fake",
                0.92,
                face_crop_box=[100, 40, 340, 280],
            ),
        )
        pdf_bytes, filename = build_forensic_pdf_report(
            raw_bytes=raw,
            oriented_image=img,
            source="upload",
            source_label="portrait <test>.png",
            request=req,
            compress=False,
        )
        _assert_valid_pdf(pdf_bytes, filename, sha256_hex[:12])
        text = pdf_bytes.decode("latin-1", errors="ignore")
        assert sha256_hex in text
        assert "FAKE" in text
        assert "ConvNeXt-Small" in text
        assert "portrait" in text
    finally:
        img.close()


def test_build_compare_mode_pdf_includes_ensemble_and_all_three_models() -> None:
    raw = b"compare-mode-evidence-bytes"
    sha256_hex = hashlib.sha256(raw).hexdigest()
    img = Image.new("RGB", (256, 256), (180, 190, 200))
    try:
        req = ForensicPdfReportRequest(
            mode="compare",
            generated_at="2027-01-01T20:31:00Z",
            compare_result=_make_compare_response(source="sample", sample_id="fake_004"),
        )
        pdf_bytes, filename = build_forensic_pdf_report(
            raw_bytes=raw,
            oriented_image=img,
            source="sample",
            source_label="fake_004",
            request=req,
            sample_ground_truth="fake",
            compress=False,
        )
        _assert_valid_pdf(pdf_bytes, filename, sha256_hex[:12])
        text = pdf_bytes.decode("latin-1", errors="ignore")
        assert sha256_hex in text
        assert "EfficientNetV2-M" in text
        assert "ConvNeXt-Small" in text
        assert "SwinV2-Small" in text
        assert "Split 2 FAKE / 1 REAL" in text
        assert "fake_004" in text
        assert "Sample Ground Truth" in text
        assert "(FAKE)" in text
    finally:
        img.close()


def test_build_multi_face_pdf_preserves_caller_rgba_image_and_lists_all_faces() -> None:
    raw = b"multi-face-evidence-bytes"
    sha256_hex = hashlib.sha256(raw).hexdigest()
    img = Image.new("RGBA", (960, 420), (40, 110, 180, 210))
    try:
        req = ForensicPdfReportRequest(
            mode="multi_face",
            generated_at="2027-01-01T20:32:00Z",
            multi_face_result=_make_multi_face_response(),
            face_xai_results={
                "2": _make_predict_response(
                    "efficientnetv2_m",
                    "tf_efficientnetv2_m.in21k_ft_in1k",
                    "fake",
                    0.95,
                    xai_method="gradcam",
                    with_xai_images=True,
                )
            },
        )
        pdf_bytes, filename = build_forensic_pdf_report(
            raw_bytes=raw,
            oriented_image=img,
            source="upload",
            source_label="group_scene.png",
            request=req,
            compress=False,
        )
        _assert_valid_pdf(pdf_bytes, filename, sha256_hex[:12])
        text = pdf_bytes.decode("latin-1", errors="ignore")
        assert sha256_hex in text
        assert "Face #1" in text
        assert "Face #2" in text
        assert "Face #3" in text
        assert "Flagged FAKE because Face #2" in text
        assert "Skipped" in text
        # Caller's RGBA image must remain unmutated and unclosed.
        assert img.mode == "RGBA"
        assert img.size == (960, 420)
        assert img.getpixel((100, 100)) == (40, 110, 180, 210)
    finally:
        img.close()


def test_build_pdf_raises_service_error_422_on_corrupt_xai_base64() -> None:
    bad_single = _make_predict_response(with_xai_images=False)
    bad_single = bad_single.model_copy(update={"overlay_base64": "!!!not-valid-base64!!!"})
    req = ForensicPdfReportRequest(mode="single", single_result=bad_single)
    img = Image.new("RGB", (256, 256), (120, 120, 120))
    try:
        with pytest.raises(ServiceError) as exc_info:
            build_forensic_pdf_report(
                raw_bytes=b"bad-xai",
                oriented_image=img,
                source="upload",
                source_label="bad.png",
                request=req,
            )
        assert exc_info.value.status_code == 422
        assert exc_info.value.error == "invalid_xai_image"
    finally:
        img.close()
