"""Pure, stateless ReportLab forensic PDF generator (Milestone V2.1c, Issue #25)."""

from __future__ import annotations

import base64
import binascii
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import io
from typing import Literal
from xml.sax.saxutils import escape

from PIL import Image, ImageDraw, ImageFont, UnidentifiedImageError
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfgen import canvas
from reportlab.platypus import (
    Image as RLImage,
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from src.app.inference_service import MODEL_DISPLAY_NAMES, ServiceError
from src.app.schemas import (
    ComparePredictResponse,
    ForensicPdfReportRequest,
    PredictResponse,
    UnavailableModelSchema,
)

# Editorial Minimalism palette specified by Issue #25.
_REAL_HEX = "#1F4B36"
_FAKE_HEX = "#6B1D24"
_UNCERTAIN_HEX = "#8A5A00"
_INK_HEX = "#3B1518"
_MUTED_HEX = "#6F5E58"
_BORDER_HEX = "#E5DCD0"
_SURFACE_HEX = "#FFFDF9"
_BG_HEX = "#FAF6F0"

_VERDICT_PALETTE: dict[str, tuple[str, str]] = {
    "real": (_REAL_HEX, "#EEF4F0"),
    "fake": (_FAKE_HEX, "#F8EFF0"),
    "uncertain": (_UNCERTAIN_HEX, "#FBF4E6"),
}

_MODE_LABELS: dict[str, str] = {
    "single": "Single Model",
    "compare": "Sequential 3-Model Ensemble",
    "multi_face": "Multi-Face Forensic Pipeline",
}

_XAI_LABELS: dict[str, str] = {
    "none": "None (Disabled)",
    "gradcam": "Grad-CAM (HiResCAM)",
    "swin_attention": "SwinV2 Attention Map",
}

_FACE_STATUS_LABELS: dict[str, str] = {
    "cropped": "Face Auto-Cropped",
    "skipped_already_cropped": "Tight Face (Full Frame)",
    "no_face_detected": "No Face Detected (Full Frame)",
    "sample_bypassed": "Curated Sample (Uncropped)",
    "disabled": "Disabled (Full Frame)",
    "single_face": "Single Face Detected",
    "multi_face": "Multiple Faces Detected",
}

_MAX_XAI_IMAGE_BYTES = 10 * 1024 * 1024
_MAX_XAI_BASE64_CHARS = ((_MAX_XAI_IMAGE_BYTES + 2) // 3) * 4 + 4096
_MAX_XAI_IMAGE_SIDE_PX = 2048
_MAX_XAI_IMAGE_PIXELS = 4_194_304
_ANNOTATION_MAX_SIDE_PX = 1400

_PAGE_WIDTH, _PAGE_HEIGHT = A4
_MARGIN_X = 40.0
_MARGIN_TOP = 42.0
_MARGIN_BOTTOM = 50.0
_CONTENT_WIDTH = _PAGE_WIDTH - 2.0 * _MARGIN_X


def _pdf_safe_text(value: object) -> str:
    text = str(value)
    text = (
        text.replace("\u2192", "->")
        .replace("\u2013", "-")
        .replace("\u2014", "-")
        .replace("\u2026", "...")
    )
    return escape(text)


def _format_bytes(num_bytes: int) -> str:
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024.0:.1f} KB ({num_bytes:,} B)"
    return f"{num_bytes / (1024.0 * 1024.0):.2f} MB ({num_bytes:,} B)"


def _format_pct(prob: float) -> str:
    return f"{float(prob) * 100.0:.1f}%"


def _format_ms(value: float) -> str:
    return f"{float(value):.1f} ms"


def _format_mb(value: float) -> str:
    return f"{float(value):.1f} MB"


def _display_model_name(short_name: str) -> str:
    return MODEL_DISPLAY_NAMES.get(short_name, short_name)


def _parse_report_timestamp(raw_timestamp: str | None) -> datetime:
    if raw_timestamp and raw_timestamp.strip():
        candidate = raw_timestamp.strip()
        if candidate.endswith("Z"):
            candidate = candidate[:-1] + "+00:00"
        try:
            parsed = datetime.fromisoformat(candidate)
            if parsed.tzinfo is None:
                return parsed.replace(tzinfo=timezone.utc)
            return parsed.astimezone(timezone.utc)
        except ValueError:
            pass
    return datetime.now(timezone.utc)


def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    cleaned = hex_color.lstrip("#")
    return (int(cleaned[0:2], 16), int(cleaned[2:4], 16), int(cleaned[4:6], 16))


@dataclass(slots=True)
class EvidenceMetadata:
    """Bundled source, digest, and image geometry metadata for the PDF header table."""

    generated_at_utc: datetime
    source: Literal["upload", "sample"]
    source_label: str
    sample_ground_truth: str | None
    sha256_hex: str
    file_size_bytes: int
    oriented_size: tuple[int, int]


def _copy_to_rgb(image: Image.Image) -> Image.Image:
    """Create a fresh RGB copy of caller's image without mutating or closing it."""

    if image.mode in ("RGBA", "LA") or (
        image.mode == "P" and "transparency" in image.info
    ):
        rgba = image.convert("RGBA")
        try:
            canvas_rgb = Image.new("RGB", rgba.size, _hex_to_rgb(_BG_HEX))
            canvas_rgb.paste(rgba, mask=rgba.split()[3])
            return canvas_rgb
        finally:
            rgba.close()
    return image.convert("RGB")


def _decode_xai_image(b64_payload: str, *, field_name: str) -> Image.Image:
    if not isinstance(b64_payload, str) or not b64_payload.strip():
        raise ServiceError(
            status_code=422,
            error="invalid_xai_image",
            message=f"XAI image field {field_name!r} is empty or invalid.",
        )
    compact = b64_payload.strip()
    if len(compact) > _MAX_XAI_BASE64_CHARS:
        raise ServiceError(
            status_code=422,
            error="invalid_xai_image",
            message=f"XAI image field {field_name!r} exceeds maximum allowed encoded size.",
        )
    try:
        raw_bytes = base64.b64decode(compact, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ServiceError(
            status_code=422,
            error="invalid_xai_image",
            message=f"XAI image field {field_name!r} contains corrupt base64 data.",
        ) from exc

    if len(raw_bytes) == 0 or len(raw_bytes) > _MAX_XAI_IMAGE_BYTES:
        raise ServiceError(
            status_code=422,
            error="invalid_xai_image",
            message=f"XAI image field {field_name!r} decoded byte length is out of bounds.",
        )

    try:
        with Image.open(io.BytesIO(raw_bytes)) as opened:
            width, height = opened.size
            if (
                width <= 0
                or height <= 0
                or max(width, height) > _MAX_XAI_IMAGE_SIDE_PX
                or width * height > _MAX_XAI_IMAGE_PIXELS
            ):
                raise ServiceError(
                    status_code=422,
                    error="invalid_xai_image",
                    message=(
                        f"XAI image field {field_name!r} dimensions "
                        f"({width}x{height}) exceed safety limits."
                    ),
                )
            opened.load()
            return _copy_to_rgb(opened)
    except ServiceError:
        raise
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, ValueError) as exc:
        raise ServiceError(
            status_code=422,
            error="invalid_xai_image",
            message=f"XAI image field {field_name!r} could not be decoded as a valid image.",
        ) from exc


def _extract_annotations(
    request: ForensicPdfReportRequest,
) -> list[tuple[list[int], str, str]]:
    annotations: list[tuple[list[int], str, str]] = []
    if request.mode == "multi_face" and request.multi_face_result is not None:
        for face in request.multi_face_result.faces:
            if len(face.box) == 4:
                verdict = face.ensemble.verdict
                annotations.append(
                    (face.box, verdict, f"Face #{face.face_index} · {verdict.upper()}")
                )
    elif request.mode == "single" and request.single_result is not None:
        box = request.single_result.face_crop_box
        if box and len(box) == 4:
            verdict = request.single_result.predicted_class
            annotations.append((box, verdict, f"Face Crop · {verdict.upper()}"))
    elif request.mode == "compare" and request.compare_result is not None:
        box = request.compare_result.face_crop_box
        if box and len(box) == 4:
            verdict = request.compare_result.ensemble.verdict
            annotations.append((box, verdict, f"Face Crop · {verdict.upper()}"))
    return annotations


def _annotate_input_image(
    oriented_image: Image.Image,
    request: ForensicPdfReportRequest,
) -> tuple[Image.Image, int]:
    """Return an annotated RGB copy sized for PDF embedding and count of drawn boxes."""

    rgb_copy = _copy_to_rgb(oriented_image)
    orig_w, orig_h = rgb_copy.size
    longest = max(orig_w, orig_h)
    scale_x = 1.0
    scale_y = 1.0
    if longest > _ANNOTATION_MAX_SIDE_PX:
        scale = _ANNOTATION_MAX_SIDE_PX / float(longest)
        new_w = max(1, int(round(orig_w * scale)))
        new_h = max(1, int(round(orig_h * scale)))
        resized = rgb_copy.resize((new_w, new_h), Image.Resampling.LANCZOS)
        rgb_copy.close()
        rgb_copy = resized
        scale_x = new_w / float(orig_w)
        scale_y = new_h / float(orig_h)

    annotations = _extract_annotations(request)
    if not annotations:
        return rgb_copy, 0

    draw = ImageDraw.Draw(rgb_copy)
    img_w, img_h = rgb_copy.size
    stroke = max(3, int(round(max(img_w, img_h) / 260.0)))
    font_size = max(13, min(24, int(round(max(img_w, img_h) / 42.0))))
    font = ImageFont.load_default(size=font_size)
    drawn = 0

    for box, verdict, label in annotations:
        raw_x1, raw_y1, raw_x2, raw_y2 = box
        x1 = max(0, min(img_w - 1, int(round(raw_x1 * scale_x))))
        y1 = max(0, min(img_h - 1, int(round(raw_y1 * scale_y))))
        x2 = max(x1 + 1, min(img_w, int(round(raw_x2 * scale_x))))
        y2 = max(y1 + 1, min(img_h, int(round(raw_y2 * scale_y))))
        accent_hex, _ = _VERDICT_PALETTE.get(verdict, _VERDICT_PALETTE["uncertain"])
        accent_rgb = _hex_to_rgb(accent_hex)

        draw.rectangle(
            [x1, y1, x2 - 1, y2 - 1],
            outline=(255, 255, 255),
            width=stroke + 2,
        )
        draw.rectangle(
            [x1, y1, x2 - 1, y2 - 1],
            outline=accent_rgb,
            width=stroke,
        )

        text_bbox = draw.textbbox((0, 0), label, font=font)
        text_w = text_bbox[2] - text_bbox[0]
        text_h = text_bbox[3] - text_bbox[1]
        pad_x = 7
        pad_y = 4
        pill_w = text_w + 2 * pad_x
        pill_h = text_h + 2 * pad_y

        pill_x1 = max(0, min(img_w - pill_w, x1))
        pill_y1 = y1 - pill_h - 3 if y1 - pill_h - 3 >= 0 else min(img_h - pill_h, y1 + 3)
        pill_x2 = min(img_w, pill_x1 + pill_w)
        pill_y2 = min(img_h, pill_y1 + pill_h)
        draw.rectangle([pill_x1, pill_y1, pill_x2, pill_y2], fill=accent_rgb)
        draw.text(
            (pill_x1 + pad_x, pill_y1 + pad_y - text_bbox[1]),
            label,
            fill=(255, 253, 249),
            font=font,
        )
        drawn += 1

    return rgb_copy, drawn


def _pil_to_rl_image(
    image: Image.Image,
    *,
    max_width: float,
    max_height: float,
    fmt: Literal["PNG", "JPEG"] = "PNG",
) -> RLImage:
    buf = io.BytesIO()
    if fmt == "JPEG":
        image.save(buf, format="JPEG", quality=88)
    else:
        image.save(buf, format="PNG")
    buf.seek(0)
    img_w, img_h = image.size
    scale = min(max_width / float(img_w), max_height / float(img_h))
    return RLImage(buf, width=img_w * scale, height=img_h * scale)


def _build_styles() -> dict[str, ParagraphStyle]:
    ink = colors.HexColor(_INK_HEX)
    muted = colors.HexColor(_MUTED_HEX)
    return {
        "eyebrow": ParagraphStyle(
            "eyebrow",
            fontName="Helvetica-Bold",
            fontSize=7.2,
            leading=9.5,
            textColor=muted,
        ),
        "title": ParagraphStyle(
            "title",
            fontName="Times-Roman",
            fontSize=24,
            leading=28,
            textColor=ink,
        ),
        "subtitle": ParagraphStyle(
            "subtitle",
            fontName="Helvetica",
            fontSize=8.8,
            leading=12,
            textColor=muted,
        ),
        "section": ParagraphStyle(
            "section",
            fontName="Times-Bold",
            fontSize=13.5,
            leading=16.5,
            textColor=ink,
            spaceBefore=12,
            spaceAfter=5,
        ),
        "subhead": ParagraphStyle(
            "subhead",
            fontName="Helvetica-Bold",
            fontSize=9.3,
            leading=12,
            textColor=ink,
            spaceBefore=6,
            spaceAfter=3,
        ),
        "body": ParagraphStyle(
            "body",
            fontName="Helvetica",
            fontSize=8.5,
            leading=12,
            textColor=ink,
        ),
        "muted": ParagraphStyle(
            "muted",
            fontName="Helvetica-Oblique",
            fontSize=8.0,
            leading=11,
            textColor=muted,
        ),
        "cell": ParagraphStyle(
            "cell",
            fontName="Helvetica",
            fontSize=7.8,
            leading=10.2,
            textColor=ink,
        ),
        "cell_bold": ParagraphStyle(
            "cell_bold",
            fontName="Helvetica-Bold",
            fontSize=7.8,
            leading=10.2,
            textColor=ink,
        ),
        "mono": ParagraphStyle(
            "mono",
            fontName="Courier",
            fontSize=7.2,
            leading=9.5,
            textColor=ink,
        ),
        "header_cell": ParagraphStyle(
            "header_cell",
            fontName="Helvetica-Bold",
            fontSize=7.4,
            leading=9.5,
            textColor=colors.HexColor(_SURFACE_HEX),
        ),
        "caption": ParagraphStyle(
            "caption",
            fontName="Helvetica",
            fontSize=7.4,
            leading=9.8,
            textColor=muted,
            alignment=1,
        ),
    }


def _make_numbered_canvas(sha256_prefix: str):
    class _ForensicNumberedCanvas(canvas.Canvas):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._saved_page_states: list[dict] = []

        def showPage(self) -> None:
            self._saved_page_states.append(dict(self.__dict__))
            self._startPage()

        def save(self) -> None:
            page_count = len(self._saved_page_states)
            for state in self._saved_page_states:
                self.__dict__.update(state)
                self._draw_chrome(page_count)
                super().showPage()
            super().save()

        def _draw_chrome(self, page_count: int) -> None:
            self.saveState()
            if self._pageNumber > 1:
                self.setStrokeColor(colors.HexColor(_BORDER_HEX))
                self.setLineWidth(0.5)
                self.line(_MARGIN_X, _PAGE_HEIGHT - 28, _PAGE_WIDTH - _MARGIN_X, _PAGE_HEIGHT - 28)
                self.setFillColor(colors.HexColor(_MUTED_HEX))
                self.setFont("Helvetica", 6.8)
                self.drawString(
                    _MARGIN_X,
                    _PAGE_HEIGHT - 24,
                    "FORENSIC DEEPFAKE IMAGE ANALYSIS REPORT",
                )
                self.drawRightString(
                    _PAGE_WIDTH - _MARGIN_X,
                    _PAGE_HEIGHT - 24,
                    f"Evidence {sha256_prefix}",
                )

            self.setStrokeColor(colors.HexColor(_BORDER_HEX))
            self.setLineWidth(0.6)
            self.line(_MARGIN_X, 34, _PAGE_WIDTH - _MARGIN_X, 34)
            self.setFillColor(colors.HexColor(_MUTED_HEX))
            self.setFont("Helvetica", 6.8)
            self.drawString(
                _MARGIN_X,
                23,
                f"SHA-256: {sha256_prefix}...  |  Scope: 256x256 RGB face-crop screening (Hemg/deepfake-and-real-images). Not legal proof.",
            )
            self.drawRightString(
                _PAGE_WIDTH - _MARGIN_X,
                23,
                f"Page {self._pageNumber} of {page_count}",
            )
            self.restoreState()

    return _ForensicNumberedCanvas


def _build_metadata_table(
    *,
    styles: dict[str, ParagraphStyle],
    metadata: EvidenceMetadata,
    request: ForensicPdfReportRequest,
) -> Table:
    if request.mode == "single" and request.single_result is not None:
        device = request.single_result.device.upper()
        crop_status = _FACE_STATUS_LABELS.get(
            request.single_result.face_crop_status,
            request.single_result.face_crop_status,
        )
        skipped_text = None
    elif request.mode == "compare" and request.compare_result is not None:
        device = request.compare_result.device.upper()
        crop_status = _FACE_STATUS_LABELS.get(
            request.compare_result.face_crop_status,
            request.compare_result.face_crop_status,
        )
        skipped_text = None
    else:
        assert request.multi_face_result is not None
        device = request.multi_face_result.device.upper()
        crop_status = _FACE_STATUS_LABELS.get(
            request.multi_face_result.face_detection_status,
            request.multi_face_result.face_detection_status,
        )
        skipped_text = (
            f"{request.multi_face_result.skipped_tiny_faces} skipped "
            f"(min face size {request.multi_face_result.min_face_size_px} px; "
            f"{request.multi_face_result.faces_detected_total} detected total)"
        )

    rows: list[list[Paragraph]] = [
        [
            Paragraph("Report Generated (UTC)", styles["cell_bold"]),
            Paragraph(
                _pdf_safe_text(metadata.generated_at_utc.strftime("%Y-%m-%d %H:%M:%S UTC")),
                styles["cell"],
            ),
        ],
        [
            Paragraph("Analysis Mode", styles["cell_bold"]),
            Paragraph(_pdf_safe_text(_MODE_LABELS[request.mode]), styles["cell"]),
        ],
        [
            Paragraph("Evidence Source", styles["cell_bold"]),
            Paragraph(
                _pdf_safe_text(f"{metadata.source} - {metadata.source_label}"),
                styles["cell"],
            ),
        ],
    ]
    if metadata.sample_ground_truth:
        rows.append(
            [
                Paragraph("Sample Ground Truth", styles["cell_bold"]),
                Paragraph(
                    _pdf_safe_text(metadata.sample_ground_truth.upper()),
                    styles["cell_bold"],
                ),
            ]
        )
    rows.extend(
        [
            [
                Paragraph("SHA-256 Digest", styles["cell_bold"]),
                Paragraph(_pdf_safe_text(metadata.sha256_hex), styles["mono"]),
            ],
            [
                Paragraph("File Size", styles["cell_bold"]),
                Paragraph(_pdf_safe_text(_format_bytes(metadata.file_size_bytes)), styles["cell"]),
            ],
            [
                Paragraph("Oriented Dimensions", styles["cell_bold"]),
                Paragraph(
                    _pdf_safe_text(f"{metadata.oriented_size[0]} x {metadata.oriented_size[1]} px"),
                    styles["cell"],
                ),
            ],
            [
                Paragraph("Runtime Device", styles["cell_bold"]),
                Paragraph(_pdf_safe_text(device), styles["cell"]),
            ],
            [
                Paragraph("Face Crop / Detection Status", styles["cell_bold"]),
                Paragraph(_pdf_safe_text(crop_status), styles["cell"]),
            ],
        ]
    )
    if skipped_text is not None:
        rows.append(
            [
                Paragraph("Skipped Tiny Faces", styles["cell_bold"]),
                Paragraph(_pdf_safe_text(skipped_text), styles["cell"]),
            ]
        )

    table = Table(rows, colWidths=[156, _CONTENT_WIDTH - 156])
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor(_BG_HEX)),
                ("BACKGROUND", (1, 0), (1, -1), colors.HexColor(_SURFACE_HEX)),
                ("BOX", (0, 0), (-1, -1), 0.7, colors.HexColor(_BORDER_HEX)),
                ("INNERGRID", (0, 0), (-1, -1), 0.4, colors.HexColor(_BORDER_HEX)),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 4.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
            ]
        )
    )
    return table


def _build_verdict_callout(
    *,
    styles: dict[str, ParagraphStyle],
    request: ForensicPdfReportRequest,
) -> Table:
    if request.mode == "multi_face" and request.multi_face_result is not None:
        overall = request.multi_face_result.overall_verdict
        if overall is not None:
            verdict = overall.verdict
            heading = "WHOLE-IMAGE ROLL-UP VERDICT"
            summary = (
                f"{len(overall.manipulated_face_indices)} Fake  |  "
                f"{len(overall.uncertain_face_indices)} Uncertain  |  "
                f"{len(overall.real_face_indices)} Real"
            )
            rationale = overall.rationale
        else:
            verdict = "uncertain"
            heading = "WHOLE-IMAGE ROLL-UP VERDICT"
            summary = "No faces evaluated"
            rationale = "No valid faces were evaluated in this multi-face run."
    elif request.mode == "compare" and request.compare_result is not None:
        ens = request.compare_result.ensemble
        verdict = ens.verdict
        heading = "UNIFIED 3-MODEL ENSEMBLE VERDICT"
        summary = (
            f"Confidence {_format_pct(ens.confidence)}  |  "
            f"P(Real) {_format_pct(ens.probabilities.get('real', 0.0))}  |  "
            f"P(Fake) {_format_pct(ens.probabilities.get('fake', 0.0))}  |  "
            f"Votes {ens.votes.get('fake', 0)}F / {ens.votes.get('real', 0)}R"
        )
        rationale = ens.rationale
    else:
        assert request.single_result is not None
        res = request.single_result
        verdict = res.predicted_class
        heading = f"SINGLE-MODEL VERDICT ({_display_model_name(res.model).upper()})"
        summary = (
            f"Confidence {_format_pct(res.confidence)}  |  "
            f"P(Real) {_format_pct(res.probabilities.get('real', 0.0))}  |  "
            f"P(Fake) {_format_pct(res.probabilities.get('fake', 0.0))}"
        )
        rationale = (
            f"{_display_model_name(res.model)} ({res.model_name}) classifies the input "
            f"as {verdict.upper()} with {_format_pct(res.confidence)} confidence."
        )

    accent_hex, tint_hex = _VERDICT_PALETTE.get(verdict, _VERDICT_PALETTE["uncertain"])
    accent = colors.HexColor(accent_hex)
    verdict_style = ParagraphStyle(
        f"verdict_{verdict}",
        fontName="Times-Bold",
        fontSize=20,
        leading=23,
        textColor=accent,
    )
    heading_style = ParagraphStyle(
        f"verdict_head_{verdict}",
        fontName="Helvetica-Bold",
        fontSize=7.2,
        leading=9.2,
        textColor=accent,
    )
    data = [
        [
            Paragraph(_pdf_safe_text(heading), heading_style),
            Paragraph(_pdf_safe_text(summary), styles["cell_bold"]),
        ],
        [
            Paragraph(_pdf_safe_text(verdict.upper()), verdict_style),
            Paragraph(_pdf_safe_text(rationale), styles["body"]),
        ],
    ]
    callout = Table(data, colWidths=[150, _CONTENT_WIDTH - 150])
    callout.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(tint_hex)),
                ("BOX", (0, 0), (-1, -1), 0.8, accent),
                ("LINEBEFORE", (0, 0), (0, -1), 4.0, accent),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    return callout


def _build_models_table(
    *,
    styles: dict[str, ParagraphStyle],
    results: list[PredictResponse],
    totals_row: tuple[float, float, float] | None = None,
) -> Table:
    headers = [
        "Model",
        "Verdict",
        "P(Real)",
        "P(Fake)",
        "Confidence",
        "Infer ms",
        "XAI ms",
        "Peak RAM",
    ]
    rows: list[list[Paragraph]] = [[Paragraph(h, styles["header_cell"]) for h in headers]]
    for item in results:
        verdict = item.predicted_class
        accent_hex, _ = _VERDICT_PALETTE.get(verdict, _VERDICT_PALETTE["uncertain"])
        verdict_cell_style = ParagraphStyle(
            f"tbl_v_{verdict}",
            fontName="Helvetica-Bold",
            fontSize=7.8,
            leading=10.2,
            textColor=colors.HexColor(accent_hex),
        )
        rows.append(
            [
                Paragraph(_pdf_safe_text(_display_model_name(item.model)), styles["cell_bold"]),
                Paragraph(_pdf_safe_text(verdict.upper()), verdict_cell_style),
                Paragraph(_format_pct(item.probabilities.get("real", 0.0)), styles["cell"]),
                Paragraph(_format_pct(item.probabilities.get("fake", 0.0)), styles["cell"]),
                Paragraph(_format_pct(item.confidence), styles["cell"]),
                Paragraph(_format_ms(item.inference_latency_ms), styles["cell"]),
                Paragraph(
                    "Off" if item.xai_method == "none" else _format_ms(item.xai_latency_ms),
                    styles["cell"],
                ),
                Paragraph(_format_mb(item.peak_ram_mb), styles["cell"]),
            ]
        )
    if totals_row is not None:
        total_infer, total_xai, peak_ram = totals_row
        rows.append(
            [
                Paragraph("Totals / Peak", styles["cell_bold"]),
                Paragraph("-", styles["cell"]),
                Paragraph("-", styles["cell"]),
                Paragraph("-", styles["cell"]),
                Paragraph("-", styles["cell"]),
                Paragraph(_format_ms(total_infer), styles["cell_bold"]),
                Paragraph(_format_ms(total_xai), styles["cell_bold"]),
                Paragraph(_format_mb(peak_ram), styles["cell_bold"]),
            ]
        )

    col_widths = [110, 56, 50, 50, 62, 62, 58, _CONTENT_WIDTH - 448]
    table = Table(rows, colWidths=col_widths, repeatRows=1)
    style_cmds: list[tuple] = [
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(_INK_HEX)),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor(_SURFACE_HEX), colors.HexColor(_BG_HEX)]),
        ("BOX", (0, 0), (-1, -1), 0.7, colors.HexColor(_BORDER_HEX)),
        ("INNERGRID", (0, 0), (-1, -1), 0.35, colors.HexColor(_BORDER_HEX)),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 4.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
    ]
    if totals_row is not None:
        style_cmds.append(("LINEABOVE", (0, -1), (-1, -1), 0.8, colors.HexColor(_INK_HEX)))
    table.setStyle(TableStyle(style_cmds))
    return table


def _append_unavailable_models_note(
    story: list,
    styles: dict[str, ParagraphStyle],
    unavailable: list[UnavailableModelSchema],
) -> None:
    if not unavailable:
        return
    parts = [
        f"{item.display_name} ({item.model_name}): {item.reason}" for item in unavailable
    ]
    story.append(Spacer(1, 5))
    story.append(
        Paragraph(
            "<b>Unavailable Models:</b> " + _pdf_safe_text("; ".join(parts)),
            styles["muted"],
        )
    )


def _build_xai_plate_block(
    *,
    styles: dict[str, ParagraphStyle],
    item: PredictResponse,
    label_prefix: str,
    temp_images: list[Image.Image],
) -> KeepTogether | None:
    if item.xai_method == "none":
        return None
    overlay_b64 = item.overlay_base64 or item.heatmap_base64
    if not overlay_b64 and not item.original_base64:
        return None

    plate_max = 175.0
    cells: list[Paragraph | RLImage] = []
    captions: list[Paragraph] = []
    col_widths: list[float] = []

    if item.original_base64:
        orig_img = _decode_xai_image(
            item.original_base64,
            field_name=f"{item.model}.original_base64",
        )
        temp_images.append(orig_img)
        cells.append(_pil_to_rl_image(orig_img, max_width=plate_max, max_height=plate_max, fmt="PNG"))
        captions.append(Paragraph("256x256 Input Plate", styles["caption"]))
        col_widths.append(_CONTENT_WIDTH / 2.0)

    if overlay_b64:
        overlay_field = "overlay_base64" if item.overlay_base64 else "heatmap_base64"
        overlay_img = _decode_xai_image(
            overlay_b64,
            field_name=f"{item.model}.{overlay_field}",
        )
        temp_images.append(overlay_img)
        cells.append(
            _pil_to_rl_image(overlay_img, max_width=plate_max, max_height=plate_max, fmt="PNG")
        )
        method_label = _XAI_LABELS.get(item.xai_method, item.xai_method)
        caption_suffix = "Overlay" if item.overlay_base64 else "Heatmap"
        captions.append(
            Paragraph(_pdf_safe_text(f"{method_label} {caption_suffix}"), styles["caption"])
        )
        col_widths.append(_CONTENT_WIDTH / 2.0 if len(cells) == 2 else _CONTENT_WIDTH)

    if not cells:
        return None
    if len(col_widths) == 1:
        col_widths = [_CONTENT_WIDTH]

    title_text = (
        f"{label_prefix}{_display_model_name(item.model)} - "
        f"{item.predicted_class.upper()} ({_format_pct(item.confidence)}) | "
        f"{_XAI_LABELS.get(item.xai_method, item.xai_method)} ({_format_ms(item.xai_latency_ms)})"
    )
    plate_table = Table([cells, captions], colWidths=col_widths)
    plate_table.setStyle(
        TableStyle(
            [
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(_SURFACE_HEX)),
                ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor(_BORDER_HEX)),
                ("INNERGRID", (0, 0), (-1, 0), 0.4, colors.HexColor(_BORDER_HEX)),
                ("TOPPADDING", (0, 0), (-1, 0), 8),
                ("BOTTOMPADDING", (0, 0), (-1, 0), 4),
                ("TOPPADDING", (0, 1), (-1, 1), 2),
                ("BOTTOMPADDING", (0, 1), (-1, 1), 7),
            ]
        )
    )
    return KeepTogether([Paragraph(_pdf_safe_text(title_text), styles["subhead"]), plate_table, Spacer(1, 8)])


def _iter_xai_items(
    payload: PredictResponse | ComparePredictResponse,
) -> list[PredictResponse]:
    if isinstance(payload, ComparePredictResponse):
        return list(payload.results)
    return [payload]


def build_forensic_pdf_report(
    *,
    raw_bytes: bytes,
    oriented_image: Image.Image,
    source: Literal["upload", "sample"],
    source_label: str,
    request: ForensicPdfReportRequest,
    sample_ground_truth: str | None = None,
    compress: bool = True,
) -> tuple[bytes, str]:
    """Generate a vector multi-page forensic PDF report without running ML inference."""

    sha256_hex = hashlib.sha256(raw_bytes).hexdigest()
    generated_at_utc = _parse_report_timestamp(request.generated_at)
    filename = (
        f"forensic-report-{sha256_hex[:12]}-"
        f"{generated_at_utc.strftime('%Y%m%d-%H%M%S')}.pdf"
    )
    styles = _build_styles()
    temp_images: list[Image.Image] = []

    try:
        metadata = EvidenceMetadata(
            generated_at_utc=generated_at_utc,
            source=source,
            source_label=source_label,
            sample_ground_truth=sample_ground_truth,
            sha256_hex=sha256_hex,
            file_size_bytes=len(raw_bytes),
            oriented_size=oriented_image.size,
        )
        # 1. Header & Evidence Metadata
        story: list = [
            Paragraph(
                "FORENSIC AUTHENTICITY REPORT · DEEPFAKE IMAGE DETECTION",
                styles["eyebrow"],
            ),
            Spacer(1, 3),
            Paragraph("Deepfake Image Analysis Report", styles["title"]),
            Spacer(1, 2),
            Paragraph(
                _pdf_safe_text(
                    f"Evidence-backed screening summary ({_MODE_LABELS[request.mode]}) · "
                    "Generated offline with zero model re-inference"
                ),
                styles["subtitle"],
            ),
            Spacer(1, 10),
            _build_metadata_table(
                styles=styles,
                metadata=metadata,
                request=request,
            ),
            Spacer(1, 12),
        ]

        # 2. Color-coded Primary Verdict Callout
        story.append(_build_verdict_callout(styles=styles, request=request))
        story.append(Spacer(1, 10))

        # 3. Annotated Input Plate
        annotated_img, box_count = _annotate_input_image(oriented_image, request)
        temp_images.append(annotated_img)
        plate_rl = _pil_to_rl_image(
            annotated_img,
            max_width=_CONTENT_WIDTH - 16.0,
            max_height=280.0,
            fmt="JPEG",
        )
        caption_text = (
            f"Oriented input ({oriented_image.width} x {oriented_image.height} px) with "
            f"{box_count} color-coded bounding box overlay{'s' if box_count != 1 else ''}."
            if box_count > 0
            else f"Oriented input ({oriented_image.width} x {oriented_image.height} px) - full frame (no bounding box overlay)."
        )
        input_plate_table = Table(
            [[plate_rl], [Paragraph(_pdf_safe_text(caption_text), styles["caption"])]],
            colWidths=[_CONTENT_WIDTH],
        )
        input_plate_table.setStyle(
            TableStyle(
                [
                    ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(_SURFACE_HEX)),
                    ("BOX", (0, 0), (-1, -1), 0.7, colors.HexColor(_BORDER_HEX)),
                    ("TOPPADDING", (0, 0), (-1, 0), 8),
                    ("BOTTOMPADDING", (0, 0), (-1, 0), 4),
                    ("BOTTOMPADDING", (0, 1), (-1, 1), 7),
                ]
            )
        )
        story.append(
            KeepTogether(
                [
                    Paragraph("Annotated Input Plate", styles["section"]),
                    input_plate_table,
                ]
            )
        )

        # 4. Per-Model Breakdown & Telemetry
        story.append(Paragraph("Per-Model Breakdown &amp; Telemetry", styles["section"]))
        if request.mode == "single" and request.single_result is not None:
            story.append(_build_models_table(styles=styles, results=[request.single_result]))
        elif request.mode == "compare" and request.compare_result is not None:
            cmp = request.compare_result
            story.append(
                _build_models_table(
                    styles=styles,
                    results=cmp.results,
                    totals_row=(
                        cmp.total_inference_latency_ms,
                        cmp.total_xai_latency_ms,
                        cmp.overall_peak_ram_mb,
                    ),
                )
            )
            _append_unavailable_models_note(story, styles, cmp.unavailable_models)
        else:
            assert request.multi_face_result is not None
            mf = request.multi_face_result
            summary_rows = [
                [
                    Paragraph("Faces Evaluated", styles["header_cell"]),
                    Paragraph("Skipped Tiny Faces", styles["header_cell"]),
                    Paragraph("Total Infer Latency", styles["header_cell"]),
                    Paragraph("Overall Peak RAM", styles["header_cell"]),
                ],
                [
                    Paragraph(str(mf.faces_evaluated), styles["cell_bold"]),
                    Paragraph(
                        f"{mf.skipped_tiny_faces} (&lt; {mf.min_face_size_px} px)",
                        styles["cell_bold"],
                    ),
                    Paragraph(_format_ms(mf.total_inference_latency_ms), styles["cell_bold"]),
                    Paragraph(_format_mb(mf.overall_peak_ram_mb), styles["cell_bold"]),
                ],
            ]
            summary_table = Table(summary_rows, colWidths=[_CONTENT_WIDTH / 4.0] * 4)
            summary_table.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(_INK_HEX)),
                        ("BACKGROUND", (0, 1), (-1, 1), colors.HexColor(_SURFACE_HEX)),
                        ("BOX", (0, 0), (-1, -1), 0.7, colors.HexColor(_BORDER_HEX)),
                        ("INNERGRID", (0, 0), (-1, -1), 0.35, colors.HexColor(_BORDER_HEX)),
                        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                        ("TOPPADDING", (0, 0), (-1, -1), 5),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                    ]
                )
            )
            story.append(summary_table)
            _append_unavailable_models_note(story, styles, mf.unavailable_models)
            story.append(Spacer(1, 8))

            for face in mf.faces:
                verdict = face.ensemble.verdict
                accent_hex, _ = _VERDICT_PALETTE.get(verdict, _VERDICT_PALETTE["uncertain"])
                box_label = (
                    f"[{face.box[0]}, {face.box[1]}, {face.box[2]}, {face.box[3]}]"
                    if len(face.box) == 4
                    else str(face.box)
                )
                face_header = (
                    f"Face #{face.face_index} - "
                    f"<font color='{accent_hex}'>{verdict.upper()}</font> "
                    f"({ _format_pct(face.ensemble.confidence) })  |  "
                    f"Detection { _format_pct(face.detection_score) }  |  Crop {box_label}"
                )
                story.append(
                    KeepTogether(
                        [
                            Paragraph(face_header, styles["subhead"]),
                            Paragraph(_pdf_safe_text(face.ensemble.rationale), styles["muted"]),
                            Spacer(1, 3),
                            _build_models_table(styles=styles, results=face.results),
                            Spacer(1, 8),
                        ]
                    )
                )

        # 5. Aligned XAI Visualizations
        story.append(Paragraph("Aligned XAI Visualizations", styles["section"]))
        xai_blocks: list[KeepTogether] = []
        if request.mode == "single" and request.single_result is not None:
            block = _build_xai_plate_block(
                styles=styles,
                item=request.single_result,
                label_prefix="",
                temp_images=temp_images,
            )
            if block is not None:
                xai_blocks.append(block)
        elif request.mode == "compare" and request.compare_result is not None:
            for item in request.compare_result.results:
                block = _build_xai_plate_block(
                    styles=styles,
                    item=item,
                    label_prefix="",
                    temp_images=temp_images,
                )
                if block is not None:
                    xai_blocks.append(block)
        else:
            for face_key in sorted(request.face_xai_results.keys(), key=int):
                face_payload = request.face_xai_results[face_key]
                for item in _iter_xai_items(face_payload):
                    block = _build_xai_plate_block(
                        styles=styles,
                        item=item,
                        label_prefix=f"Face #{face_key} · ",
                        temp_images=temp_images,
                    )
                    if block is not None:
                        xai_blocks.append(block)

        if xai_blocks:
            story.extend(xai_blocks)
        elif request.mode == "multi_face":
            story.append(
                Paragraph(
                    "No per-face XAI overlays were inspected or cached before exporting this report. "
                    "Click 'Inspect XAI for Face #k' in the Detector UI before exporting to embed aligned heatmaps.",
                    styles["muted"],
                )
            )
        else:
            story.append(
                Paragraph(
                    "XAI visualization was disabled for this run (xai_method=none) or no heatmap images were supplied.",
                    styles["muted"],
                )
            )

        pdf_buf = io.BytesIO()
        doc = SimpleDocTemplate(
            pdf_buf,
            pagesize=A4,
            leftMargin=_MARGIN_X,
            rightMargin=_MARGIN_X,
            topMargin=_MARGIN_TOP,
            bottomMargin=_MARGIN_BOTTOM,
            title="Deepfake Image Forensic Analysis Report",
            author="Deepfake Image Detection & Explainability Pipeline",
            subject=f"SHA-256 {sha256_hex}",
            pageCompression=1 if compress else 0,
        )
        doc.build(story, canvasmaker=_make_numbered_canvas(sha256_hex[:12]))
        return pdf_buf.getvalue(), filename
    finally:
        for img in temp_images:
            img.close()
