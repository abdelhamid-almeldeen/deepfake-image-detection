"""Local FastAPI HTTP API Seam tests for Phase 5c (Issue #8).

Drives ``src.app.main.create_app`` through ``httpx.AsyncClient`` +
``httpx.ASGITransport`` verifying held-out benchmark reporting, Phase 1 audit
summaries, path-safe confusion matrix plot serving, samples index hardening,
and end-to-end static frontend bundle delivery.
"""

from __future__ import annotations

from dataclasses import dataclass
import io
import json
from pathlib import Path
import shutil
import subprocess

from PIL import Image
import pytest

from src.app.main import create_app
from tests._api_test_helpers import api_request as _request


@dataclass(frozen=True)
class _BenchmarkFixtureRow:
    short_name: str
    model_name: str
    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float
    confusion_matrix: list[list[int]]
    false_positives: int
    false_negatives: int


def _write_png(path: Path, color: tuple[int, int, int] = (24, 120, 210)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color).save(buf, format="PNG")
    path.write_bytes(buf.getvalue())


def _sample_phase1_audit_payload() -> dict:
    return {
        "phase": 1,
        "generated_at": "2026-12-13T20:22:46.394256+00:00",
        "dataset": {
            "hf_dataset_id": "Hemg/deepfake-and-real-images",
            "image_size": 256,
            "seed": 42,
        },
        "raw": {
            "total": 190335,
            "per_class": {"real": 95201, "fake": 95134},
        },
        "filtering": {
            "corrupted": {"count": 0, "samples": []},
            "invalid_mode": {"count": 0, "modes_seen": {}, "samples": []},
            "valid": {"total": 190335, "per_class": {"real": 95201, "fake": 95134}},
        },
        "deduplication": {
            "exact_md5": {"duplicates_removed": 17135, "unique": 173200},
            "near_phash": {"duplicates_removed": 14498, "unique": 158702},
            "total_removed": 31633,
        },
        "class_balance": {
            "post_dedup_total": 158702,
            "per_class": {"real": 66685, "fake": 92017},
            "proportions": {"real": 0.4201900417134, "fake": 0.5798099582866},
        },
        "splits": {
            "train": {
                "count": 126964,
                "proportions": 0.8000151226827639,
                "per_class": {"real": 53349, "fake": 73615},
            },
            "val": {
                "count": 15869,
                "proportions": 0.09999243865861804,
                "per_class": {"real": 6668, "fake": 9201},
            },
            "test": {
                "count": 15869,
                "proportions": 0.09999243865861804,
                "per_class": {"real": 6668, "fake": 9201},
            },
        },
        "leakage_check": {
            "exact_md5_cross_split": 0,
            "near_phash_cross_split": 0,
            "near_phash_pairs": [],
            "passed": True,
        },
    }


def _sample_benchmark_payload(reports_dir: Path) -> dict:
    specs = [
        _BenchmarkFixtureRow(
            short_name="swinv2_small",
            model_name="swinv2_small_window8_256.ms_in1k",
            accuracy=0.9712,
            precision=0.968,
            recall=0.975,
            f1=0.9715,
            roc_auc=0.9945,
            confusion_matrix=[[6500, 168], [230, 8971]],
            false_positives=168,
            false_negatives=230,
        ),
        _BenchmarkFixtureRow(
            short_name="convnext_small",
            model_name="convnext_small.fb_in22k_ft_in1k",
            accuracy=0.964,
            precision=0.960,
            recall=0.969,
            f1=0.9645,
            roc_auc=0.9912,
            confusion_matrix=[[6440, 228], [285, 8916]],
            false_positives=228,
            false_negatives=285,
        ),
        _BenchmarkFixtureRow(
            short_name="efficientnetv2_m",
            model_name="tf_efficientnetv2_m.in21k_ft_in1k",
            accuracy=0.955,
            precision=0.952,
            recall=0.958,
            f1=0.955,
            roc_auc=0.988,
            confusion_matrix=[[6380, 288], [386, 8815]],
            false_positives=288,
            false_negatives=386,
        ),
    ]
    models: dict = {}
    comparison_table: list = []
    for row in specs:
        plot_name = f"confusion_matrix_{row.short_name}.png"
        _write_png(reports_dir / plot_name)
        models[row.short_name] = {
            "short_name": row.short_name,
            "model_name": row.model_name,
            "image_size": 256,
            "checkpoint": f"{row.short_name}_inference.pt",
            "best_val_roc_auc": round(row.roc_auc - 0.002, 4),
            "best_epoch": 6,
            "metrics": {
                "accuracy": row.accuracy,
                "precision": row.precision,
                "recall": row.recall,
                "f1": row.f1,
                "roc_auc": row.roc_auc,
                "confusion_matrix": row.confusion_matrix,
                "threshold": 0.5,
                "support": 15869,
            },
            "confusion_matrix_plot": plot_name,
            "error_analysis": {
                "false_positives_count": row.false_positives,
                "false_negatives_count": row.false_negatives,
                "total_errors": row.false_positives + row.false_negatives,
                "error_rate": (row.false_positives + row.false_negatives) / 15869.0,
                "high_confidence_fp": [],
                "high_confidence_fn": [],
            },
        }
        comparison_table.append(
            {
                "short_name": row.short_name,
                "model_name": row.model_name,
                "accuracy": row.accuracy,
                "precision": row.precision,
                "recall": row.recall,
                "f1": row.f1,
                "roc_auc": row.roc_auc,
                "false_positives": row.false_positives,
                "false_negatives": row.false_negatives,
            }
        )

    return {
        "phase": 3,
        "generated_at": "2026-12-14T02:00:00+00:00",
        "dataset_id": "Hemg/deepfake-and-real-images",
        "split": "test",
        "test_samples_count": 15869,
        "class_names": ["real", "fake"],
        "models": models,
        "comparison_table": comparison_table,
        "best_model_by_roc_auc": "swinv2_small",
        "cross_model_error_analysis": {
            "models_compared": ["swinv2_small", "convnext_small", "efficientnetv2_m"],
            "shared_errors_count": 142,
            "shared_error_sample_ids": ["test:101", "test:202"],
            "model_unique_errors": {
                "swinv2_small": {"count": 41, "sample_ids": ["test:303"]},
                "convnext_small": {"count": 68, "sample_ids": ["test:404"]},
                "efficientnetv2_m": {"count": 115, "sample_ids": ["test:505"]},
            },
        },
    }


def test_samples_handles_non_list_samples_and_non_string_generated_at(
    tmp_path: Path,
) -> None:
    checkpoints_dir = tmp_path / "checkpoints"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    samples_dir = tmp_path / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)

    (samples_dir / "index.json").write_text(
        json.dumps({"generated_at": 12345, "samples": None}),
        encoding="utf-8",
    )

    app = create_app(
        checkpoints_dir=checkpoints_dir,
        samples_dir=samples_dir,
        frontend_dist_dir=tmp_path / "missing_dist",
        device="cpu",
    )

    catalog_resp = _request(app, "GET", "/api/samples")
    assert catalog_resp.status_code == 200
    assert catalog_resp.json() == {"generated_at": None, "count": 0, "samples": []}

    img_resp = _request(app, "GET", "/api/samples/real_001/image")
    assert img_resp.status_code == 404
    assert img_resp.json()["error"] == "sample_not_found"

    predict_resp = _request(
        app,
        "POST",
        "/api/predict",
        data={"sample_id": "real_001", "model": "efficientnetv2_m", "xai": "none"},
    )
    assert predict_resp.status_code == 404
    assert predict_resp.json()["error"] == "sample_not_found"


def test_reports_populated_benchmark_and_phase1_audit(tmp_path: Path) -> None:
    checkpoints_dir = tmp_path / "checkpoints"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    reports_dir = tmp_path / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    benchmark_payload = _sample_benchmark_payload(reports_dir)
    (reports_dir / "test_benchmark_report.json").write_text(
        json.dumps(benchmark_payload),
        encoding="utf-8",
    )
    (reports_dir / "phase1_data_audit.json").write_text(
        json.dumps(_sample_phase1_audit_payload()),
        encoding="utf-8",
    )

    app = create_app(
        checkpoints_dir=checkpoints_dir,
        samples_dir=tmp_path / "samples",
        reports_dir=reports_dir,
        frontend_dist_dir=tmp_path / "missing_dist",
        device="cpu",
    )

    resp = _request(app, "GET", "/api/reports")
    assert resp.status_code == 200
    body = resp.json()

    assert body["benchmark_available"] is True
    assert body["dataset_id"] == "Hemg/deepfake-and-real-images"
    assert body["split"] == "test"
    assert body["test_samples_count"] == 15869
    assert body["class_names"] == ["real", "fake"]
    assert body["best_model_by_roc_auc"] == "swinv2_small"

    assert [row["short_name"] for row in body["comparison_table"]] == [
        "swinv2_small",
        "convnext_small",
        "efficientnetv2_m",
    ]
    assert set(body["models"].keys()) == {
        "efficientnetv2_m",
        "convnext_small",
        "swinv2_small",
    }
    swin_entry = body["models"]["swinv2_small"]
    assert swin_entry["display_name"] == "SwinV2-Small"
    assert swin_entry["metrics"]["confusion_matrix"] == [[6500, 168], [230, 8971]]
    assert swin_entry["confusion_matrix_url"] == "/api/reports/plots/confusion_matrix_swinv2_small.png"
    assert body["cross_model_error_analysis"]["shared_errors_count"] == 142

    audit = body["dataset_audit"]
    assert audit is not None
    assert audit["raw_total"] == 190335
    assert audit["corrupted_count"] == 0
    assert audit["invalid_mode_count"] == 0
    assert audit["md5_duplicates_removed"] == 17135
    assert audit["phash_duplicates_removed"] == 14498
    assert audit["total_duplicates_removed"] == 31633
    assert audit["post_dedup_total"] == 158702
    assert audit["splits"]["train"]["count"] == 126964
    assert audit["splits"]["val"]["count"] == 15869
    assert audit["splits"]["test"]["count"] == 15869
    assert audit["leakage_check"]["exact_md5_cross_split"] == 0
    assert audit["leakage_check"]["near_phash_cross_split"] == 0
    assert audit["leakage_check"]["passed"] is True


def test_reports_graceful_degradation_with_optional_audit_only(tmp_path: Path) -> None:
    checkpoints_dir = tmp_path / "checkpoints"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)

    # 1. Completely missing reports_dir -> 200 benchmark_available=False, dataset_audit=None
    app_missing = create_app(
        checkpoints_dir=checkpoints_dir,
        samples_dir=tmp_path / "samples",
        reports_dir=tmp_path / "missing_reports",
        frontend_dist_dir=tmp_path / "missing_dist",
        device="cpu",
    )
    resp_missing = _request(app_missing, "GET", "/api/reports")
    assert resp_missing.status_code == 200
    body_missing = resp_missing.json()
    assert body_missing["benchmark_available"] is False
    assert body_missing["models"] == {}
    assert body_missing["comparison_table"] == []
    assert body_missing["dataset_audit"] is None
    assert "test_benchmark_report.json" in body_missing["status_message"]

    # 2. Reports dir with phase1_data_audit.json only -> dataset_audit still populated
    audit_only_dir = tmp_path / "audit_only_reports"
    audit_only_dir.mkdir(parents=True, exist_ok=True)
    (audit_only_dir / "phase1_data_audit.json").write_text(
        json.dumps(_sample_phase1_audit_payload()),
        encoding="utf-8",
    )
    app_audit_only = create_app(
        checkpoints_dir=checkpoints_dir,
        samples_dir=tmp_path / "samples",
        reports_dir=audit_only_dir,
        frontend_dist_dir=tmp_path / "missing_dist",
        device="cpu",
    )
    resp_audit = _request(app_audit_only, "GET", "/api/reports")
    assert resp_audit.status_code == 200
    body_audit = resp_audit.json()
    assert body_audit["benchmark_available"] is False
    assert body_audit["models"] == {}
    assert body_audit["comparison_table"] == []
    assert body_audit["dataset_audit"] is not None
    assert body_audit["dataset_audit"]["raw_total"] == 190335
    assert body_audit["dataset_audit"]["post_dedup_total"] == 158702


def test_report_plot_serving_and_path_traversal_protection(tmp_path: Path) -> None:
    checkpoints_dir = tmp_path / "checkpoints"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    reports_dir = tmp_path / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    (tmp_path / "secret.png").write_bytes(b"outside")
    _write_png(reports_dir / "confusion_matrix_convnext_small.png")

    app = create_app(
        checkpoints_dir=checkpoints_dir,
        samples_dir=tmp_path / "samples",
        reports_dir=reports_dir,
        frontend_dist_dir=tmp_path / "missing_dist",
        device="cpu",
    )

    ok_resp = _request(app, "GET", "/api/reports/plots/confusion_matrix_convnext_small.png")
    assert ok_resp.status_code == 200
    assert ok_resp.headers["content-type"] == "image/png"
    with Image.open(io.BytesIO(ok_resp.content)) as rendered:
        rendered.load()
        assert rendered.format == "PNG"

    missing_resp = _request(app, "GET", "/api/reports/plots/confusion_matrix_swinv2_small.png")
    assert missing_resp.status_code == 404
    assert missing_resp.json()["error"] == "report_plot_not_found"

    for unsafe_path in (
        "/api/reports/plots/..%2Fsecret.png",
        "/api/reports/plots/%2e%2e/secret.png",
        "/api/reports/plots/test_benchmark_report.json",
    ):
        bad_resp = _request(app, "GET", unsafe_path)
        assert bad_resp.status_code in (400, 404)
        assert "error" in bad_resp.json()


@pytest.mark.parametrize(
    "bad_matrix",
    [
        [[1, 2, 3], [4, 5]],
        [1, 2],
        [[-1, 0], [0, 1]],
        [[True, 0], [0, 1]],
    ],
)
def test_reports_rejects_malformed_confusion_matrix_shapes(
    tmp_path: Path,
    bad_matrix: list,
) -> None:
    checkpoints_dir = tmp_path / "checkpoints"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    reports_dir = tmp_path / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    payload = _sample_benchmark_payload(reports_dir)
    payload["models"]["swinv2_small"]["metrics"]["confusion_matrix"] = bad_matrix
    (reports_dir / "test_benchmark_report.json").write_text(
        json.dumps(payload),
        encoding="utf-8",
    )

    app = create_app(
        checkpoints_dir=checkpoints_dir,
        samples_dir=tmp_path / "samples",
        reports_dir=reports_dir,
        frontend_dist_dir=tmp_path / "missing_dist",
        device="cpu",
    )
    resp = _request(app, "GET", "/api/reports")
    assert resp.status_code == 500
    assert resp.json()["error"] == "invalid_report_json"


def test_static_dist_end_to_end_serving_with_benchmark_dashboard() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    frontend_dir = repo_root / "frontend"
    dist_dir = frontend_dir / "dist"
    reports_dir = repo_root / "artifacts" / "reports"
    if not (dist_dir / "index.html").is_file() and shutil.which("npm") is not None:
        if not (frontend_dir / "node_modules").is_dir():
            subprocess.run(["npm", "ci"], cwd=frontend_dir, check=True)
        subprocess.run(["npm", "run", "build"], cwd=frontend_dir, check=True)
    if not (dist_dir / "index.html").is_file():
        raise AssertionError(f"Expected built frontend bundle at {dist_dir / 'index.html'}.")

    app = create_app(
        checkpoints_dir=repo_root / "artifacts" / "checkpoints",
        samples_dir=repo_root / "artifacts" / "samples",
        reports_dir=reports_dir,
        frontend_dist_dir=dist_dir,
        device="cpu",
    )

    root_resp = _request(app, "GET", "/")
    assert root_resp.status_code == 200
    assert "text/html" in root_resp.headers["content-type"]

    js_assets = sorted((dist_dir / "assets").glob("*.js"))
    css_assets = sorted((dist_dir / "assets").glob("*.css"))
    assert js_assets and css_assets

    js_resp = _request(app, "GET", f"/assets/{js_assets[0].name}")
    assert js_resp.status_code == 200
    assert "Benchmark Dashboard" in js_resp.text
    assert "Phase 1 Dataset" in js_resp.text

    css_resp = _request(app, "GET", f"/assets/{css_assets[0].name}")
    assert css_resp.status_code == 200

    health_resp = _request(app, "GET", "/api/health")
    assert health_resp.status_code == 200
    assert health_resp.json()["status"] == "ok"

    samples_resp = _request(app, "GET", "/api/samples")
    assert samples_resp.status_code == 200
    assert "samples" in samples_resp.json()

    reports_resp = _request(app, "GET", "/api/reports")
    assert reports_resp.status_code == 200
    reports_body = reports_resp.json()
    assert reports_body["dataset_audit"]["raw_total"] == 190335
    assert reports_body["dataset_audit"]["post_dedup_total"] == 158702
    assert reports_body["dataset_audit"]["leakage_check"]["passed"] is True



