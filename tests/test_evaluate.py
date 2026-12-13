"""Offline end-to-end behavioral tests for Phase 3 evaluation & sample export (Issue #4).

Exercises the Offline ML Pipeline Seam from Issue #1 using ``pretrained=False``,
CPU execution, a real Phase 1 ``test.csv`` manifest, and stripped
``*_inference.pt`` checkpoints exported via ``src.training.export``.
"""

from __future__ import annotations

import csv
import gc
import json
from pathlib import Path

import pytest
import torch
from PIL import Image

from src.data.splits import load_config, run_phase1
from src.models import factory
from src.training import evaluate as evaluate_module
from src.training.evaluate import evaluate_models, main
from src.training.export import export_inference_checkpoint
from tests.test_splits import build_corpus

REPO_ROOT = Path(__file__).resolve().parents[1]
DATASET_CONFIG = load_config(REPO_ROOT / "configs" / "dataset.yaml")
ALL_MODELS = ("efficientnetv2_m", "convnext_small", "swinv2_small")


def _export_synthetic_inference_checkpoint(
    short_name: str,
    checkpoint_dir: Path,
    *,
    bias_delta: tuple[float, float],
    best_val_roc_auc: float,
    best_epoch: int,
) -> Path:
    torch.manual_seed(17)
    model = factory.build_model(short_name, pretrained=False)
    head = model.get_classifier()
    weight_scale = 1e-6 if short_name == "efficientnetv2_m" else 0.05
    with torch.no_grad():
        head.weight.mul_(weight_scale)
        head.bias.copy_(torch.tensor(bias_delta, dtype=head.bias.dtype))

    metadata = factory.model_metadata(model)
    raw_ckpt = checkpoint_dir / short_name / "best.pt"
    raw_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            **metadata,
            "model_state_dict": model.state_dict(),
            "best_val_roc_auc": best_val_roc_auc,
            "best_epoch": best_epoch,
            "epoch": best_epoch,
        },
        raw_ckpt,
    )
    inference_path = export_inference_checkpoint(raw_ckpt)
    raw_ckpt.unlink()
    return inference_path


@pytest.fixture(scope="module")
def phase3_bundle(tmp_path_factory):
    root = tmp_path_factory.mktemp("phase3")
    corpus = build_corpus(real_count=30, fake_count=30, seed=11)
    phase1_dir = root / "phase1"
    result = run_phase1(
        DATASET_CONFIG,
        dataset_source=corpus.source,
        output_dir=phase1_dir,
        cache_dir=None,
    )

    checkpoints_dir = root / "checkpoints"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)

    # Bias heads in opposite directions so the test suite exercises both
    # false positives (efficientnetv2_m, swinv2_small) and false negatives
    # (convnext_small) alongside cross-model error analysis.
    _export_synthetic_inference_checkpoint(
        "efficientnetv2_m",
        checkpoints_dir,
        bias_delta=(-2.0, 2.0),
        best_val_roc_auc=0.91,
        best_epoch=4,
    )
    _export_synthetic_inference_checkpoint(
        "convnext_small",
        checkpoints_dir,
        bias_delta=(2.0, -2.0),
        best_val_roc_auc=0.95,
        best_epoch=6,
    )
    _export_synthetic_inference_checkpoint(
        "swinv2_small",
        checkpoints_dir,
        bias_delta=(-1.8, 1.8),
        best_val_roc_auc=0.93,
        best_epoch=5,
    )

    return {
        "splits_dir": result.manifest_paths["test"].parent,
        "checkpoints_dir": checkpoints_dir,
        "dataset_source": corpus.source,
        "dataset_config": DATASET_CONFIG,
    }


def _load_test_rows(splits_dir: Path) -> list[dict[str, str]]:
    with (splits_dir / "test.csv").open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_multi_model_evaluation_report_error_analysis_and_samples(
    phase3_bundle, tmp_path: Path, monkeypatch, capsys
):
    output_dir = tmp_path / "eval-all"
    gc_calls = {"count": 0}
    real_collect = gc.collect

    def spy_collect(*args, **kwargs):
        gc_calls["count"] += 1
        return real_collect(*args, **kwargs)

    monkeypatch.setattr(evaluate_module.gc, "collect", spy_collect)

    summary = evaluate_models(
        phase3_bundle["dataset_config"],
        dataset_source=phase3_bundle["dataset_source"],
        splits_dir=phase3_bundle["splits_dir"],
        checkpoints_dir=phase3_bundle["checkpoints_dir"],
        output_dir=output_dir,
        batch_size=2,
        num_samples=4,
        top_errors=2,
        device="cpu",
    )

    assert gc_calls["count"] >= len(ALL_MODELS)

    stdout = capsys.readouterr().out
    for short_name in ALL_MODELS:
        assert short_name in stdout

    report_path = output_dir / "reports" / "test_benchmark_report.json"
    samples_index_path = output_dir / "samples" / "index.json"
    assert summary["report_path"] == report_path
    assert summary["samples_index_path"] == samples_index_path
    assert report_path.exists()
    assert samples_index_path.exists()

    report = json.loads(report_path.read_text(encoding="utf-8"))
    test_rows = _load_test_rows(phase3_bundle["splits_dir"])
    test_count = len(test_rows)

    assert report["phase"] == 3
    assert report["split"] == "test"
    assert report["dataset_id"] == DATASET_CONFIG["hf_dataset_id"]
    assert report["test_samples_count"] == test_count
    assert report["class_names"] == ["real", "fake"]
    assert set(report["models"]) == set(ALL_MODELS)

    for short_name in ALL_MODELS:
        entry = report["models"][short_name]
        assert entry["short_name"] == short_name
        assert entry["image_size"] == 256
        metrics = entry["metrics"]
        for metric_name in ("accuracy", "precision", "recall", "f1", "roc_auc"):
            assert 0.0 <= metrics[metric_name] <= 1.0
        assert metrics["support"] == test_count

        cm = metrics["confusion_matrix"]
        assert len(cm) == 2 and len(cm[0]) == 2 and len(cm[1]) == 2
        tn, fp = cm[0]
        fn, tp = cm[1]
        assert tn + fp + fn + tp == test_count

        err = entry["error_analysis"]
        assert err["false_positives_count"] == fp
        assert err["false_negatives_count"] == fn
        assert err["total_errors"] == fp + fn
        assert err["error_rate"] == pytest.approx((fp + fn) / test_count)
        assert len(err["high_confidence_fp"]) <= 2
        assert len(err["high_confidence_fn"]) <= 2

        fp_list = err["high_confidence_fp"]
        assert fp_list == sorted(fp_list, key=lambda item: item["prob_fake"], reverse=True)
        for item in fp_list:
            assert item["true_label"] == 0
            assert item["true_label_name"] == "real"
            assert item["predicted_label"] == 1
            assert item["predicted_label_name"] == "fake"
            assert set(item) >= {
                "sample_id",
                "source_split",
                "source_index",
                "true_label",
                "true_label_name",
                "predicted_label",
                "predicted_label_name",
                "prob_real",
                "prob_fake",
                "confidence",
            }

        fn_list = err["high_confidence_fn"]
        assert fn_list == sorted(fn_list, key=lambda item: item["prob_real"], reverse=True)
        for item in fn_list:
            assert item["true_label"] == 1
            assert item["true_label_name"] == "fake"
            assert item["predicted_label"] == 0
            assert item["predicted_label_name"] == "real"

        assert entry["checkpoint"] == f"{short_name}_inference.pt"
        assert entry["confusion_matrix_plot"] == f"confusion_matrix_{short_name}.png"
        assert not Path(entry["checkpoint"]).is_absolute()
        assert not Path(entry["confusion_matrix_plot"]).is_absolute()
        assert "/" not in entry["checkpoint"] and "\\" not in entry["checkpoint"]
        assert "/" not in entry["confusion_matrix_plot"] and "\\" not in entry["confusion_matrix_plot"]
        assert "/content/" not in entry["checkpoint"]
        assert "/content/" not in entry["confusion_matrix_plot"]

        cm_plot = output_dir / "reports" / entry["confusion_matrix_plot"]
        assert cm_plot.exists()
        assert summary["confusion_matrix_plots"][short_name] == cm_plot
        with Image.open(cm_plot) as img:
            assert img.format == "PNG"
            assert img.width > 0 and img.height > 0

    comparison = report["comparison_table"]
    assert len(comparison) == len(ALL_MODELS)
    roc_aucs = [row["roc_auc"] for row in comparison]
    assert roc_aucs == sorted(roc_aucs, reverse=True)
    assert report["best_model_by_roc_auc"] == comparison[0]["short_name"]

    cross = report["cross_model_error_analysis"]
    assert cross is not None
    assert set(cross["models_compared"]) == set(ALL_MODELS)
    assert cross["shared_errors_count"] >= 0
    assert set(cross["model_unique_errors"]) == set(ALL_MODELS)
    assert any(
        cross["model_unique_errors"][name]["count"] > 0 for name in ALL_MODELS
    )

    samples_index = json.loads(samples_index_path.read_text(encoding="utf-8"))
    assert samples_index["count"] == 4
    assert len(samples_index["samples"]) == 4
    labels_exported = [item["label_name"] for item in samples_index["samples"]]
    assert labels_exported.count("real") == 2
    assert labels_exported.count("fake") == 2

    for sample in samples_index["samples"]:
        assert sample["width"] == 256
        assert sample["height"] == 256
        assert sample["category"] in {"clear", "challenging"}
        assert set(sample["predictions"]) == set(ALL_MODELS)
        png_path = output_dir / "samples" / sample["filename"]
        assert png_path.exists()
        with Image.open(png_path) as img:
            assert img.mode == "RGB"
            assert img.size == (256, 256)


def test_curated_samples_cap_gracefully_and_are_deterministic(
    phase3_bundle, tmp_path: Path
):
    test_count = len(_load_test_rows(phase3_bundle["splits_dir"]))
    out_a = tmp_path / "run-a"
    out_b = tmp_path / "run-b"

    evaluate_models(
        phase3_bundle["dataset_config"],
        dataset_source=phase3_bundle["dataset_source"],
        splits_dir=phase3_bundle["splits_dir"],
        checkpoints_dir=phase3_bundle["checkpoints_dir"],
        output_dir=out_a,
        models=["convnext_small"],
        batch_size=2,
        num_samples=99,
        device="cpu",
    )
    evaluate_models(
        phase3_bundle["dataset_config"],
        dataset_source=phase3_bundle["dataset_source"],
        splits_dir=phase3_bundle["splits_dir"],
        checkpoints_dir=phase3_bundle["checkpoints_dir"],
        output_dir=out_b,
        models=["convnext_small"],
        batch_size=2,
        num_samples=99,
        device="cpu",
    )

    index_a = json.loads((out_a / "samples" / "index.json").read_text(encoding="utf-8"))
    index_b = json.loads((out_b / "samples" / "index.json").read_text(encoding="utf-8"))
    assert index_a["count"] == test_count
    assert index_a["samples"] == index_b["samples"]

    report_a = json.loads(
        (out_a / "reports" / "test_benchmark_report.json").read_text(encoding="utf-8")
    )
    assert list(report_a["models"]) == ["convnext_small"]
    assert report_a["cross_model_error_analysis"] is None


def test_evaluate_raises_when_checkpoints_missing(phase3_bundle, tmp_path: Path):
    empty_ckpts = tmp_path / "empty-ckpts"
    empty_ckpts.mkdir()

    with pytest.raises(FileNotFoundError, match="checkpoint"):
        evaluate_models(
            phase3_bundle["dataset_config"],
            dataset_source=phase3_bundle["dataset_source"],
            splits_dir=phase3_bundle["splits_dir"],
            checkpoints_dir=empty_ckpts,
            output_dir=tmp_path / "out",
            device="cpu",
        )

    with pytest.raises(FileNotFoundError, match="convnext_small"):
        evaluate_models(
            phase3_bundle["dataset_config"],
            dataset_source=phase3_bundle["dataset_source"],
            splits_dir=phase3_bundle["splits_dir"],
            checkpoints_dir=empty_ckpts,
            output_dir=tmp_path / "out",
            models=["convnext_small"],
            device="cpu",
        )

    with pytest.raises(FileNotFoundError, match="missing.pt"):
        evaluate_models(
            phase3_bundle["dataset_config"],
            dataset_source=phase3_bundle["dataset_source"],
            splits_dir=phase3_bundle["splits_dir"],
            checkpoints=[tmp_path / "missing.pt"],
            output_dir=tmp_path / "out",
            device="cpu",
        )

    with pytest.raises(ValueError, match="models.*checkpoints|checkpoints.*models|both"):
        evaluate_models(
            phase3_bundle["dataset_config"],
            dataset_source=phase3_bundle["dataset_source"],
            splits_dir=phase3_bundle["splits_dir"],
            checkpoints_dir=phase3_bundle["checkpoints_dir"],
            models=["convnext_small"],
            checkpoints=[phase3_bundle["checkpoints_dir"] / "convnext_small_inference.pt"],
            output_dir=tmp_path / "out",
            device="cpu",
        )

    bad_splits = tmp_path / "bad-splits"
    bad_splits.mkdir()
    with (bad_splits / "test.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["sample_id", "source_split", "source_index", "label", "label_name"],
        )
        writer.writeheader()
        writer.writerow(
            {
                "sample_id": "bad:0",
                "source_split": next(iter(phase3_bundle["dataset_source"])),
                "source_index": 0,
                "label": 0,
                "label_name": "fake",
            }
        )
    with pytest.raises(ValueError, match="label_name"):
        evaluate_models(
            phase3_bundle["dataset_config"],
            dataset_source=phase3_bundle["dataset_source"],
            splits_dir=bad_splits,
            checkpoints_dir=phase3_bundle["checkpoints_dir"],
            models=["convnext_small"],
            output_dir=tmp_path / "out",
            device="cpu",
        )


def test_evaluate_accepts_explicit_checkpoint_paths_and_computes_shared_errors(
    phase3_bundle, tmp_path: Path
):
    ckpt_a = phase3_bundle["checkpoints_dir"] / "efficientnetv2_m_inference.pt"
    ckpt_b = phase3_bundle["checkpoints_dir"] / "swinv2_small_inference.pt"

    summary = evaluate_models(
        phase3_bundle["dataset_config"],
        dataset_source=phase3_bundle["dataset_source"],
        splits_dir=phase3_bundle["splits_dir"],
        checkpoints=[ckpt_a, ckpt_b],
        output_dir=tmp_path / "explicit-ckpts",
        batch_size=2,
        num_samples=2,
        top_errors=10,
        device="cpu",
    )

    report = summary["report"]
    assert list(report["models"]) == ["efficientnetv2_m", "swinv2_small"]
    cross = report["cross_model_error_analysis"]
    assert cross is not None
    assert cross["models_compared"] == ["efficientnetv2_m", "swinv2_small"]
    assert cross["shared_errors_count"] > 0
    assert len(cross["shared_error_sample_ids"]) == cross["shared_errors_count"]


def test_evaluate_cli_main_smoke_run(phase3_bundle, tmp_path: Path, monkeypatch, capsys):
    output_dir = tmp_path / "cli-eval"
    monkeypatch.setattr(
        evaluate_module, "load_hf_splits", lambda *_args, **_kwargs: phase3_bundle["dataset_source"]
    )
    monkeypatch.setattr(
        evaluate_module, "resolve_device", lambda device=None: torch.device("cpu")
    )

    exit_code = main(
        [
            "--dataset-config",
            str(REPO_ROOT / "configs" / "dataset.yaml"),
            "--splits-dir",
            str(phase3_bundle["splits_dir"]),
            "--checkpoints-dir",
            str(phase3_bundle["checkpoints_dir"]),
            "--output-dir",
            str(output_dir),
            "--cache-dir",
            str(tmp_path / "cache"),
            "--models",
            "convnext_small",
            "--batch-size",
            "2",
            "--num-samples",
            "2",
            "--top-errors",
            "3",
            "--max-test-samples",
            "4",
        ]
    )
    assert exit_code == 0

    stdout = capsys.readouterr().out
    cli_summary = json.loads(stdout[stdout.index("{") :])
    assert cli_summary["test_samples_count"] == 4
    assert cli_summary["models"] == ["convnext_small"]
    assert Path(cli_summary["report_path"]).exists()
    assert Path(cli_summary["samples_index_path"]).exists()
