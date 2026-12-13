"""Offline end-to-end tests for the Phase 2 training, resume, and export pipeline.

These tests drive the public Phase 2 entry points with an injected in-memory
dataset source, ``pretrained=False``, and a real Phase 1 manifest produced by
``run_phase1``. They never touch the network.
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import pytest
import torch

from src.data.splits import load_config, run_phase1
from src.data.transforms import build_eval_transform
from src.models import factory
from src.training import export as export_module
from src.training.train import ManifestDataset, build_scheduler, load_train_config, train_model
from tests.test_splits import build_corpus

REPO_ROOT = Path(__file__).resolve().parents[1]
DATASET_CONFIG = load_config(REPO_ROOT / "configs" / "dataset.yaml")
TRAIN_CONFIG = REPO_ROOT / "configs" / "train_convnext.yaml"

SHORT_NAME = "convnext_small"
MODEL_NAME = "convnext_small.fb_in22k_ft_in1k"
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


@pytest.fixture(scope="module")
def phase1(tmp_path_factory):
    root = tmp_path_factory.mktemp("phase1")
    corpus = build_corpus(real_count=8, fake_count=8)
    result = run_phase1(
        DATASET_CONFIG,
        dataset_source=corpus.source,
        output_dir=root,
        cache_dir=None,
    )
    return {
        "splits_dir": result.manifest_paths["train"].parent,
        "dataset_source": corpus.source,
        "dataset_config": DATASET_CONFIG,
    }


def _config(*, epochs: int = 1, patience: int = 3, grad_accum: int = 1) -> dict:
    config = load_train_config(TRAIN_CONFIG)
    config["pretrained"] = False
    config["training"].update(
        {
            "epochs": epochs,
            "batch_size": 2,
            "grad_accum_steps": grad_accum,
            "num_workers": 0,
            "early_stopping_patience": patience,
            "seed": 42,
        }
    )
    return config


def _train(phase1, output_dir: Path, *, resume: bool = False, **config_kwargs) -> dict:
    return train_model(
        _config(**config_kwargs),
        phase1["dataset_config"],
        dataset_source=phase1["dataset_source"],
        splits_dir=phase1["splits_dir"],
        output_dir=output_dir,
        device="cpu",
        resume=resume,
        max_train_samples=4,
        max_val_samples=2,
    )


def _checkpoints(output_dir: Path) -> tuple[Path, Path]:
    base = output_dir / "checkpoints" / SHORT_NAME
    return base / "last.pt", base / "best.pt"


def test_one_epoch_training_persists_resumable_and_stripped_artifacts(phase1, tmp_path: Path):
    output_dir = tmp_path / "run"
    summary = _train(phase1, output_dir)

    last_path, best_path = _checkpoints(output_dir)
    inference_path = output_dir / "checkpoints" / f"{SHORT_NAME}_inference.pt"
    history_path = output_dir / "reports" / f"train_{SHORT_NAME}_history.json"

    assert last_path.exists()
    assert best_path.exists()
    assert inference_path.exists()
    assert history_path.exists()
    assert summary["inference_checkpoint"] == inference_path

    last = torch.load(last_path, map_location="cpu", weights_only=True)
    best = torch.load(best_path, map_location="cpu", weights_only=True)

    required = {
        "model_state_dict",
        "optimizer_state_dict",
        "scheduler_state_dict",
        "scaler_state_dict",
        "epoch",
        "best_metric",
        "best_epoch",
        "epochs_without_improvement",
        "history",
    }
    for checkpoint in (last, best):
        assert required.issubset(checkpoint)
        assert checkpoint["epoch"] == 1
        assert len(checkpoint["history"]) == 1
        assert checkpoint["image_size"] == 256
        assert checkpoint["class_names"] == ["real", "fake"]
        assert checkpoint["short_name"] == SHORT_NAME
        assert checkpoint["model_name"] == MODEL_NAME
        assert checkpoint["mean"] == pytest.approx(IMAGENET_MEAN)
        assert checkpoint["std"] == pytest.approx(IMAGENET_STD)

    assert last["best_metric"] == best["best_metric"]
    assert best["best_metric"] == pytest.approx(last["history"][-1]["val_roc_auc"])
    assert best["best_epoch"] == last["best_epoch"] == 1

    history = json.loads(history_path.read_text(encoding="utf-8"))
    assert history["short_name"] == SHORT_NAME
    assert history["epochs_completed"] == 1
    assert len(history["history"]) == 1
    assert history["history"][0]["epoch"] == 1
    assert "val_roc_auc" in history["history"][0]

    payload = torch.load(inference_path, map_location="cpu", weights_only=True)
    for key in payload:
        lowered = key.lower()
        assert "optimizer" not in lowered
        assert "scheduler" not in lowered
        assert "scaler" not in lowered
    assert "state_dict" in payload
    assert payload["short_name"] == SHORT_NAME
    assert payload["model_name"] == MODEL_NAME
    assert payload["image_size"] == 256
    assert payload["num_classes"] == 2
    assert payload["class_names"] == ["real", "fake"]
    assert payload["mean"] == pytest.approx(IMAGENET_MEAN)
    assert payload["std"] == pytest.approx(IMAGENET_STD)
    assert payload["best_epoch"] == 1

    model, metadata = factory.load_inference_checkpoint(inference_path)
    assert model.training is False
    assert metadata["short_name"] == SHORT_NAME
    assert metadata["class_names"] == ["real", "fake"]
    assert "state_dict" not in metadata

    original = factory.build_model(SHORT_NAME, pretrained=False)
    original.load_state_dict(best["model_state_dict"])
    original.eval()

    inputs = torch.randn(2, 3, 256, 256)
    with torch.no_grad():
        expected_logits = original(inputs)
        loaded_logits = model(inputs)
    assert torch.allclose(expected_logits, loaded_logits, atol=1e-6)

    cli_output = tmp_path / "cli_inference.pt"
    assert export_module.main(["--checkpoint", str(best_path), "--output", str(cli_output)]) == 0
    assert cli_output.exists()
    cli_payload = torch.load(cli_output, map_location="cpu", weights_only=True)
    assert set(cli_payload) == set(payload)


def test_resume_continues_epoch_numbering_best_metric_and_history(phase1, tmp_path: Path):
    output_dir = tmp_path / "resume"

    first = _train(phase1, output_dir, epochs=1)
    first_history = first["history"][0]
    first_best = first["best_metric"]

    resumed = _train(phase1, output_dir, resume=True, epochs=2)

    last_path, best_path = _checkpoints(output_dir)
    last = torch.load(last_path, map_location="cpu", weights_only=True)
    best = torch.load(best_path, map_location="cpu", weights_only=True)

    assert resumed["start_epoch"] == 2
    assert resumed["epochs_completed"] == 2
    assert len(resumed["history"]) == 2
    assert resumed["history"][0] == first_history
    assert resumed["history"][1]["epoch"] == 2
    assert resumed["best_metric"] == pytest.approx(max(first_best, resumed["history"][1]["val_roc_auc"]))

    assert last["epoch"] == 2
    assert len(last["history"]) == 2
    assert last["best_metric"] == pytest.approx(resumed["best_metric"])
    assert last["best_epoch"] == resumed["best_epoch"]
    assert best["best_epoch"] == resumed["best_epoch"]
    assert (output_dir / "checkpoints" / f"{SHORT_NAME}_inference.pt").exists()


def test_early_stopping_stops_when_val_roc_auc_plateaus(phase1, tmp_path: Path):
    output_dir = tmp_path / "early-stop"
    summary = _train(phase1, output_dir, epochs=5, patience=1)

    last_path, _ = _checkpoints(output_dir)
    last = torch.load(last_path, map_location="cpu", weights_only=True)

    assert summary["stopped_early"] is True
    assert 1 <= len(summary["history"]) < 5
    assert last["epoch"] == len(summary["history"])
    assert last["epochs_without_improvement"] >= 1
    scores = [entry["val_roc_auc"] for entry in summary["history"]]
    assert summary["best_metric"] == pytest.approx(max(scores))


def test_gradient_accumulation_tail_is_flushed(phase1, tmp_path: Path):
    output_dir = tmp_path / "accum"
    summary = _train(phase1, output_dir, epochs=1, grad_accum=4)

    _, best_path = _checkpoints(output_dir)
    best = torch.load(best_path, map_location="cpu", weights_only=True)
    assert best["epoch"] == 1
    assert summary["grad_accum_steps"] == 4
    assert all(torch.isfinite(tensor).all() for tensor in best["model_state_dict"].values())


def test_lr_schedule_warmup_then_cosine_decay():
    parameter = torch.nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.SGD([parameter], lr=1.0)
    scheduler = build_scheduler(optimizer, total_epochs=5, warmup_epochs=1)

    learning_rates = [optimizer.param_groups[0]["lr"]]
    for _ in range(4):
        optimizer.step()
        scheduler.step()
        learning_rates.append(optimizer.param_groups[0]["lr"])

    assert learning_rates[0] < learning_rates[1]
    assert learning_rates[1] == pytest.approx(1.0)
    assert learning_rates[-1] < learning_rates[1]
    assert all(
        later < earlier
        for earlier, later in zip(learning_rates[1:], learning_rates[2:])
    )


def test_manifest_dataset_is_picklable_and_reloads_exact_rows(phase1):
    split_sources = {
        name: phase1["dataset_source"][name] for name in phase1["dataset_source"]
    }
    dataset = ManifestDataset(
        phase1["splits_dir"] / "train.csv",
        split_sources,
        build_eval_transform(IMAGENET_MEAN, IMAGENET_STD),
        max_samples=3,
    )

    restored = pickle.loads(pickle.dumps(dataset))
    assert len(restored) == 3

    tensor, label = restored[0]
    assert tensor.shape == (3, 256, 256)
    assert label in (0, 1)


def test_load_inference_checkpoint_rejects_drifted_metadata(phase1, tmp_path: Path):
    output_dir = tmp_path / "metadata"
    _train(phase1, output_dir)
    inference_path = output_dir / "checkpoints" / f"{SHORT_NAME}_inference.pt"
    payload = torch.load(inference_path, map_location="cpu", weights_only=True)

    drifted_classes = dict(payload)
    drifted_classes["class_names"] = ["fake", "real"]
    classes_path = tmp_path / "bad_classes.pt"
    torch.save(drifted_classes, classes_path)
    with pytest.raises(ValueError, match="class_names"):
        factory.load_inference_checkpoint(classes_path)

    drifted_size = dict(payload)
    drifted_size["image_size"] = 224
    size_path = tmp_path / "bad_size.pt"
    torch.save(drifted_size, size_path)
    with pytest.raises(ValueError, match="image_size"):
        factory.load_inference_checkpoint(size_path)

    drifted_model = dict(payload)
    drifted_model["model_name"] = "resnet50"
    model_path = tmp_path / "bad_model.pt"
    torch.save(drifted_model, model_path)
    with pytest.raises(ValueError, match="model_name"):
        factory.load_inference_checkpoint(model_path)

    last_path, best_path = _checkpoints(output_dir)
    assert last_path.exists()
    assert best_path.exists()
