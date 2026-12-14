"""Offline end-to-end tests for the Phase 2 training, resume, and export pipeline.

These tests drive the public Phase 2 entry points with an injected in-memory
dataset source, ``pretrained=False``, and a real Phase 1 manifest produced by
``run_phase1``. They never touch the network.
"""

from __future__ import annotations

import csv
import json
import pickle
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader

from src.data.splits import load_config, run_phase1
from src.data.transforms import build_eval_transform
from src.models import factory
from src.training import export as export_module
from src.training import train as train_module
from src.training.train import (
    AmpState,
    ManifestDataset,
    _checkpoint_payload,
    _load_resume_checkpoint,
    _lr_scale,
    _train_epoch,
    build_scheduler,
    load_train_config,
    resolve_amp,
    train_model,
)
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


def _interrupt_second_evaluation(monkeypatch):
    """Make the second validation pass raise, simulating a Colab disconnect."""

    original_evaluate = train_module.evaluate
    calls = {"count": 0}

    def flaky_evaluate(*args, **kwargs):
        calls["count"] += 1
        if calls["count"] == 2:
            raise RuntimeError("simulated mid-run interruption")
        return original_evaluate(*args, **kwargs)

    monkeypatch.setattr(train_module, "evaluate", flaky_evaluate)
    return original_evaluate


def test_resume_completes_interrupted_final_epoch(phase1, tmp_path: Path, monkeypatch):
    output_dir = tmp_path / "interrupted"
    original_evaluate = _interrupt_second_evaluation(monkeypatch)

    with pytest.raises(RuntimeError, match="simulated mid-run interruption"):
        _train(phase1, output_dir, epochs=2)

    last_path, best_path = _checkpoints(output_dir)
    assert last_path.exists()
    assert best_path.exists()
    last = torch.load(last_path, map_location="cpu", weights_only=True)
    assert last["epoch"] == 1
    assert last["total_epochs"] == 2
    assert last["stopped_early"] is False
    assert len(last["history"]) == 1
    first_history = last["history"][0]
    first_best = last["best_metric"]

    monkeypatch.setattr(train_module, "evaluate", original_evaluate)
    resumed = _train(phase1, output_dir, resume=True, epochs=2)

    inference_path = output_dir / "checkpoints" / f"{SHORT_NAME}_inference.pt"
    last = torch.load(last_path, map_location="cpu", weights_only=True)
    best = torch.load(best_path, map_location="cpu", weights_only=True)

    assert resumed["start_epoch"] == 2
    assert resumed["epochs_completed"] == 2
    assert len(resumed["history"]) == 2
    assert resumed["history"][0] == first_history
    assert resumed["history"][1]["epoch"] == 2
    assert resumed["best_metric"] == pytest.approx(
        max(first_best, resumed["history"][1]["val_roc_auc"])
    )

    # The LR schedule must resume from the restored scheduler state rather than
    # silently restarting the one-epoch warmup.
    expected_lr = _config(epochs=2)["training"]["lr"] * _lr_scale(1, 2, 1)
    assert resumed["history"][1]["lr"] == pytest.approx(expected_lr)

    assert last["epoch"] == 2
    assert last["total_epochs"] == 2
    assert len(last["history"]) == 2
    assert last["history"][0] == first_history
    assert last["best_metric"] == pytest.approx(resumed["best_metric"])
    assert last["best_epoch"] == resumed["best_epoch"]
    assert best["best_epoch"] == resumed["best_epoch"]
    assert inference_path.exists()


def test_resume_of_early_stopped_run_skips_training_and_preserves_state(
    phase1, tmp_path: Path, monkeypatch
):
    output_dir = tmp_path / "stopped"
    first = _train(phase1, output_dir, epochs=5, patience=1)
    assert first["stopped_early"] is True

    last_path, best_path = _checkpoints(output_dir)
    inference_path = output_dir / "checkpoints" / f"{SHORT_NAME}_inference.pt"
    history_path = output_dir / "reports" / f"train_{SHORT_NAME}_history.json"

    last_before = torch.load(last_path, map_location="cpu", weights_only=True)
    assert last_before["stopped_early"] is True
    last_bytes = last_path.read_bytes()
    history_before = json.loads(history_path.read_text(encoding="utf-8"))
    assert history_before["stopped_early"] is True
    inference_path.unlink()

    def fail_training(*_args, **_kwargs):
        raise AssertionError("resumed early-stopped run trained an extra epoch")

    monkeypatch.setattr(train_module, "_train_epoch", fail_training)
    resumed = _train(phase1, output_dir, resume=True, epochs=5, patience=1)

    assert resumed["stopped_early"] is True
    assert resumed["epochs_completed"] == first["epochs_completed"]
    assert resumed["history"] == first["history"]
    assert last_path.read_bytes() == last_bytes
    assert inference_path.exists()

    history_after = json.loads(history_path.read_text(encoding="utf-8"))
    assert history_after["stopped_early"] is True
    assert history_after["history"] == history_before["history"]


def test_resume_rejects_mismatched_total_epochs(phase1, tmp_path: Path):
    output_dir = tmp_path / "mismatch"
    _train(phase1, output_dir, epochs=1)

    with pytest.raises(ValueError, match="total_epochs"):
        _train(phase1, output_dir, resume=True, epochs=2)


def test_early_stopping_stops_when_val_roc_auc_plateaus(
    phase1, tmp_path: Path, capsys
):
    output_dir = tmp_path / "early-stop"
    summary = _train(phase1, output_dir, epochs=5, patience=1)

    last_path, _ = _checkpoints(output_dir)
    last = torch.load(last_path, map_location="cpu", weights_only=True)

    assert summary["stopped_early"] is True
    assert 1 <= len(summary["history"]) < 5
    assert last["epoch"] == len(summary["history"])
    assert last["stopped_early"] is True
    assert last["epochs_without_improvement"] >= 1
    scores = [entry["val_roc_auc"] for entry in summary["history"]]
    assert summary["best_metric"] == pytest.approx(max(scores))

    printed = capsys.readouterr().out
    assert "[EARLY STOP]" in printed


def test_gradient_accumulation_tail_is_flushed(phase1, tmp_path: Path):
    output_dir = tmp_path / "accum"
    summary = _train(phase1, output_dir, epochs=1, grad_accum=4)

    _, best_path = _checkpoints(output_dir)
    best = torch.load(best_path, map_location="cpu", weights_only=True)
    assert best["epoch"] == 1
    assert summary["grad_accum_steps"] == 4
    assert all(torch.isfinite(tensor).all() for tensor in best["model_state_dict"].values())


def test_gradient_accumulation_tail_window_scales_by_actual_window_size():
    torch.manual_seed(0)
    inputs = torch.randn(3, 4)
    targets = torch.tensor([0, 1, 0], dtype=torch.long)
    dataset = list(zip(inputs.unsqueeze(1), targets.unsqueeze(1)))
    loader = DataLoader(dataset, batch_size=None, shuffle=False)

    criterion = nn.CrossEntropyLoss()
    amp = AmpState("fp32", torch.float32, False, None)

    model_accum = nn.Linear(4, 2, bias=False)
    optimizer_accum = torch.optim.SGD(model_accum.parameters(), lr=0.5)
    step_grads: list[torch.Tensor] = []
    original_step = optimizer_accum.step

    def record_step(*args, **kwargs):
        step_grads.append(model_accum.weight.grad.detach().clone())
        return original_step(*args, **kwargs)

    optimizer_accum.step = record_step  # type: ignore[method-assign]
    _train_epoch(
        model_accum,
        loader,
        criterion,
        optimizer_accum,
        torch.device("cpu"),
        amp,
        grad_accum_steps=2,
    )

    assert len(step_grads) == 2

    # The final window has only 1 batch (batch index 2), so its gradient must
    # match the exact unscaled single-batch gradient rather than 0.5x of it.
    model_ref = nn.Linear(4, 2, bias=False)
    with torch.no_grad():
        model_ref.weight.copy_(model_accum.weight.detach())
        # Undo the second SGD step to reconstruct weights entering window 2.
        model_ref.weight.add_(0.5 * step_grads[1])
    model_ref.zero_grad()
    loss_last = criterion(model_ref(inputs[2:3]), targets[2:3])
    loss_last.backward()

    assert torch.allclose(step_grads[1], model_ref.weight.grad, atol=1e-6)


def test_cli_main_supports_batch_size_grad_accum_and_resume(
    phase1, tmp_path: Path, monkeypatch, capsys
):
    config = _config(epochs=2, grad_accum=1)
    config_path = tmp_path / "train_config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    output_dir = tmp_path / "cli-run"
    monkeypatch.setattr(
        train_module, "load_hf_splits", lambda *_args, **_kwargs: phase1["dataset_source"]
    )
    monkeypatch.setattr(
        train_module, "resolve_device", lambda device=None: torch.device("cpu")
    )

    with pytest.raises(ValueError, match="batch_size|batch-size"):
        train_module.main(
            [
                "--config",
                str(config_path),
                "--dataset-config",
                str(REPO_ROOT / "configs" / "dataset.yaml"),
                "--splits-dir",
                str(phase1["splits_dir"]),
                "--output-dir",
                str(output_dir),
                "--batch-size",
                "0",
            ]
        )

    with pytest.raises(ValueError, match="grad_accum_steps|grad-accum-steps"):
        train_module.main(
            [
                "--config",
                str(config_path),
                "--dataset-config",
                str(REPO_ROOT / "configs" / "dataset.yaml"),
                "--splits-dir",
                str(phase1["splits_dir"]),
                "--output-dir",
                str(output_dir),
                "--grad-accum-steps",
                "0",
            ]
        )

    original_evaluate = _interrupt_second_evaluation(monkeypatch)
    base_args = [
        "--config",
        str(config_path),
        "--dataset-config",
        str(REPO_ROOT / "configs" / "dataset.yaml"),
        "--splits-dir",
        str(phase1["splits_dir"]),
        "--output-dir",
        str(output_dir),
        "--cache-dir",
        str(tmp_path / "cache"),
        "--batch-size",
        "2",
        "--grad-accum-steps",
        "2",
        "--max-train-samples",
        "4",
        "--max-val-samples",
        "2",
    ]
    with pytest.raises(RuntimeError, match="simulated mid-run interruption"):
        train_module.main(base_args)

    capsys.readouterr()
    monkeypatch.setattr(train_module, "evaluate", original_evaluate)
    exit_code = train_module.main([*base_args, "--resume"])
    assert exit_code == 0

    stdout = capsys.readouterr().out
    assert "Epoch 2/2 |" in stdout
    json_start = stdout.index("{")
    cli_summary = json.loads(stdout[json_start:])
    assert cli_summary["start_epoch"] == 2
    assert cli_summary["epochs_completed"] == 2
    assert cli_summary["batch_size"] == 2
    assert cli_summary["grad_accum_steps"] == 2
    assert Path(cli_summary["inference_checkpoint"]).exists()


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


def test_manifest_dataset_validates_bounds_upfront_and_uses_compact_arrays(
    phase1, tmp_path: Path
):
    split_sources = {
        name: phase1["dataset_source"][name] for name in phase1["dataset_source"]
    }
    transform = build_eval_transform(IMAGENET_MEAN, IMAGENET_STD)

    dataset = ManifestDataset(
        phase1["splits_dir"] / "train.csv",
        split_sources,
        transform,
    )
    assert not hasattr(dataset, "_rows")
    assert dataset._source_indices.dtype == np.int64
    assert dataset._labels.dtype == np.int8

    bad_split_manifest = tmp_path / "bad_split.csv"
    with bad_split_manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["sample_id", "source_split", "source_index", "label", "label_name"],
        )
        writer.writeheader()
        writer.writerow(
            {
                "sample_id": "missing:0",
                "source_split": "nonexistent_split",
                "source_index": 0,
                "label": 0,
                "label_name": "real",
            }
        )
    with pytest.raises(KeyError, match="nonexistent_split"):
        ManifestDataset(bad_split_manifest, split_sources, transform)

    first_split = next(iter(split_sources))
    oob_manifest = tmp_path / "oob.csv"
    with oob_manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["sample_id", "source_split", "source_index", "label", "label_name"],
        )
        writer.writeheader()
        writer.writerow(
            {
                "sample_id": f"{first_split}:999999",
                "source_split": first_split,
                "source_index": len(split_sources[first_split]),
                "label": 1,
                "label_name": "fake",
            }
        )
    with pytest.raises(IndexError, match="source_index"):
        ManifestDataset(oob_manifest, split_sources, transform)


def test_resolve_amp_cuda_bf16_vs_fp16_and_scaler_persistence(
    tmp_path: Path, monkeypatch
):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    amp_bf16 = resolve_amp(torch.device("cuda"), "auto")
    assert amp_bf16.name == "bf16"
    assert amp_bf16.dtype is torch.bfloat16
    assert amp_bf16.enabled is True
    assert amp_bf16.scaler is None

    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: False)
    amp_fp16 = resolve_amp(torch.device("cuda"), "auto")
    assert amp_fp16.name == "fp16"
    assert amp_fp16.dtype is torch.float16
    assert amp_fp16.enabled is True
    assert amp_fp16.scaler is not None
    assert amp_fp16.scaler.is_enabled() is True

    amp_fp16.scaler.load_state_dict(
        {
            "scale": 1024.0,
            "growth_factor": 2.0,
            "backoff_factor": 0.5,
            "growth_interval": 2000,
            "_growth_tracker": 7,
        }
    )

    model = nn.Linear(4, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    scheduler = build_scheduler(optimizer, total_epochs=2, warmup_epochs=1)
    metadata = {
        "short_name": SHORT_NAME,
        "model_name": MODEL_NAME,
        "image_size": 256,
        "num_classes": 2,
        "class_names": ["real", "fake"],
        "mean": IMAGENET_MEAN,
        "std": IMAGENET_STD,
    }
    payload = _checkpoint_payload(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        amp=amp_fp16,
        epoch=1,
        best_metric=0.9,
        best_epoch=1,
        epochs_without_improvement=0,
        history=[],
        metadata=metadata,
        total_epochs=2,
        stopped_early=False,
    )
    ckpt_path = tmp_path / "fp16_last.pt"
    torch.save(payload, ckpt_path)

    resumed_model = nn.Linear(4, 2)
    resumed_optimizer = torch.optim.SGD(resumed_model.parameters(), lr=0.1)
    resumed_scheduler = build_scheduler(resumed_optimizer, total_epochs=2, warmup_epochs=1)
    resumed_amp = resolve_amp(torch.device("cuda"), "auto")
    assert resumed_amp.scaler is not None

    _load_resume_checkpoint(
        ckpt_path,
        model=resumed_model,
        optimizer=resumed_optimizer,
        scheduler=resumed_scheduler,
        amp=resumed_amp,
        metadata=metadata,
        total_epochs=2,
    )
    restored_state = resumed_amp.scaler.state_dict()
    assert restored_state["scale"] == pytest.approx(1024.0)
    assert restored_state["_growth_tracker"] == 7


def test_resolve_amp_falls_back_to_fp16_on_emulated_bf16_t4(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda,
        "is_bf16_supported",
        lambda including_emulation=True: including_emulation,
    )
    amp_emulated = resolve_amp(torch.device("cuda"), "auto")
    assert amp_emulated.name == "fp16"
    assert amp_emulated.dtype is torch.float16
    assert amp_emulated.enabled is True
    assert amp_emulated.scaler is not None

    monkeypatch.setattr(
        torch.cuda,
        "is_bf16_supported",
        lambda including_emulation=True: True,
    )
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev=None: (7, 5))
    amp_turing = resolve_amp(torch.device("cuda"), "auto")
    assert amp_turing.name == "fp16"
    assert amp_turing.dtype is torch.float16
    assert amp_turing.scaler is not None

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev=None: (8, 9))
    amp_ada = resolve_amp(torch.device("cuda"), "auto")
    assert amp_ada.name == "bf16"
    assert amp_ada.dtype is torch.bfloat16
    assert amp_ada.scaler is None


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

    drifted_mean = dict(payload)
    drifted_mean["mean"] = [0.5, 0.5, 0.5]
    mean_path = tmp_path / "bad_mean.pt"
    torch.save(drifted_mean, mean_path)
    with pytest.raises(ValueError, match="mean"):
        factory.load_inference_checkpoint(mean_path)

    drifted_std = dict(payload)
    drifted_std["std"] = [0.5, 0.5, 0.5]
    std_path = tmp_path / "bad_std.pt"
    torch.save(drifted_std, std_path)
    with pytest.raises(ValueError, match="std"):
        factory.load_inference_checkpoint(std_path)

    last_path, best_path = _checkpoints(output_dir)
    assert last_path.exists()
    assert best_path.exists()


def test_load_inference_checkpoint_places_model_on_requested_map_location(
    tmp_path: Path,
):
    model = factory.build_model(SHORT_NAME, pretrained=False)
    metadata = factory.model_metadata(model)
    checkpoint_path = tmp_path / "model_inference.pt"
    torch.save({**metadata, "state_dict": model.state_dict()}, checkpoint_path)

    target_device = "mps" if torch.backends.mps.is_available() else "meta"
    loaded_model, _ = factory.load_inference_checkpoint(
        checkpoint_path, map_location=target_device
    )
    assert next(loaded_model.parameters()).device.type == target_device
    assert loaded_model.training is False
