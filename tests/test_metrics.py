"""Offline behavioral tests for pure-NumPy classification metrics."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.training.metrics import (
    accuracy_score,
    compute_metrics,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def test_confusion_matrix_orientation_is_tn_fp_fn_tp():
    y_true = [0, 0, 1, 1]
    y_pred = [0, 0, 0, 1]
    matrix = confusion_matrix(y_true, y_pred)
    assert matrix.tolist() == [[2, 0], [1, 1]]


def test_known_binary_metrics_match_hand_computed_example():
    y_true = np.array([0, 0, 1, 1])
    scores = np.array([0.10, 0.40, 0.35, 0.80])

    metrics = compute_metrics(y_true, scores, threshold=0.5)

    assert math.isclose(metrics["accuracy"], 0.75)
    assert math.isclose(metrics["precision"], 1.0)
    assert math.isclose(metrics["recall"], 0.5)
    assert math.isclose(metrics["f1"], 2.0 / 3.0)
    # Positive ranks are 2 and 4 -> (6 - 3) / 4 = 0.75.
    assert math.isclose(metrics["roc_auc"], 0.75)
    assert metrics["confusion_matrix"] == [[2, 0], [1, 1]]


def test_roc_auc_is_tie_aware():
    # Both predictions are identical: a random ranking yields 0.5 exactly.
    assert math.isclose(roc_auc_score([0, 1], [0.5, 0.5]), 0.5)
    assert math.isclose(roc_auc_score([0, 0, 1, 1], [0.5] * 4), 0.5)

    # Negative/positive pairs: 1, 1, 0, 0.5 -> (2.5) / 4 = 0.625.
    y_true = [0, 0, 1, 1]
    scores = [0.1, 0.9, 0.8, 0.9]
    assert math.isclose(roc_auc_score(y_true, scores), 0.625)


def test_single_class_edge_cases_do_not_produce_nan_or_crash():
    assert math.isclose(roc_auc_score([0, 0, 0], [0.1, 0.2, 0.3]), 0.5)
    assert math.isclose(roc_auc_score([1, 1], [0.9, 0.1]), 0.5)

    metrics = compute_metrics([1, 1], [0.9, 0.1])
    assert not math.isnan(metrics["roc_auc"])
    assert metrics["roc_auc"] == 0.5


def test_zero_division_edges_are_zero_not_nan():
    # No positive predictions: precision is defined as 0.0 by convention.
    metrics = compute_metrics([0, 0, 1, 1], [0.1, 0.2, 0.3, 0.4])
    assert metrics["precision"] == 0.0
    assert metrics["recall"] == 0.0
    assert metrics["f1"] == 0.0
    assert not any(math.isnan(value) for value in metrics.values() if isinstance(value, float))


def test_accuracy_rejects_empty_inputs():
    with pytest.raises(ValueError):
        accuracy_score([], [])


def test_individual_score_helpers_match_compute_metrics():
    y_true = [0, 0, 1, 1]
    y_pred = [0, 0, 0, 1]
    metrics = compute_metrics(y_true, [0.1, 0.2, 0.3, 0.9], threshold=0.5)

    assert precision_score(y_true, y_pred) == pytest.approx(metrics["precision"])
    assert recall_score(y_true, y_pred) == pytest.approx(metrics["recall"])
    assert f1_score(y_true, y_pred) == pytest.approx(metrics["f1"])
