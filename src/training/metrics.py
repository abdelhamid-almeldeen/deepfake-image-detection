"""Deterministic binary classification metrics in pure NumPy.

Keeping these metrics dependency-free means the local MacBook M2 test/run
environment does not need ``scikit-learn`` (which stays Colab-only for Phase 3
reporting extras). Positive class is canonical ``fake: 1``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

CLASS_NAMES = ("real", "fake")


def _as_binary_targets(y_true: Sequence[float] | np.ndarray) -> np.ndarray:
    targets = np.asarray(y_true, dtype=np.int64).reshape(-1)
    if targets.size == 0:
        raise ValueError("y_true must contain at least one sample.")
    if not np.isin(targets, (0, 1)).all():
        raise ValueError("y_true must contain only binary labels 0 and 1.")
    return targets


def _as_scores(y_score: Sequence[float] | np.ndarray) -> np.ndarray:
    scores = np.asarray(y_score, dtype=np.float64).reshape(-1)
    if scores.size == 0:
        raise ValueError("y_score must contain at least one sample.")
    if not np.isfinite(scores).all():
        raise ValueError("y_score must contain only finite values.")
    return scores


def _validate_pair(y_true, y_score) -> tuple[np.ndarray, np.ndarray]:
    targets = _as_binary_targets(y_true)
    scores = _as_scores(y_score)
    if targets.shape != scores.shape:
        raise ValueError(
            f"y_true and y_score must have the same length; got {targets.size} and {scores.size}."
        )
    return targets, scores


def confusion_matrix(
    y_true: Sequence[float] | np.ndarray,
    y_pred: Sequence[float] | np.ndarray,
) -> np.ndarray:
    """Return ``[[tn, fp], [fn, tp]]`` as an ``int64`` NumPy array."""

    targets = _as_binary_targets(y_true)
    predictions = _as_binary_targets(y_pred)
    if targets.shape != predictions.shape:
        raise ValueError(
            f"y_true and y_pred must have the same length; got {targets.size} and "
            f"{predictions.size}."
        )

    matrix = np.zeros((2, 2), dtype=np.int64)
    for truth, prediction in zip(targets, predictions):
        matrix[int(truth), int(prediction)] += 1
    return matrix


def accuracy_score(
    y_true: Sequence[float] | np.ndarray,
    y_pred: Sequence[float] | np.ndarray,
) -> float:
    matrix = confusion_matrix(y_true, y_pred)
    return float(np.trace(matrix) / matrix.sum())


def precision_score(
    y_true: Sequence[float] | np.ndarray,
    y_pred: Sequence[float] | np.ndarray,
) -> float:
    matrix = confusion_matrix(y_true, y_pred)
    true_positive, false_positive = int(matrix[1, 1]), int(matrix[0, 1])
    denominator = true_positive + false_positive
    return float(true_positive / denominator) if denominator else 0.0


def recall_score(
    y_true: Sequence[float] | np.ndarray,
    y_pred: Sequence[float] | np.ndarray,
) -> float:
    matrix = confusion_matrix(y_true, y_pred)
    true_positive, false_negative = int(matrix[1, 1]), int(matrix[1, 0])
    denominator = true_positive + false_negative
    return float(true_positive / denominator) if denominator else 0.0


def f1_score(
    y_true: Sequence[float] | np.ndarray,
    y_pred: Sequence[float] | np.ndarray,
) -> float:
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    return float(2.0 * precision * recall / (precision + recall)) if precision + recall else 0.0


def roc_auc_score(
    y_true: Sequence[float] | np.ndarray,
    y_score: Sequence[float] | np.ndarray,
) -> float:
    """Exact, tie-aware ROC-AUC via average ranks (Mann-Whitney U).

    A single-class vector has no defined AUC; ``0.5`` is returned rather than
    ``nan`` so smoke tests and degenerate validation batches stay well-defined.
    """

    targets, scores = _validate_pair(y_true, y_score)
    positives = int(targets.sum())
    negatives = int(targets.size - positives)
    if positives == 0 or negatives == 0:
        return 0.5

    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    ranks = np.empty(scores.size, dtype=np.float64)

    index = 0
    while index < scores.size:
        end = index + 1
        while end < scores.size and sorted_scores[end] == sorted_scores[index]:
            end += 1
        # Average of the 1-based ranks index+1 .. end.
        average_rank = 0.5 * (index + 1 + end)
        ranks[order[index:end]] = average_rank
        index = end

    positive_rank_sum = float(ranks[targets == 1].sum())
    auc = (positive_rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives)
    return float(auc)


def compute_metrics(
    y_true: Sequence[float] | np.ndarray,
    y_score: Sequence[float] | np.ndarray,
    *,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute accuracy, precision, recall, F1, ROC-AUC, and confusion matrix."""

    targets, scores = _validate_pair(y_true, y_score)
    predictions = (scores >= float(threshold)).astype(np.int64)
    matrix = confusion_matrix(targets, predictions)

    true_negative, false_positive = int(matrix[0, 0]), int(matrix[0, 1])
    false_negative, true_positive = int(matrix[1, 0]), int(matrix[1, 1])
    total = true_negative + false_positive + false_negative + true_positive

    precision_denominator = true_positive + false_positive
    recall_denominator = true_positive + false_negative
    precision = true_positive / precision_denominator if precision_denominator else 0.0
    recall = true_positive / recall_denominator if recall_denominator else 0.0
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if precision + recall > 0.0
        else 0.0
    )

    return {
        "accuracy": float((true_positive + true_negative) / total),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "roc_auc": roc_auc_score(targets, scores),
        "confusion_matrix": [
            [true_negative, false_positive],
            [false_negative, true_positive],
        ],
        "threshold": float(threshold),
        "support": total,
    }
