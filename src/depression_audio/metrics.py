from __future__ import annotations

from collections import defaultdict

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def binary_metrics(y_true: list[int], y_prob: list[float], threshold: float = 0.5) -> dict:
    y_pred = [1 if prob >= threshold else 0 for prob in y_prob]
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = matrix.ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    recall = recall_score(y_true, y_pred, zero_division=0)
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall,
        "specificity": specificity,
        "balanced_accuracy": (recall + specificity) / 2.0,
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "confusion_matrix": matrix.tolist(),
    }
    try:
        metrics["auc"] = roc_auc_score(y_true, y_prob)
    except ValueError:
        metrics["auc"] = float("nan")
    try:
        metrics["pr_auc"] = average_precision_score(y_true, y_prob)
    except ValueError:
        metrics["pr_auc"] = float("nan")
    return metrics


def find_best_threshold(
    y_true: list[int],
    y_prob: list[float],
    min_threshold: float = 0.2,
    max_threshold: float = 0.8,
    steps: int = 61,
    min_recall: float = 0.0,
) -> tuple[float, dict]:
    thresholds = np.linspace(min_threshold, max_threshold, steps)
    scored: list[tuple[float, dict]] = []
    for threshold in thresholds:
        metrics = binary_metrics(y_true, y_prob, threshold=float(threshold))
        scored.append((float(threshold), metrics))

    candidates = [(threshold, metrics) for threshold, metrics in scored if metrics["recall"] >= min_recall]
    if candidates:
        return max(
            candidates,
            key=lambda item: (
                item[1]["f1"],
                item[1]["recall"],
                item[1]["precision"],
            ),
        )

    return max(
        scored,
        key=lambda item: (
            item[1]["recall"],
            item[1]["f1"],
            item[1]["precision"],
        ),
    )


def aggregate_probabilities(
    values: list[float],
    method: str = "mean",
    top_k_fraction: float = 0.25,
) -> float:
    array = np.asarray(values, dtype=np.float32)
    if array.size == 0:
        return 0.0

    method = method.lower()
    if method == "mean":
        return float(np.mean(array))
    if method == "median":
        return float(np.median(array))
    if method == "max":
        return float(np.max(array))
    if method == "top_k_mean":
        k = max(1, int(np.ceil(array.size * top_k_fraction)))
        return float(np.mean(np.sort(array)[-k:]))
    raise ValueError(f"Unsupported aggregation method: {method}")


def subject_level_predictions(
    subject_ids: list[str],
    labels: list[int],
    probs: list[float],
    method: str = "mean",
    top_k_fraction: float = 0.25,
) -> tuple[list[int], list[float]]:
    grouped: dict[str, list[float]] = defaultdict(list)
    label_by_subject: dict[str, int] = {}
    for subject_id, label, prob in zip(subject_ids, labels, probs):
        grouped[str(subject_id)].append(float(prob))
        label_by_subject[str(subject_id)] = int(label)

    y_true: list[int] = []
    y_prob: list[float] = []
    for subject_id in sorted(grouped):
        y_true.append(label_by_subject[subject_id])
        y_prob.append(
            aggregate_probabilities(
                grouped[subject_id],
                method=method,
                top_k_fraction=top_k_fraction,
            )
        )
    return y_true, y_prob
