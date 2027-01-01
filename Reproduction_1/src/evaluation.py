"""
Evaluation metrics matching Section 5.6 (Equations 6-11) and Algorithm 2 Step 7
of Malik & Jothimani (2024).
"""

from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np
from sklearn.metrics import cohen_kappa_score, confusion_matrix

# Exact metric weights from Algorithm 2 Step 7 (p. 8764):
# [Precision, Recall, Accuracy, F1_score, Kappa]
CWFVC_METRIC_WEIGHTS: List[float] = [0.6, 0.1, 0.1, 0.1, 0.1]  # type: ignore[name-defined]


def compute_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    weights: Sequence[float] = (0.6, 0.1, 0.1, 0.1, 0.1),
) -> Dict[str, float]:
    """
    Compute binary classification metrics matching Section 5.6 (Eq. 6-11).

    Positive class = 1 (Passed), Negative class = 0 (Failed).
    """
    y_true_arr = np.asarray(y_true, dtype=int)
    y_pred_arr = np.asarray(y_pred, dtype=int)

    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    total = tn + fp + fn + tp

    accuracy = (tp + tn) / total if total > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0  # Sensitivity / TPR
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0  # TNR
    f1 = (2.0 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    error_rate = (fp + fn) / total if total > 0 else 0.0
    kappa = float(cohen_kappa_score(y_true_arr, y_pred_arr)) if len(np.unique(y_true_arr)) > 1 else 0.0

    # Algorithm 2 Step 7 modified confidence measure:
    w = np.asarray(weights, dtype=float)
    w_sum = float(np.sum(w))
    conf_measure = (
        w[0] * precision + w[1] * recall + w[2] * accuracy + w[3] * f1 + w[4] * kappa
    ) / w_sum

    return {
        "TP": int(tp),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "Accuracy": float(accuracy),
        "Precision": float(precision),
        "Recall": float(recall),
        "Specificity": float(specificity),
        "F1": float(f1),
        "Error_Rate": float(error_rate),
        "Kappa": float(kappa),
        "Confidence_Measure": float(conf_measure),
    }


def compute_confidence_measure(
    precision: float,
    recall: float,
    accuracy: float,
    f1: float,
    kappa: float,
    weights: Sequence[float] = (0.6, 0.1, 0.1, 0.1, 0.1),
) -> float:
    """Algorithm 2 Step 7 confidence measure (p. 8764, 8766)."""
    w = np.asarray(weights, dtype=float)
    return float(
        (w[0] * precision + w[1] * recall + w[2] * accuracy + w[3] * f1 + w[4] * kappa)
        / np.sum(w)
    )
