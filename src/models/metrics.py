"""
Model evaluation metrics for churn prediction.

We track:
- ROC-AUC
- Log loss
- Precision, Recall, F1 (at default 0.5 threshold)
- Recall@TopK (e.g. top 10% highest-risk users)
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
from sklearn.metrics import (
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)


def recall_at_top_k(
    y_true: np.ndarray,
    y_score: np.ndarray,
    top_frac: float = 0.1,
) -> float:
    """
    Compute Recall@TopK, where K is a fraction of the population.

    This answers: "If we can only target top K% of users by risk,
    what fraction of actual churners do we capture?"
    """
    if y_true.size == 0:
        return 0.0

    top_frac = float(top_frac)
    if not 0 < top_frac <= 1:
        raise ValueError("top_frac must be in (0, 1].")

    n = y_score.shape[0]
    k = max(1, int(n * top_frac))

    order = np.argsort(-y_score)  # descending
    top_idx = order[:k]

    y_true = y_true.astype(int)
    positives = (y_true == 1).sum()
    if positives == 0:
        return 0.0

    captured = (y_true[top_idx] == 1).sum()
    return float(captured / positives)


def classification_metrics(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    threshold: float = 0.5,
    top_frac: float = 0.1,
) -> Dict[str, float]:
    """
    Compute core classification metrics for churn prediction.

    Args:
        y_true: Ground truth labels (0/1).
        y_proba: Predicted churn probabilities for class 1.
        threshold: Decision threshold for precision/recall/F1.
        top_frac: Fraction for Recall@TopK.

    Returns:
        Dict of metric_name -> value.
    """
    y_true = y_true.astype(int)
    y_proba = y_proba.astype(float)
    y_pred = (y_proba >= threshold).astype(int)

    metrics = {
        "roc_auc": roc_auc_score(y_true, y_proba) if len(np.unique(y_true)) > 1 else 0.0,
        "log_loss": log_loss(y_true, y_proba, labels=[0, 1]),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "recall_at_top_10pct": recall_at_top_k(y_true, y_proba, top_frac=top_frac),
    }
    return metrics

