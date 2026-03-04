"""Unit tests for model metrics and basic training utilities."""

import numpy as np

from src.models.metrics import classification_metrics, recall_at_top_k


def test_recall_at_top_k_basic() -> None:
    """Recall@TopK should capture correct fraction of positives."""
    y_true = np.array([1, 0, 1, 0, 1])
    y_score = np.array([0.9, 0.1, 0.8, 0.2, 0.7])

    # Top 40% (2 users) -> highest scores indices 0 and 2 (both churners)
    r_at_40 = recall_at_top_k(y_true, y_score, top_frac=0.4)
    assert r_at_40 == 2 / 3


def test_classification_metrics_shapes() -> None:
    """classification_metrics returns all expected keys."""
    y_true = np.array([0, 1, 0, 1])
    y_proba = np.array([0.1, 0.8, 0.3, 0.7])

    m = classification_metrics(y_true, y_proba, threshold=0.5, top_frac=0.5)
    for key in [
        "roc_auc",
        "log_loss",
        "precision",
        "recall",
        "f1",
        "recall_at_top_10pct",
    ]:
        assert key in m

