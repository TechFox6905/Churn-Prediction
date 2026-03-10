"""
Training pipeline for baseline (logistic regression) and main (LightGBM) models.

Uses:
- features.parquet               (from feature pipeline)
- data/processed/splits/*_ids.parquet (from time split)
"""

from __future__ import annotations

import logging
import pickle
from pathlib import Path
from typing import Dict, Tuple

import lightgbm as lgb
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.features.schema import CATEGORICAL_FEATURES, FEATURE_COLUMNS, NUMERIC_FEATURES
from src.models.metrics import classification_metrics
from src.utils.config import get_project_root, load_yaml, resolve_path


logger = logging.getLogger(__name__)


def _load_config() -> Tuple[dict, dict]:
    """Load main and model parameter configs."""
    root = get_project_root()
    cfg = load_yaml(root / "configs" / "config.yaml")
    params = load_yaml(root / "configs" / "model_params.yaml")
    return cfg, params


def _load_features_and_splits(
    processed_path: Path,
) -> Tuple[pd.DataFrame, Dict[str, pd.DataFrame]]:
    """Load feature table and split ID tables."""
    features = pd.read_parquet(processed_path / "features.parquet")
    splits_dir = processed_path / "splits"
    splits = {
        "train": pd.read_parquet(splits_dir / "train_ids.parquet"),
        "val": pd.read_parquet(splits_dir / "val_ids.parquet"),
        "test": pd.read_parquet(splits_dir / "test_ids.parquet"),
    }
    return features, splits


def _build_split_matrices(
    features: pd.DataFrame,
    splits: Dict[str, pd.DataFrame],
) -> Dict[str, Dict[str, np.ndarray]]:
    """Prepare X/y for each split keyed by {'train','val','test'}."""
    result: Dict[str, Dict[str, np.ndarray]] = {}

    # Ensure consistent column order
    feature_cols = FEATURE_COLUMNS

    for name, ids in splits.items():
        df = ids.merge(features, on=["msno", "expiration_date"], how="inner")
        if "is_churn" not in df.columns:
            raise ValueError("Features must contain 'is_churn' label for training.")

        X = df[feature_cols].copy()
        # Cast categoricals to string; LightGBM can handle them as category later if desired
        for c in CATEGORICAL_FEATURES:
            if c in X.columns:
                X[c] = X[c].astype("category")

        y = df["is_churn"].astype(int).to_numpy()
        result[name] = {"X": X, "y": y}

        logger.info("Split %s: X=%s, positives=%d", name, X.shape, int(y.sum()))

    return result


def _class_weights(y: np.ndarray) -> float:
    """Compute LightGBM scale_pos_weight to handle imbalance."""
    pos = (y == 1).sum()
    neg = (y == 0).sum()
    # If either class is missing, fall back to no re-weighting.
    if pos == 0 or neg == 0:
        return 1.0
    return float(neg / pos)


def train_logistic(
    train_data: Dict[str, np.ndarray],
    val_data: Dict[str, np.ndarray],
    params: dict,
) -> Tuple[LogisticRegression | None, Dict[str, float]]:
    """Train baseline logistic regression and return model + val metrics.

    Note: baseline uses only numeric features (no one-hot for categoricals),
    to keep it simple and fast.
    """
    from src.features.schema import NUMERIC_FEATURES

    X_train_full, y_train = train_data["X"], train_data["y"]
    X_val_full, y_val = val_data["X"], val_data["y"]

    X_train = X_train_full[NUMERIC_FEATURES].to_numpy()
    X_val = X_val_full[NUMERIC_FEATURES].to_numpy()

    # If train split is empty or single-class, skip baseline gracefully
    if X_train.shape[0] == 0 or len(np.unique(y_train)) < 2:
        logger.warning(
            "Skipping logistic baseline: train split has %d samples and %d unique labels",
            X_train.shape[0],
            len(np.unique(y_train)),
        )
        return None, {}

    lr_cfg = params.get("logistic_regression", {})
    model = LogisticRegression(
        C=lr_cfg.get("C", 1.0),
        max_iter=lr_cfg.get("max_iter", 1000),
        random_state=lr_cfg.get("random_state", 42),
        solver=lr_cfg.get("solver", "lbfgs"),
        class_weight="balanced",
    )
    model.fit(X_train, y_train)
    val_proba = model.predict_proba(X_val)[:, 1]
    metrics = classification_metrics(y_val, val_proba)
    logger.info("Logistic regression val metrics: %s", metrics)
    return model, metrics


def train_lightgbm(
    train_data: Dict[str, np.ndarray],
    val_data: Dict[str, np.ndarray],
    params: dict,
) -> Tuple[lgb.LGBMClassifier, Dict[str, float]]:
    """Train main LightGBM model and return model + val metrics."""
    X_train, y_train = train_data["X"], train_data["y"]
    X_val, y_val = val_data["X"], val_data["y"]

    lgb_cfg = params.get("lightgbm", {}).copy()
    early_stopping_rounds = lgb_cfg.pop("early_stopping_rounds", 50)
    lgb_cfg.setdefault("objective", "binary")
    lgb_cfg.setdefault("metric", "auc")
    scale_pos_weight = _class_weights(y_train)
    lgb_cfg["scale_pos_weight"] = scale_pos_weight

    model = lgb.LGBMClassifier(**lgb_cfg)

    # If train or val is single-class, skip eval_set to avoid label-encoder issues
    if len(np.unique(y_train)) < 2 or len(np.unique(y_val)) < 2:
        logger.warning(
            "LightGBM: skipping early stopping eval_set because train/val "
            "has <2 unique labels (train=%d, val=%d)",
            len(np.unique(y_train)),
            len(np.unique(y_val)),
        )
        model.fit(X_train, y_train)
        val_proba = model.predict_proba(X_val)[:, 1]
    else:
        model.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            eval_metric="auc",
            callbacks=[lgb.early_stopping(early_stopping_rounds, verbose=False)],
        )
        val_proba = model.predict_proba(X_val)[:, 1]

    metrics = classification_metrics(y_val, val_proba)
    logger.info("LightGBM val metrics: %s", metrics)

    # temp
    print("\n===== CLASS IMBALANCE =====")
    print("Positive samples:", y_train.sum())
    print("Negative samples:", len(y_train) - y_train.sum())
    print("scale_pos_weight:", scale_pos_weight)
    print("===========================\n")

    print("\n===== PREDICTION DISTRIBUTION =====")
    print("Mean probability:", val_proba.mean())
    print("Min probability:", val_proba.min())
    print("Max probability:", val_proba.max())
    print("===================================\n")

    from sklearn.metrics import confusion_matrix

    val_pred = (val_proba > 0.5).astype(int)

    print("\n===== CONFUSION MATRIX =====")
    print(confusion_matrix(y_val, val_pred))
    print("============================\n")

    return model, metrics


def train_models() -> Dict[str, Dict[str, float]]:
    """
    High-level training entry point for Phase 5.

    Trains:
        - Logistic regression baseline
        - LightGBM main model

    Returns:
        Dict with keys 'logistic' and 'lightgbm', each mapping to val metrics.
    """
    cfg, params = _load_config()
    root = get_project_root()
    processed = resolve_path(root, cfg["data"]["processed_path"])

    features, splits = _load_features_and_splits(processed)
    matrices = _build_split_matrices(features, splits)

    # Handle edge case: no users in train split for current time config
    if matrices["train"]["X"].shape[0] == 0:
        logger.warning(
            "Train split is empty for current split config; "
            "falling back to use val as train and test as val."
        )
        matrices["train"] = matrices["val"]
        matrices["val"] = matrices["test"]

    artifacts_root = resolve_path(root, cfg["mlflow"]["artifact_path"])
    artifacts_root.mkdir(parents=True, exist_ok=True)

    # ---- MLflow setup ----
    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    mlflow.set_experiment(cfg["mlflow"]["experiment_name"])

    with mlflow.start_run(run_name=cfg["model"]["type"]):
        # Log high-level config
        mlflow.log_params(
            {
                "model_type": cfg["model"]["type"],
                "train_size": int(matrices["train"]["X"].shape[0]),
                "val_size": int(matrices["val"]["X"].shape[0]),
                "test_size": int(matrices["test"]["X"].shape[0]),
            }
        )

        # Baseline
        lr_model, lr_val_metrics = train_logistic(
            matrices["train"], matrices["val"], params
        )
        if lr_model is not None:
            with open(artifacts_root / "baseline_logistic.pkl", "wb") as f:
                pickle.dump(lr_model, f)
            mlflow.sklearn.log_model(lr_model, artifact_path="baseline_logistic")
            mlflow.log_metrics({f"lr_val_{k}": v for k, v in lr_val_metrics.items()})

        # Main model
        lgb_model, lgb_val_metrics = train_lightgbm(
            matrices["train"], matrices["val"], params
        )
        with open(artifacts_root / "lightgbm_model.pkl", "wb") as f:
            pickle.dump(lgb_model, f)
        mlflow.sklearn.log_model(lgb_model, artifact_path="lightgbm_model")
        mlflow.log_metrics({f"lgb_val_{k}": v for k, v in lgb_val_metrics.items()})

        # Evaluate LightGBM on test for reference
        X_test, y_test = matrices["test"]["X"], matrices["test"]["y"]
        test_proba = lgb_model.predict_proba(X_test)[:, 1]
        test_metrics = classification_metrics(y_test, test_proba)
        logger.info("LightGBM test metrics: %s", test_metrics)
        mlflow.log_metrics({f"lgb_test_{k}": v for k, v in test_metrics.items()})

        # Feature importance artifact
        try:
            importances = lgb_model.feature_importances_
            fi = pd.DataFrame(
                {"feature": FEATURE_COLUMNS, "importance": importances}
            ).sort_values("importance", ascending=False)
            fi_path = artifacts_root / "lightgbm_feature_importance.csv"
            fi.to_csv(fi_path, index=False)
            mlflow.log_artifact(str(fi_path), artifact_path="analysis")
        except Exception as exc:  # pragma: no cover - best-effort logging
            logger.warning("Failed to log feature importance: %s", exc)

    # temp
    matrices = _build_split_matrices(features, splits)

    print("\n===== CHURN DISTRIBUTION =====")
    print("Train churn rate:", matrices["train"]["y"].mean())
    print("Validation churn rate:", matrices["val"]["y"].mean())
    print("Test churn rate:", matrices["test"]["y"].mean())
    print("==============================\n")



    return {
        "logistic_val": lr_val_metrics,
        "lightgbm_val": lgb_val_metrics,
        "lightgbm_test": test_metrics,
    }


