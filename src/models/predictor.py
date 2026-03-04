"""
Model packaging and prediction utilities (Phase 7).

Defines a small interface to:
- Load the trained LightGBM model and feature schema.
- Score a features DataFrame and return churn probabilities.

This module does NOT rebuild features from raw KKBox tables; it assumes
you have already run the same feature pipeline used for training.
"""

from __future__ import annotations

import logging
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd

from src.features.schema import CATEGORICAL_FEATURES, FEATURE_COLUMNS, NUMERIC_FEATURES
from src.utils.config import get_project_root, load_yaml, resolve_path

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ModelBundle:
    """Packaged model and feature schema for inference."""

    model_path: Path
    feature_columns: list[str]
    numeric_features: list[str]
    categorical_features: list[str]
    config_version: str


def get_artifacts_root() -> Path:
    """Return the directory where model artifacts are stored."""
    root = get_project_root()
    cfg = load_yaml(root / "configs" / "config.yaml")
    return resolve_path(root, cfg["mlflow"]["artifact_path"])


def load_lightgbm_bundle(config_version: str | None = None) -> tuple[object, ModelBundle]:
    """
    Load the packaged LightGBM model and its metadata.

    Args:
        config_version: Optional version tag; currently unused but reserved
            for future model versioning.

    Returns:
        (model, ModelBundle)
    """
    artifacts_root = get_artifacts_root()
    model_path = artifacts_root / "lightgbm_model.pkl"
    if not model_path.exists():
        raise FileNotFoundError(f"LightGBM model not found at {model_path}")

    with open(model_path, "rb") as f:
        model = pickle.load(f)

    bundle = ModelBundle(
        model_path=model_path,
        feature_columns=list(FEATURE_COLUMNS),
        numeric_features=list(NUMERIC_FEATURES),
        categorical_features=list(CATEGORICAL_FEATURES),
        config_version=config_version or "v1",
    )
    logger.info("Loaded LightGBM model bundle from %s", model_path)
    return model, bundle


def prepare_feature_frame(
    df_features: pd.DataFrame,
    bundle: Optional[ModelBundle] = None,
) -> pd.DataFrame:
    """
    Ensure feature DataFrame is aligned with training schema.

    - Reorders columns to FEATURE_COLUMNS.
    - Adds any missing columns with sensible defaults (0 or 'unknown').

    Args:
        df_features: DataFrame containing at least the feature columns.
        bundle: Optional ModelBundle; if not provided, default schema is used.

    Returns:
        DataFrame ready for model.predict_proba.
    """
    bundle = bundle or ModelBundle(
        model_path=Path(""),
        feature_columns=list(FEATURE_COLUMNS),
        numeric_features=list(NUMERIC_FEATURES),
        categorical_features=list(CATEGORICAL_FEATURES),
        config_version="v1",
    )

    df = df_features.copy()

    # Add any missing numeric features as 0
    for col in bundle.numeric_features:
        if col not in df.columns:
            df[col] = 0.0

    # Add any missing categoricals as 'unknown'
    for col in bundle.categorical_features:
        if col not in df.columns:
            df[col] = "unknown"

    # Ensure correct dtypes for categoricals
    for col in bundle.categorical_features:
        df[col] = df[col].astype("category")

    # Reorder columns
    df = df[bundle.feature_columns]
    return df


def predict_proba_from_features(
    df_features: pd.DataFrame,
    *,
    bundle: Optional[ModelBundle] = None,
) -> np.ndarray:
    """
    Score a features DataFrame and return churn probabilities.

    Args:
        df_features: DataFrame with feature columns and optionally extra columns.
        bundle: Optional pre-loaded ModelBundle to avoid repeated disk IO.

    Returns:
        Numpy array of churn probabilities (for class 1).
    """
    if bundle is None:
        model, bundle = load_lightgbm_bundle()
    else:
        # If caller passed a bundle but not the model, we still need to load it
        model, _ = load_lightgbm_bundle(config_version=bundle.config_version)

    X = prepare_feature_frame(df_features, bundle)
    proba = model.predict_proba(X)[:, 1]
    return proba

