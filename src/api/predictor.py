"""API-facing predictor wrapper built on top of src.models.predictor."""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd

from src.api.dependencies import get_model_bundle
from src.models.predictor import ModelBundle, prepare_feature_frame


def predict_single(features: Dict[str, object]) -> float:
    """
    Predict churn probability for a single user given a feature mapping.

    Args:
        features: Dict mapping feature name -> value.

    Returns:
        Churn probability (float in [0, 1]).
    """
    model, bundle = get_model_bundle()

    df = pd.DataFrame([features])
    X = prepare_feature_frame(df, bundle)

    proba = model.predict_proba(X)[:, 1]
    return float(proba[0])


