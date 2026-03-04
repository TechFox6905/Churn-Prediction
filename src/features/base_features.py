"""
Base (user) features from members data.

Features: registration_duration_days, city, age_bucket, gender, registered_via.
All derived from static member attributes; no temporal cutoff needed.
"""

import logging
from typing import Optional

import numpy as np
import pandas as pd

from src.features.utils import build_user_cutoffs, date_diff_days

logger = logging.getLogger(__name__)


def _clip_age(bd: pd.Series) -> pd.Series:
    """
    Clip age (bd) to plausible range. KKBox has outliers (-7168 to 2016).
    """
    return bd.clip(lower=0, upper=100)


def _age_bucket(age: pd.Series) -> pd.Series:
    """
    Bucket age into bands. Helps model generalize; reduces noise from outliers.
    """
    bins = [0, 18, 25, 35, 45, 55, 65, 100]
    labels = ["0-17", "18-24", "25-34", "35-44", "45-54", "55-64", "65+"]
    return pd.cut(age, bins=bins, labels=labels, include_lowest=True).astype(str)


def build_base_features(
    train: pd.DataFrame,
    members: pd.DataFrame,
    transactions: pd.DataFrame,
    churn_horizon_days: int = 30,
) -> pd.DataFrame:
    """
    Build user-level features from members + cutoff logic.

    Features:
        - registration_duration_days: Days from registration to expiration (engagement proxy)
        - city: User's city (categorical)
        - age_bucket: Binned age (handles outliers)
        - gender: User gender (categorical)
        - registered_via: Registration channel (categorical)

    Args:
        train: DataFrame with msno.
        members: DataFrame with msno, city, bd, gender, registered_via, registration_init_time.
        transactions: Used to compute expiration for cutoff.
        churn_horizon_days: Days before expiration (for registration_duration calc).

    Returns:
        DataFrame with msno and feature columns. One row per user in train.
    """
    cutoffs = build_user_cutoffs(train, transactions, churn_horizon_days)

    # Merge members
    base = cutoffs.merge(members, on="msno", how="left")

    # registration_duration_days: expiration - registration_init_time
    # Indicates tenure; longer tenure may correlate with lower churn
    base["registration_duration_days"] = base.apply(
        lambda r: date_diff_days(r["registration_init_time"], r["expiration_date"]),
        axis=1,
    )

    # Age: clip and bucket
    age_clipped = _clip_age(base["bd"].fillna(0).astype(float))
    base["age_bucket"] = _age_bucket(age_clipped)

    # Select and order output columns
    feature_cols = [
        "msno",
        "registration_duration_days",
        "city",
        "age_bucket",
        "gender",
        "registered_via",
    ]

    out = base[feature_cols].copy()
    # Convert categoricals to string first (avoids "new category" error on fillna)
    out["city"] = out["city"].astype(str)
    out["gender"] = out["gender"].astype(str).replace("nan", "unknown")
    out["registered_via"] = out["registered_via"].astype(str)

    logger.info("Built base features: shape=%s", out.shape)
    return out
