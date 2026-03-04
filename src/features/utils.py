"""
Feature engineering utilities: date handling, cutoff logic.

KKBox stores dates as YYYYMMDD integers. We need to subtract days
for "30 days before expiration" logic without timezone issues.
"""

from datetime import datetime, timedelta
from typing import Union

import numpy as np
import pandas as pd


def yyyymmdd_to_date(value: Union[int, float]) -> datetime:
    """
    Convert YYYYMMDD int to datetime.date.

    Handles NaN and invalid values (returns NaT for invalid).
    """
    if pd.isna(value) or value <= 0 or value > 99991231:
        return pd.NaT
    val = int(value) # 20170228
    year = val // 10000 # 2017
    month = (val % 10000) // 100 # 02
    day = val % 100 # 28
    try:
        return datetime(year, month, day)
    except ValueError:
        return pd.NaT


def date_subtract_days(yyyymmdd: Union[int, float], days: int) -> int:
    """
    Subtract days from YYYYMMDD int, return YYYYMMDD int.

    Args:
        yyyymmdd: Date as integer (e.g. 20170228).
        days: Number of days to subtract.

    Returns:
        Result as YYYYMMDD int.
    """
    dt = yyyymmdd_to_date(yyyymmdd)
    if pd.isna(dt):
        return 0
    result = dt - timedelta(days=days)
    return result.year * 10000 + result.month * 100 + result.day


def date_diff_days(yyyymmdd_earlier: Union[int, float], yyyymmdd_later: Union[int, float]) -> int:
    """
    Compute days between two YYYYMMDD dates (later - earlier).

    Returns 0 if either is invalid.
    """
    d1 = yyyymmdd_to_date(yyyymmdd_earlier)
    d2 = yyyymmdd_to_date(yyyymmdd_later)
    if pd.isna(d1) or pd.isna(d2):
        return 0
    return (d2 - d1).days


def vectorized_date_subtract_days(series: pd.Series, days: int) -> pd.Series:
    """Vectorized: subtract days from each YYYYMMDD in series."""
    def _sub(x):
        if pd.isna(x) or x <= 0:
            return np.nan
        return date_subtract_days(int(x), days)
    return series.apply(_sub).astype("Int64")


def build_user_cutoffs(
    train: pd.DataFrame,
    transactions: pd.DataFrame,
    churn_horizon_days: int = 30,
) -> pd.DataFrame:
    """
    Build (msno, expiration_date, cutoff_date) for each user in train.

    expiration_date = max(membership_expire_date) from user's transactions.
    cutoff_date = expiration_date - churn_horizon_days (30 days before expiration).
    All features use only data with date <= cutoff_date.

    Args:
        train: DataFrame with msno (and optionally is_churn).
        transactions: DataFrame with msno, membership_expire_date.
        churn_horizon_days: Days before expiration for prediction (default 30).

    Returns:
        DataFrame with columns: msno, expiration_date, cutoff_date.
    """
    # Per user: max membership_expire_date
    expirations = (
        transactions.groupby("msno", as_index=False, observed=True)["membership_expire_date"]
        .max()
        .rename(columns={"membership_expire_date": "expiration_date"})
    )

    # Restrict to users in train
    users = train[["msno"]].drop_duplicates()
    cutoffs = users.merge(expirations, on="msno", how="left")

    # cutoff = expiration - 30 days
    cutoffs["cutoff_date"] = cutoffs["expiration_date"].apply(
        lambda x: date_subtract_days(x, churn_horizon_days) if pd.notna(x) else 0
    )

    return cutoffs[["msno", "expiration_date", "cutoff_date"]]
