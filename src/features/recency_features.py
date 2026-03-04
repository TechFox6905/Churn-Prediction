"""
Recency features: days since last activity.

Measures engagement recency as of cutoff_date.
"""

import logging

import pandas as pd

from src.features.utils import build_user_cutoffs, date_diff_days

logger = logging.getLogger(__name__)


def build_recency_features(
    train: pd.DataFrame,
    user_logs: pd.DataFrame,
    transactions: pd.DataFrame,
    churn_horizon_days: int = 30,
) -> pd.DataFrame:
    """
    Build recency features (days since last activity).

    Features:
        - days_since_last_login: Days from last user_logs date to cutoff
        - days_since_last_transaction: (Already in transaction features; can dedupe)
    We focus on days_since_last_login here; transaction recency is in transaction_features.

    Args:
        train: DataFrame with msno.
        user_logs: Listening logs.
        transactions: For cutoff.
        churn_horizon_days: Cutoff = expiration - this.

    Returns:
        DataFrame with msno and recency columns.
    """
    cutoffs = build_user_cutoffs(train, transactions, churn_horizon_days)

    # Last login date per user (only before cutoff)
    logs = user_logs.merge(
        cutoffs[["msno", "cutoff_date"]],
        on="msno",
        how="inner",
    )
    logs = logs[logs["date"] <= logs["cutoff_date"]]
    last_login = logs.groupby("msno")["date"].max().reset_index()
    last_login = last_login.rename(columns={"date": "last_login_date"})

    rec = cutoffs[["msno", "cutoff_date"]].merge(
        last_login, on="msno", how="left"
    )
    rec["days_since_last_login"] = rec.apply(
        lambda r: date_diff_days(r["last_login_date"], r["cutoff_date"])
        if pd.notna(r["last_login_date"])
        else 9999,
        axis=1,
    )

    out = rec[["msno", "days_since_last_login"]].copy()

    # All train users
    all_users = cutoffs[["msno"]]
    out = all_users.merge(out, on="msno", how="left")
    out["days_since_last_login"] = out["days_since_last_login"].fillna(9999)

    logger.info("Built recency features: shape=%s", out.shape)
    return out
