"""
Behavior features from user_logs (listening activity).

Uses only logs in [cutoff_date - 30, cutoff_date] to simulate
"last 30 days before prediction" without leakage.
"""

import logging

import pandas as pd

from src.features.utils import build_user_cutoffs, date_subtract_days

logger = logging.getLogger(__name__)


def build_behavior_features(
    train: pd.DataFrame,
    user_logs: pd.DataFrame,
    transactions: pd.DataFrame,
    churn_horizon_days: int = 30,
    behavior_window_days: int = 30,
) -> pd.DataFrame:
    """
    Build listening behavior features from user_logs.

    Window: [cutoff_date - behavior_window_days, cutoff_date].
    Features:
        - total_songs_played: Sum of num_25 + num_50 + num_75 + num_985 + num_100
        - active_days: Distinct days with activity
        - avg_listening_secs: Mean total_secs per active day
        - total_listening_secs: Sum total_secs
        - trend_ratio: (activity last 7 days) / (activity last 30 days); engagement trend

    Args:
        train: DataFrame with msno.
        user_logs: Listening logs (msno, date, num_*, total_secs).
        transactions: For cutoff computation.
        churn_horizon_days: Cutoff = expiration - this.
        behavior_window_days: Look back window (default 30).

    Returns:
        DataFrame with msno and behavior feature columns.
    """
    cutoffs = build_user_cutoffs(train, transactions, churn_horizon_days)

    # Compute window boundaries per user
    cutoffs = cutoffs.copy()
    cutoffs["window_start"] = cutoffs["cutoff_date"].apply(
        lambda x: date_subtract_days(x, behavior_window_days)
    )
    cutoffs["trend_window_start"] = cutoffs["cutoff_date"].apply(
        lambda x: date_subtract_days(x, 7)
    )

    # Filter logs within [window_start, cutoff_date] per user
    logs = user_logs.merge(
        cutoffs[["msno", "cutoff_date", "window_start"]],
        on="msno",
        how="inner",
    )
    logs = logs[
        (logs["date"] >= logs["window_start"]) & (logs["date"] <= logs["cutoff_date"])
    ].copy()

    # Total songs = sum of completion buckets (proxy for engagement)
    logs["songs_played"] = (
        logs["num_25"] + logs["num_50"] + logs["num_75"]
        + logs["num_985"] + logs["num_100"]
    )

    agg_30 = logs.groupby("msno").agg(
        total_songs_played=("songs_played", "sum"),
        active_days=("date", "nunique"),
        total_listening_secs=("total_secs", "sum"),
    ).reset_index()
    agg_30["avg_listening_secs"] = agg_30["total_listening_secs"] / agg_30["active_days"].clip(lower=1)

    # Trend: last 7 days vs last 30 days (logs already has cutoff_date)
    logs_trend = logs.merge(
        cutoffs[["msno", "trend_window_start"]],
        on="msno",
        how="inner",
    )
    logs_7 = logs_trend[
        (logs_trend["date"] >= logs_trend["trend_window_start"])
        & (logs_trend["date"] <= logs_trend["cutoff_date"])
    ]
    agg_7 = logs_7.groupby("msno")["songs_played"].sum().reset_index()
    agg_7 = agg_7.rename(columns={"songs_played": "songs_last_7"})

    merged = agg_30.merge(agg_7, on="msno", how="left")
    merged["songs_last_7"] = merged["songs_last_7"].fillna(0)
    merged["trend_ratio"] = (
        merged["songs_last_7"] / merged["total_songs_played"].clip(lower=1)
    )

    out = merged[
        [
            "msno",
            "total_songs_played",
            "active_days",
            "avg_listening_secs",
            "total_listening_secs",
            "trend_ratio",
        ]
    ].copy()

    # Include all train users
    all_users = cutoffs[["msno"]].drop_duplicates()
    out = all_users.merge(out, on="msno", how="left")
    out = out.fillna(
        {
            "total_songs_played": 0,
            "active_days": 0,
            "avg_listening_secs": 0,
            "total_listening_secs": 0,
            "trend_ratio": 0,
        }
    )

    logger.info("Built behavior features: shape=%s", out.shape)
    return out
