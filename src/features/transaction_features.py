"""
Transaction-based features.

All aggregates use only transactions with transaction_date <= cutoff_date
to prevent leakage (30 days before expiration).
"""

import logging

import pandas as pd

from src.features.utils import build_user_cutoffs

logger = logging.getLogger(__name__)


def build_transaction_features(
    train: pd.DataFrame,
    transactions: pd.DataFrame,
    churn_horizon_days: int = 30,
) -> pd.DataFrame:
    """
    Build transaction aggregates per user (before cutoff).

    Features:
        - total_renewals: Count of transactions with is_cancel=0 (renewal intent)
        - total_cancellations: Count with is_cancel=1 (cancel behavior)
        - avg_payment_plan_days: Avg subscription length
        - last_payment_plan_days: Plan length of most recent transaction
        - days_since_last_transaction: Recency of last payment
        - total_transactions: Total transaction count
        - avg_amount_paid: Average payment amount

    Args:
        train: DataFrame with msno.
        transactions: Full transaction history.
        churn_horizon_days: Cutoff = expiration - this many days.

    Returns:
        DataFrame with msno and feature columns.
    """
    cutoffs = build_user_cutoffs(train, transactions, churn_horizon_days)

    # Filter transactions before cutoff
    trx = transactions.merge(cutoffs[["msno", "cutoff_date"]], on="msno", how="inner")
    trx = trx[trx["transaction_date"] <= trx["cutoff_date"]].copy()

    # Sort so "last" gives most recent by transaction_date
    trx = trx.sort_values(["msno", "transaction_date"])

    # Aggregates per user
    agg = trx.groupby("msno").agg(
        total_renewals=("is_cancel", lambda x: (x == 0).sum()),
        total_cancellations=("is_cancel", lambda x: (x == 1).sum()),
        total_transactions=("msno", "count"),
        avg_payment_plan_days=("payment_plan_days", "mean"),
        last_transaction_date=("transaction_date", "max"),
        last_payment_plan_days=("payment_plan_days", "last"),
        avg_amount_paid=("actual_amount_paid", "mean"),
    ).reset_index()

    # days_since_last_transaction (relative to cutoff)
    from src.features.utils import date_diff_days

    merged = agg.merge(cutoffs[["msno", "cutoff_date"]], on="msno", how="left")
    merged["days_since_last_transaction"] = merged.apply(
        lambda r: date_diff_days(r["last_transaction_date"], r["cutoff_date"]),
        axis=1,
    )

    out = merged[
        [
            "msno",
            "total_renewals",
            "total_cancellations",
            "total_transactions",
            "avg_payment_plan_days",
            "last_payment_plan_days",
            "days_since_last_transaction",
            "avg_amount_paid",
        ]
    ].copy()

    # Include all train users; fill missing (no transactions) with 0 / NaN
    all_users = cutoffs[["msno"]]
    out = all_users.merge(out, on="msno", how="left")
    out = out.fillna(
        {
            "total_renewals": 0,
            "total_cancellations": 0,
            "total_transactions": 0,
            "avg_payment_plan_days": 0,
            "last_payment_plan_days": 0,
            "days_since_last_transaction": 9999,
            "avg_amount_paid": 0,
        }
    )

    logger.info("Built transaction features: shape=%s", out.shape)
    return out
