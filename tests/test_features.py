"""Unit tests for feature engineering pipeline."""

import tempfile
from pathlib import Path

import pandas as pd
import pytest

from src.features import (
    build_base_features,
    build_behavior_features,
    build_features,
    build_recency_features,
    build_transaction_features,
    FEATURE_COLUMNS,
)
from src.features.utils import (
    build_user_cutoffs,
    date_diff_days,
    date_subtract_days,
    yyyymmdd_to_date,
)


# --- Fixtures: minimal valid data ---

@pytest.fixture
def sample_train() -> pd.DataFrame:
    return pd.DataFrame({
        "msno": ["u1", "u2"],
        "is_churn": [0, 1],
    })


@pytest.fixture
def sample_members() -> pd.DataFrame:
    return pd.DataFrame({
        "msno": ["u1", "u2"],
        "city": [1, 2],
        "bd": [25, 35],
        "gender": ["male", "female"],
        "registered_via": [7, 7],
        "registration_init_time": [20160101, 20150101],
    })


@pytest.fixture
def sample_transactions() -> pd.DataFrame:
    return pd.DataFrame({
        "msno": ["u1", "u1", "u2"],
        "payment_method_id": [2, 2, 2],
        "payment_plan_days": [30, 30, 90],
        "plan_list_price": [99, 99, 199],
        "actual_amount_paid": [99, 99, 199],
        "is_auto_renew": [1, 1, 1],
        "transaction_date": [20170101, 20170115, 20170101],
        "membership_expire_date": [20170228, 20170228, 20170430],
        "is_cancel": [0, 0, 0],
    })


@pytest.fixture
def sample_user_logs() -> pd.DataFrame:
    return pd.DataFrame({
        "msno": ["u1", "u1", "u2"],
        "date": [20170201, 20170215, 20170401],
        "num_25": [10, 5, 20],
        "num_50": [5, 3, 10],
        "num_75": [3, 2, 5],
        "num_985": [2, 1, 3],
        "num_100": [50, 30, 100],
        "num_unq": [20, 15, 40],
        "total_secs": [3600.0, 1800.0, 7200.0],
    })


# --- Date utils ---

def test_date_subtract_days() -> None:
    assert date_subtract_days(20170228, 30) == 20170129
    assert date_subtract_days(20170101, 1) == 20161231


def test_date_diff_days() -> None:
    assert date_diff_days(20170101, 20170131) == 30


def test_yyyymmdd_to_date() -> None:
    from datetime import datetime
    assert yyyymmdd_to_date(20170228) == datetime(2017, 2, 28)


# --- User cutoffs ---

def test_build_user_cutoffs(sample_train: pd.DataFrame, sample_transactions: pd.DataFrame) -> None:
    cutoffs = build_user_cutoffs(sample_train, sample_transactions, churn_horizon_days=30)
    assert set(cutoffs.columns) == {"msno", "expiration_date", "cutoff_date"}
    assert len(cutoffs) == 2
    u1 = cutoffs[cutoffs["msno"] == "u1"].iloc[0]
    assert u1["expiration_date"] == 20170228
    assert u1["cutoff_date"] == date_subtract_days(20170228, 30)


# --- Feature builders ---

def test_build_base_features(
    sample_train: pd.DataFrame,
    sample_members: pd.DataFrame,
    sample_transactions: pd.DataFrame,
) -> None:
    out = build_base_features(sample_train, sample_members, sample_transactions)
    assert "msno" in out.columns
    assert "registration_duration_days" in out.columns
    assert "city" in out.columns
    assert "age_bucket" in out.columns
    assert len(out) == 2


def test_build_transaction_features(
    sample_train: pd.DataFrame,
    sample_transactions: pd.DataFrame,
) -> None:
    out = build_transaction_features(sample_train, sample_transactions)
    assert "total_renewals" in out.columns
    assert "days_since_last_transaction" in out.columns
    assert len(out) == 2


def test_build_behavior_features(
    sample_train: pd.DataFrame,
    sample_user_logs: pd.DataFrame,
    sample_transactions: pd.DataFrame,
) -> None:
    out = build_behavior_features(sample_train, sample_user_logs, sample_transactions)
    assert "total_songs_played" in out.columns
    assert "active_days" in out.columns
    assert "trend_ratio" in out.columns
    assert len(out) == 2


def test_build_recency_features(
    sample_train: pd.DataFrame,
    sample_user_logs: pd.DataFrame,
    sample_transactions: pd.DataFrame,
) -> None:
    out = build_recency_features(sample_train, sample_user_logs, sample_transactions)
    assert "days_since_last_login" in out.columns
    assert len(out) == 2


def test_build_features_full(
    sample_train: pd.DataFrame,
    sample_members: pd.DataFrame,
    sample_transactions: pd.DataFrame,
    sample_user_logs: pd.DataFrame,
) -> None:
    out = build_features(
        sample_train, sample_members, sample_transactions, sample_user_logs,
    )
    assert "is_churn" in out.columns
    for col in FEATURE_COLUMNS:
        assert col in out.columns, f"Missing feature: {col}"
    assert len(out) == 2
