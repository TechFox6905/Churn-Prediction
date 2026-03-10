"""
Time-based splitting strategy for churn prediction.

We split users by the subscription expiration date we are predicting for.
This prevents leakage that would occur with random splitting.

Outputs are "ID tables" (msno + expiration_date + cutoff_date) for:
    - train
    - val
    - test

cutoff_date = expiration_date - churn_horizon_days (default 30).
All feature builders must only use events with date <= cutoff_date.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Optional

import pandas as pd

from src.utils.config import get_project_root, load_yaml, resolve_path

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TimeSplitConfig:
    """Configuration for time-based splitting."""

    train_end: str  # YYYY-MM-DD
    val_end: str  # YYYY-MM-DD
    test_end: str  # YYYY-MM-DD
    churn_horizon_days: int = 30


def _date_str_to_yyyymmdd(date_str: str) -> int:
    """
    Convert 'YYYY-MM-DD' to YYYYMMDD integer.

    Raises:
        ValueError: if parsing fails.
    """
    dt = pd.to_datetime(date_str, format="%Y-%m-%d", errors="raise")
    return int(dt.strftime("%Y%m%d"))


def _subtract_days_yyyymmdd(series: pd.Series, days: int) -> pd.Series:
    """
    Vectorized subtraction: YYYYMMDD int -> YYYYMMDD int.

    Invalid dates become <NA>.
    """
    dt = pd.to_datetime(series.astype("Int64").astype(str), format="%Y%m%d", errors="coerce")
    dt2 = dt - timedelta(days=days)
    out = dt2.dt.strftime("%Y%m%d")
    return pd.to_numeric(out, errors="coerce").astype("Int64")


def build_user_reference_dates(
    train: pd.DataFrame,
    transactions: pd.DataFrame,
    *,
    churn_horizon_days: int = 30,
) -> pd.DataFrame:
    """
    Build per-user reference dates used for time splitting and feature cutoffs.

    expiration_date is defined as the max(membership_expire_date) per user.
    cutoff_date = expiration_date - churn_horizon_days.

    Args:
        train: DataFrame with at least column 'msno' (label set).
        transactions: DataFrame with 'msno' and 'membership_expire_date' (YYYYMMDD int).
        churn_horizon_days: Prediction horizon in days (default 30).

    Returns:
        DataFrame with columns: msno, expiration_date, cutoff_date.
    """
    # Remove unrealistic expiration dates (sentinel values like 20361015)
    transactions = transactions[
        transactions["membership_expire_date"] < 20200000
    ]

    expirations = transactions[["msno", "membership_expire_date"]].rename(
    columns={"membership_expire_date": "expiration_date"}
    )

    # Only keep rows for users present in training labels
    ref = expirations.merge(train[["msno"]], on="msno", how="inner")
    ref["cutoff_date"] = _subtract_days_yyyymmdd(ref["expiration_date"], churn_horizon_days)

    logger.info("Built user reference dates: shape=%s", ref.shape)
    return ref[["msno", "expiration_date", "cutoff_date"]]


def time_based_split(
    reference: pd.DataFrame,
    *,
    train_end: str,
    val_end: str,
    test_end: str,
) -> dict[str, pd.DataFrame]:
    """
    Split users into train/val/test by expiration_date.

    Rules:
        - train: expiration_date <= train_end
        - val:   train_end < expiration_date <= val_end
        - test:  val_end < expiration_date <= test_end

    Args:
        reference: DataFrame with msno and expiration_date (YYYYMMDD int).
        train_end: 'YYYY-MM-DD'
        val_end: 'YYYY-MM-DD'
        test_end: 'YYYY-MM-DD'

    Returns:
        Dict with keys: 'train', 'val', 'test' mapping to filtered reference tables.
    """
    train_end_i = _date_str_to_yyyymmdd(train_end)
    val_end_i = _date_str_to_yyyymmdd(val_end)
    test_end_i = _date_str_to_yyyymmdd(test_end)

    ref = reference.copy()
    ref["expiration_date"] = pd.to_numeric(ref["expiration_date"], errors="coerce").astype("Int64")

    train_mask = ref["expiration_date"].notna() & (ref["expiration_date"] <= train_end_i)
    val_mask = ref["expiration_date"].notna() & (ref["expiration_date"] > train_end_i) & (ref["expiration_date"] <= val_end_i)
    test_mask = ref["expiration_date"].notna() & (ref["expiration_date"] > val_end_i) & (ref["expiration_date"] <= test_end_i)

    splits = {
        "train": ref.loc[train_mask, ["msno", "expiration_date", "cutoff_date"]].copy(),
        "val": ref.loc[val_mask, ["msno", "expiration_date", "cutoff_date"]].copy(),
        "test": ref.loc[test_mask, ["msno", "expiration_date", "cutoff_date"]].copy(),
    }

    logger.info(
        "Time split sizes: train=%d, val=%d, test=%d",
        len(splits["train"]),
        len(splits["val"]),
        len(splits["test"]),
    )
    return splits


def run_time_split(
    *,
    processed_path: Optional[Path] = None,
    config_path: Optional[Path] = None,
    output_dir: Optional[Path] = None,
) -> dict[str, Path]:
    """
    End-to-end Phase 4: load processed parquet → build reference → split → save ID tables.

    Args:
        processed_path: Directory containing processed parquet files.
        config_path: Path to configs/config.yaml.
        output_dir: Directory to save split parquet files. Default: data/processed/splits

    Returns:
        Dict of split name to saved parquet path.
    """
    root = get_project_root()
    config_path = config_path or (root / "configs" / "config.yaml")
    config = load_yaml(config_path)

    processed_path = processed_path or resolve_path(root, config["data"]["processed_path"])
    output_dir = output_dir or (processed_path / "splits")

    train = pd.read_parquet(processed_path / "train.parquet")
    transactions = pd.read_parquet(processed_path / "transactions.parquet")

    ref = build_user_reference_dates(
        train,
        transactions,
        churn_horizon_days=int(config["project"]["churn_horizon_days"]),
    )

    split_cfg = config["split"]
    splits = time_based_split(
        ref,
        train_end=split_cfg["train_end"],
        val_end=split_cfg["val_end"],
        test_end=split_cfg["test_end"],
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for name, df in splits.items():
        out_path = output_dir / f"{name}_ids.parquet"
        df.to_parquet(out_path, index=False)
        paths[name] = out_path
        logger.info("Saved %s split ids: %s", name, out_path)

    return paths

