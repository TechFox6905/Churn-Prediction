"""
Feature pipeline: orchestrates all feature builders and aggregates.

Stateless; same logic for training and inference.
"""

import logging
from pathlib import Path
from typing import Optional

import pandas as pd

from src.features.base_features import build_base_features
from src.features.behavior_features import build_behavior_features
from src.features.recency_features import build_recency_features
from src.features.schema import FEATURE_COLUMNS
from src.features.transaction_features import build_transaction_features
from src.utils.config import get_project_root, load_yaml, resolve_path
from src.utils.exceptions import FeatureEngineeringError

logger = logging.getLogger(__name__)


def build_features(
    train: pd.DataFrame,
    members: pd.DataFrame,
    transactions: pd.DataFrame,
    user_logs: pd.DataFrame,
    *,
    churn_horizon_days: int = 30,
    behavior_window_days: int = 30,
) -> pd.DataFrame:
    """
    Build full feature matrix by aggregating all feature builders.

    Joins on msno. Returns one row per user in train with all features.
    Preserves is_churn from train if present (for training).

    Args:
        train: Users to build features for (msno, optionally is_churn).
        members: Member attributes.
        transactions: Transaction history.
        user_logs: Listening logs.
        churn_horizon_days: Cutoff = expiration - this.
        behavior_window_days: Lookback for behavior features.

    Returns:
        DataFrame with msno, is_churn (if in train), and all feature columns.
    """
    base = build_base_features(
        train, members, transactions, churn_horizon_days
    )
    base = train[["msno", "expiration_date", "cutoff_date"]].merge(
        base,
        on="msno",
        how="left"
    )
    trx = build_transaction_features(
        train, transactions, churn_horizon_days
    )
    behavior = build_behavior_features(
        train, user_logs, transactions,
        churn_horizon_days, behavior_window_days
    )
    recency = build_recency_features(
        train, user_logs, transactions, churn_horizon_days
    )

    # Join all on msno
    out = base.copy()
    for df in [trx, behavior, recency]:
        merge_cols = [c for c in df.columns if c != "msno"]
        out = out.merge(df[["msno"] + merge_cols], on="msno", how="left")

    # Restore is_churn if present
    if "is_churn" in train.columns:
        out = out.merge(
        train[["msno", "expiration_date", "is_churn"]],
        on=["msno", "expiration_date"],
        how="left"
    )

    logger.info("Feature pipeline complete: shape=%s", out.shape)

    out = out[
        [
            "msno",
            "expiration_date",
            "cutoff_date",
            *FEATURE_COLUMNS,
            "is_churn",
        ]
    ]
    return out


def run_feature_pipeline(
    processed_path: Optional[Path] = None,
    config_path: Optional[Path] = None,
    output_path: Optional[Path] = None,
    nrows: Optional[int] = None,
) -> pd.DataFrame:
    """
    Load processed parquet, build features, optionally save.

    Args:
        processed_path: Directory with train.parquet, members.parquet, etc.
        config_path: Path to config.yaml.
        output_path: If set, save features to this parquet path.
        nrows: Optional row limit for train (for testing).

    Returns:
        Feature DataFrame.
    """
    root = get_project_root()
    config_path = config_path or root / "configs" / "config.yaml"
    config = load_yaml(config_path)

    processed_path = processed_path or resolve_path(
        root, config["data"]["processed_path"]
    )
    churn_horizon = config["project"]["churn_horizon_days"]

    train_ids = pd.read_parquet(processed_path / "splits/train_ids.parquet")
    val_ids = pd.read_parquet(processed_path / "splits/val_ids.parquet")
    test_ids = pd.read_parquet(processed_path / "splits/test_ids.parquet")

    reference = pd.concat([train_ids, val_ids, test_ids], ignore_index=True)

    train = pd.read_parquet(processed_path / "train.parquet")

    labels = train[["msno", "is_churn"]]

    reference = reference.merge(labels, on="msno", how="left")

    # Only mark churn on the last expiration
    reference["is_last_expiration"] = (
        reference.groupby("msno")["expiration_date"]
        .transform("max") == reference["expiration_date"]
    )

    reference["is_churn"] = reference["is_churn"].where(
        reference["is_last_expiration"], 0
    )

    reference = reference.drop(columns="is_last_expiration")

    if nrows:
        train = train.head(nrows)

    members = pd.read_parquet(processed_path / "members.parquet")
    transactions = pd.read_parquet(processed_path / "transactions.parquet")
    user_logs = pd.read_parquet(processed_path / "user_logs.parquet")

    features = build_features(
    reference, members, transactions, user_logs,
    churn_horizon_days=churn_horizon,
)

    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        features.to_parquet(output_path, index=False)
        logger.info("Saved features to %s", output_path)

    return features
