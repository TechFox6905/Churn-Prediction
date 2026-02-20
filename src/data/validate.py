"""
Schema validation for KKBox datasets.
"""

import logging
import pandas as pd

from src.data.schema import (
    MEMBERS_COLUMNS,
    TRANSACTIONS_COLUMNS,
    TRAIN_COLUMNS,
    USER_LOGS_COLUMNS,
)
from src.utils.exceptions import DataValidationError

logger = logging.getLogger(__name__)

_DATASET_SCHEMAS = {
    "train": TRAIN_COLUMNS,
    "members": MEMBERS_COLUMNS,
    "transactions": TRANSACTIONS_COLUMNS,
    "user_logs": USER_LOGS_COLUMNS,
}


def validate_schema(
    df: pd.DataFrame,
    dataset_name: str,
    strict: bool = False,
) -> None:
    """
    Validate that DataFrame has required columns.

    Args:
        df: DataFrame to validate.
        dataset_name: Dataset key.
        strict: If True, fail on unexpected columns.

    Raises:
        DataValidationError
    """
    if dataset_name not in _DATASET_SCHEMAS:
        raise DataValidationError(
            f"Unknown dataset: {dataset_name}. "
            f"Expected one of {list(_DATASET_SCHEMAS)}"
        )

    required = _DATASET_SCHEMAS[dataset_name]
    actual = set(df.columns)

    missing = required - actual
    if missing:
        raise DataValidationError(
            f"Dataset '{dataset_name}' missing columns: {missing}"
        )

    if strict:
        unexpected = actual - required
        if unexpected:
            raise DataValidationError(
                f"Dataset '{dataset_name}' has unexpected columns: {unexpected}"
            )

    logger.info(
        "Schema validation passed for %s: shape=%s, columns=%d",
        dataset_name,
        df.shape,
        len(actual),
    )


def validate_non_empty(df: pd.DataFrame, dataset_name: str) -> None:
    """
    Ensure DataFrame is not empty.
    """
    if df.empty:
        raise DataValidationError(
            f"Dataset '{dataset_name}' is empty. Cannot proceed."
        )