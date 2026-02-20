"""
KKBox data loaders with memory optimization.
"""

import logging
from pathlib import Path
from typing import Optional

import pandas as pd

from src.data.schema import (
    MEMBERS_DTYPES,
    TRANSACTIONS_DTYPES,
    TRAIN_DTYPES,
    USER_LOGS_DTYPES,
)
from src.data.validate import validate_non_empty, validate_schema
from src.utils.exceptions import DataValidationError

logger = logging.getLogger(__name__)

_DTYPE_MAP = {
    "train": TRAIN_DTYPES,
    "members": MEMBERS_DTYPES,
    "transactions": TRANSACTIONS_DTYPES,
    "user_logs": USER_LOGS_DTYPES,
}


def load_csv(
    path: Path,
    dataset_name: str,
    *,
    validate: bool = True,
    nrows: Optional[int] = None,
) -> pd.DataFrame:
    """
    Load a KKBox CSV file with memory-optimized dtypes.
    """

    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")

    if dataset_name not in _DTYPE_MAP:
        raise DataValidationError(
            f"Unknown dataset_name: {dataset_name}. "
            f"Expected one of {list(_DTYPE_MAP)}"
        )

    dtypes = _DTYPE_MAP[dataset_name]

    logger.info("Loading %s from %s", dataset_name, path)

    df = pd.read_csv(
        path,
        dtype=dtypes,
        nrows=nrows,
        low_memory=False,
    )

    if validate:
        validate_schema(df, dataset_name)
        validate_non_empty(df, dataset_name)

    mem_mb = df.memory_usage(deep=True).sum() / 1_000_000
    logger.info(
        "Loaded %s: shape=%s, memory=%.2f MB",
        dataset_name,
        df.shape,
        mem_mb,
    )

    return df


def load_all_raw(
    raw_dir: Path,
    file_config: dict[str, str],
    *,
    validate: bool = True,
    nrows: Optional[int] = None,
    strict: bool = True,
) -> dict[str, pd.DataFrame]:
    """
    Load all KKBox raw datasets from directory.
    """

    result: dict[str, pd.DataFrame] = {}

    for dataset_name, filename in file_config.items():
        path = raw_dir / filename

        if not path.exists():
            if strict:
                raise FileNotFoundError(
                    f"Required dataset '{dataset_name}' not found at {path}"
                )
            logger.warning(
                "Skipping %s: file not found at %s", dataset_name, path
            )
            continue

        result[dataset_name] = load_csv(
            path,
            dataset_name,
            validate=validate,
            nrows=nrows,
        )

    return result


def load_parquet(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Parquet file not found: {path}")

    df = pd.read_parquet(path)
    logger.info("Loaded parquet: %s, shape=%s", path, df.shape)
    return df


def save_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(
        path,
        index=False,
        engine="pyarrow",
        compression="snappy",
    )
    logger.info("Saved parquet: %s, shape=%s", path, df.shape)