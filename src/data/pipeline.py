"""
Data pipeline: load raw CSVs → validate → save processed parquet.
"""

import logging
import time
from pathlib import Path
from typing import Optional

from src.data.loaders import load_all_raw, save_parquet
from src.utils.config import get_project_root, load_yaml, resolve_path
from src.utils.exceptions import DataValidationError

logger = logging.getLogger(__name__)


def run_data_pipeline(
    raw_path: Optional[Path] = None,
    processed_path: Optional[Path] = None,
    config_path: Optional[Path] = None,
    nrows: Optional[int] = None,
) -> dict[str, Path]:
    """
    Load raw KKBox data, validate, and save to processed parquet.
    """

    start_time = time.time()

    root = get_project_root()
    config_path = config_path or root / "configs" / "config.yaml"
    config = load_yaml(config_path)

    if "data" not in config:
        raise DataValidationError("Missing 'data' section in config.yaml")

    raw_path = raw_path or resolve_path(root, config["data"]["raw_path"])
    processed_path = processed_path or resolve_path(
        root, config["data"]["processed_path"]
    )
    file_config = config["data"]["raw_files"]

    logger.info(
        "Starting data pipeline | raw=%s | processed=%s",
        raw_path,
        processed_path,
    )

    datasets = load_all_raw(
        raw_path,
        file_config,
        validate=True,
        nrows=nrows,
        strict=True,
    )

    if not datasets:
        raise FileNotFoundError(
            f"No data files found in {raw_path}. "
            f"Expected: {list(file_config.values())}"
        )

    output_paths: dict[str, Path] = {}

    for name in sorted(datasets):  # deterministic order
        df = datasets[name]
        out_path = processed_path / f"{name}.parquet"
        save_parquet(df, out_path)
        output_paths[name] = out_path

    elapsed = time.time() - start_time

    logger.info(
        "Data pipeline complete | datasets=%d | time=%.2fs",
        len(output_paths),
        elapsed,
    )

    return output_paths