#!/usr/bin/env python
"""
Run Phase 4 time-based split: build train/val/test ID tables.

Usage:
    python scripts/run_time_split.py

Requires:
    data/processed/train.parquet
    data/processed/transactions.parquet

Outputs:
    data/processed/splits/train_ids.parquet
    data/processed/splits/val_ids.parquet
    data/processed/splits/test_ids.parquet
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.splitting import run_time_split
from src.utils import get_logger, setup_logging


def main() -> int:
    """Entry point for time split generation."""
    setup_logging()
    logger = get_logger(__name__)

    try:
        paths = run_time_split()
        logger.info("Time split completed. Outputs: %s", paths)
        return 0
    except Exception as e:
        logger.exception("Time split failed: %s", e)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

