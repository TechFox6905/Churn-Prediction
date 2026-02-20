#!/usr/bin/env python
"""
Run the data pipeline: load raw KKBox CSVs → validate → save parquet.

Usage:
    python scripts/run_data_pipeline.py
    python scripts/run_data_pipeline.py --nrows 10000
"""

import argparse
import sys
from pathlib import Path


from src.utils.logging_config import setup_logging, get_logger
from src.data.pipeline import run_data_pipeline


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Load raw KKBox data and save processed parquet."
    )
    parser.add_argument(
        "--nrows",
        type=int,
        default=None,
        help="Limit rows per file (for testing).",
    )
    return parser.parse_args()


def main() -> int:
    """Script entry point."""
    setup_logging()
    logger = get_logger(__name__)
    args = parse_args()

    try:
        output_paths = run_data_pipeline(nrows=args.nrows)
        logger.info("Data pipeline completed successfully.")
        logger.info("Outputs: %s", output_paths)
        return 0

    except Exception:
        logger.exception("Data pipeline failed.")
        return 1


if __name__ == "__main__":
    sys.exit(main())