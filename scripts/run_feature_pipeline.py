#!/usr/bin/env python
"""
Run the feature pipeline: load processed parquet → build features → save.

Usage:
    python scripts/run_feature_pipeline.py [--nrows N] [--output PATH]

Requires: data/processed/*.parquet (from run_data_pipeline.py).
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils import setup_logging, get_logger
from src.features.feature_pipeline import run_feature_pipeline


def main() -> int:
    """Entry point for feature pipeline."""
    parser = argparse.ArgumentParser(
        description="Build churn prediction features from processed data."
    )
    parser.add_argument(
        "--nrows",
        type=int,
        default=None,
        help="Limit train rows (for testing)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output parquet path (default: data/processed/features.parquet)",
    )
    args = parser.parse_args()

    setup_logging()
    logger = get_logger(__name__)

    try:
        output_path = args.output
        if output_path is None:
            from src.utils.config import get_project_root, load_yaml, resolve_path
            root = get_project_root()
            config = load_yaml(root / "configs" / "config.yaml")
            processed = resolve_path(root, config["data"]["processed_path"])
            output_path = processed / "features.parquet"

        features = run_feature_pipeline(
            nrows=args.nrows,
            output_path=output_path,
        )
        logger.info("Feature pipeline complete. Shape: %s", features.shape)
        return 0
    except Exception as e:
        logger.exception("Feature pipeline failed: %s", e)
        return 1


if __name__ == "__main__":
    sys.exit(main())
