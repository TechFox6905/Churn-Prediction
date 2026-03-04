#!/usr/bin/env python
"""
Train baseline (logistic regression) and main (LightGBM) churn models.

Usage:
    python scripts/train_models.py

Requires:
    - data/processed/features.parquet
    - data/processed/splits/*_ids.parquet
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models.train import train_models
from src.utils import get_logger, setup_logging


def main() -> int:
    """Entry point for model training."""
    setup_logging()
    logger = get_logger(__name__)

    try:
        metrics = train_models()
        logger.info("Training complete. Metrics: %s", metrics)
        return 0
    except Exception as e:
        logger.exception("Training failed: %s", e)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

