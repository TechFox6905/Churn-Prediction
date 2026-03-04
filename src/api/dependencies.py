"""Shared dependencies for FastAPI (model loading, config)."""

from __future__ import annotations

import logging
from functools import lru_cache

from src.models.predictor import ModelBundle, load_lightgbm_bundle

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def get_model_bundle() -> tuple[object, ModelBundle]:
    """
    Lazily load the LightGBM model bundle once per process.

    Returns:
        (model, ModelBundle)
    """
    model, bundle = load_lightgbm_bundle()
    logger.info(
        "Model bundle loaded (path=%s, version=%s)",
        bundle.model_path,
        bundle.config_version,
    )
    return model, bundle


