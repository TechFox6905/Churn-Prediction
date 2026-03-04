"""Pydantic schemas for the FastAPI layer (Phase 8)."""

from __future__ import annotations

from typing import Dict, Optional

from pydantic import BaseModel, Field, conlist

from src.features.schema import FEATURE_COLUMNS


class HealthResponse(BaseModel):
    """Health check response."""

    status: str = Field(..., description="Overall service status")
    model_loaded: bool = Field(..., description="Whether the model bundle is in memory")
    model_type: str = Field(..., description="Model type (e.g. lightgbm)")
    version: str = Field(..., description="API / model bundle version string")


class PredictRequest(BaseModel):
    """
    Prediction request with already-built feature vector.

    This keeps the API thin: the same feature pipeline used for training
    should be applied before calling the API.
    """

    msno: str = Field(..., description="User identifier")
    features: Dict[str, float | int | str] = Field(
        ..., description="Feature mapping matching training schema"
    )


class PredictResponse(BaseModel):
    """Prediction response with churn probability."""

    msno: str = Field(..., description="User identifier")
    churn_probability: float = Field(..., ge=0.0, le=1.0)
    model_type: str = Field(..., description="Model type used for scoring")
    version: str = Field(..., description="Model bundle version")


