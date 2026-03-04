"""FastAPI application for churn prediction (Phase 8)."""

from __future__ import annotations

import logging

from fastapi import Depends, FastAPI, HTTPException

from src.api.dependencies import get_model_bundle
from src.api.predictor import predict_single
from src.api.schemas import HealthResponse, PredictRequest, PredictResponse
from src.utils import get_logger, setup_logging

setup_logging()
logger = get_logger(__name__)

app = FastAPI(
    title="Churn Prediction API",
    description="Production-grade KKBox churn prediction service.",
    version="0.1.0",
)


@app.on_event("startup")
def _load_model_on_startup() -> None:
    """Eagerly load model bundle at startup."""
    try:
        get_model_bundle()
        logger.info("Model bundle loaded successfully on startup.")
    except Exception as exc:  # pragma: no cover - defensive
        logger.exception("Failed to load model bundle on startup: %s", exc)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Health check endpoint."""
    try:
        model, bundle = get_model_bundle()
        return HealthResponse(
            status="ok",
            model_loaded=True,
            model_type="lightgbm",
            version=bundle.config_version,
        )
    except Exception:
        return HealthResponse(
            status="degraded",
            model_loaded=False,
            model_type="lightgbm",
            version="unknown",
        )


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest) -> PredictResponse:
    """
    Predict churn probability given a pre-built feature vector.

    The client is responsible for applying the same feature pipeline used in
    training. This keeps the API stateless and avoids heavy data joins in the
    request path.
    """
    try:
        proba = predict_single(request.features)
    except KeyError as exc:
        logger.exception("Missing feature in request: %s", exc)
        raise HTTPException(
            status_code=400,
            detail=f"Missing or invalid feature: {exc}",
        ) from exc
    except Exception as exc:
        logger.exception("Prediction failed: %s", exc)
        raise HTTPException(status_code=500, detail="Prediction failed") from exc

    _, bundle = get_model_bundle()
    return PredictResponse(
        msno=request.msno,
        churn_probability=proba,
        model_type="lightgbm",
        version=bundle.config_version,
    )


