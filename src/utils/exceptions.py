"""Custom exceptions for churn prediction pipeline."""


class ChurnPredictionError(Exception):
    """Base exception for churn prediction system."""

    pass


class DataValidationError(ChurnPredictionError):
    """Raised when input data fails schema or validation checks."""

    pass


class FeatureEngineeringError(ChurnPredictionError):
    """Raised when feature building fails (e.g., missing columns, invalid logic)."""

    pass


class ModelTrainingError(ChurnPredictionError):
    """Raised when model training fails (e.g., convergence, config issues)."""

    pass
