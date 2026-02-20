"""Custom exceptions for churn prediction pipeline."""


class ChurnPredictionError(Exception):
    """Base exception for churn prediction system."""

    pass


class DataValidationError(ChurnPredictionError):
    """Raised when input data fails schema or validation checks."""

    pass
