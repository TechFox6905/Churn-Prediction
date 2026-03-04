"""
Feature schema: column names for model training and inference.

Used by API and model to ensure consistent feature order.
"""

# Numeric features (for LightGBM)
NUMERIC_FEATURES = [
    "registration_duration_days",
    "total_renewals",
    "total_cancellations",
    "total_transactions",
    "avg_payment_plan_days",
    "last_payment_plan_days",
    "days_since_last_transaction",
    "avg_amount_paid",
    "total_songs_played",
    "active_days",
    "avg_listening_secs",
    "total_listening_secs",
    "trend_ratio",
    "days_since_last_login",
]

# Categorical features (for LightGBM; pass as category dtype)
CATEGORICAL_FEATURES = [
    "city",
    "age_bucket",
    "gender",
    "registered_via",
]

# All feature columns (excluding msno, is_churn)
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
