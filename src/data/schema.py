"""
KKBox dataset schema definitions.

Defines expected columns and optimized dtypes for:
- train
- members
- transactions
- user_logs

Used for:
- Schema validation
- Memory-efficient loading
- Date column handling
"""

from typing import Any

# =========================
# REQUIRED COLUMN SCHEMAS
# =========================

TRAIN_COLUMNS: set[str] = {"msno", "is_churn"}

MEMBERS_COLUMNS: set[str] = {
    "msno",
    "city",
    "bd",
    "gender",
    "registered_via",
    "registration_init_time",
}

TRANSACTIONS_COLUMNS: set[str] = {
    "msno",
    "payment_method_id",
    "payment_plan_days",
    "plan_list_price",
    "actual_amount_paid",
    "is_auto_renew",
    "transaction_date",
    "membership_expire_date",
    "is_cancel",
}

USER_LOGS_COLUMNS: set[str] = {
    "msno",
    "date",
    "num_25",
    "num_50",
    "num_75",
    "num_985",
    "num_100",
    "num_unq",
    "total_secs",
}

# =========================
# MEMORY-OPTIMIZED DTYPES
# =========================

TRAIN_DTYPES: dict[str, Any] = {
    "msno": "string",
    "is_churn": "int8",
}

MEMBERS_DTYPES: dict[str, Any] = {
    "msno": "string",
    "city": "category",
    "bd": "float32",  # allows NaN
    "gender": "category",
    "registered_via": "category",
    "registration_init_time": "int32",
}

TRANSACTIONS_DTYPES: dict[str, Any] = {
    "msno": "string",
    "payment_method_id": "category",
    "payment_plan_days": "int16",
    "plan_list_price": "float32",
    "actual_amount_paid": "float32",
    "is_auto_renew": "int8",
    "transaction_date": "int32",  # YYYYMMDD
    "membership_expire_date": "int32",  # YYYYMMDD
    "is_cancel": "int8",
}

USER_LOGS_DTYPES: dict[str, Any] = {
    "msno": "string",
    "date": "int32",  # YYYYMMDD
    "num_25": "int16",
    "num_50": "int16",
    "num_75": "int16",
    "num_985": "int16",
    "num_100": "int32",  # may exceed int16
    "num_unq": "int16",
    "total_secs": "float32",
}

# =========================
# DATE COLUMN REGISTRY
# =========================

DATE_COLUMNS: dict[str, list[str]] = {
    "transactions": ["transaction_date", "membership_expire_date"],
    "user_logs": ["date"],
}