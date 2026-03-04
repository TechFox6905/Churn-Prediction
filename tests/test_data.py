"""Unit tests for data layer: loaders, validation, pipeline."""

import tempfile
from pathlib import Path

import pandas as pd
import pytest

from src.data import load_csv, load_parquet, save_parquet, validate_schema
from src.utils.exceptions import DataValidationError


@pytest.fixture
def temp_raw_dir():
    """Create temp dir with minimal valid CSVs for testing."""
    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp) / "raw"
        raw.mkdir()

        # Minimal train
        (raw / "train.csv").write_text("msno,is_churn\nabc,0\ndef,1\n")

        # Minimal members
        (raw / "members.csv").write_text(
            "msno,city,bd,gender,registered_via,registration_init_time\n"
            "abc,1,25.0,male,7,20160101\n"
            "def,2,30.0,female,7,20160201\n"
        )

        yield raw


@pytest.fixture
def temp_processed_dir():
    """Create temp dir for processed parquet output."""
    with tempfile.TemporaryDirectory() as tmp:
        yield Path(tmp)


def test_load_csv_train(temp_raw_dir: Path) -> None:
    """Load train.csv and verify schema and shape."""
    df = load_csv(raw_path := temp_raw_dir / "train.csv", "train")
    assert df.shape[0] == 2
    assert set(df.columns) == {"msno", "is_churn"}
    assert df["is_churn"].dtype in (pd.Int8Dtype(), "int8", "int64")


def test_load_csv_missing_file_raises() -> None:
    """Missing file should raise FileNotFoundError."""
    with pytest.raises(FileNotFoundError, match="Data file not found"):
        load_csv(Path("/nonexistent/train.csv"), "train")


def test_load_csv_missing_columns_raises(temp_raw_dir: Path) -> None:
    """Wrong columns should raise DataValidationError."""
    bad = temp_raw_dir / "bad_train.csv"
    bad.write_text("msno,wrong_col\nabc,0\n")

    with pytest.raises(DataValidationError, match="missing required columns"):
        load_csv(bad, "train")


def test_validate_schema_valid() -> None:
    """Valid schema passes."""
    df = pd.DataFrame({"msno": ["a"], "is_churn": [0]})
    validate_schema(df, "train")  # no raise


def test_validate_schema_invalid() -> None:
    """Invalid schema raises DataValidationError."""
    df = pd.DataFrame({"msno": ["a"]})  # missing is_churn

    with pytest.raises(DataValidationError, match="missing required columns"):
        validate_schema(df, "train")


def test_save_and_load_parquet(temp_processed_dir: Path) -> None:
    """Save DataFrame to parquet and load it back."""
    df = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
    path = temp_processed_dir / "test.parquet"
    save_parquet(df, path)

    assert path.exists()
    loaded = load_parquet(path)
    pd.testing.assert_frame_equal(loaded, df)
