"""Unit tests for Phase 4 time-based splitting."""

import pandas as pd

from src.data.splitting import (
    build_user_reference_dates,
    time_based_split,
)


def test_build_user_reference_dates() -> None:
    """Reference table includes expiration and cutoff per user."""
    train = pd.DataFrame({"msno": ["u1", "u2"]})
    transactions = pd.DataFrame(
        {
            "msno": ["u1", "u1", "u2"],
            "membership_expire_date": [20170131, 20170228, 20170331],
        }
    )

    ref = build_user_reference_dates(train, transactions, churn_horizon_days=30)
    assert set(ref.columns) == {"msno", "expiration_date", "cutoff_date"}
    assert len(ref) == 2

    u1 = ref[ref["msno"] == "u1"].iloc[0]
    assert int(u1["expiration_date"]) == 20170228
    assert int(u1["cutoff_date"]) == 20170129  # 2017-02-28 minus 30 days


def test_time_based_split_by_expiration_date() -> None:
    """Users are assigned to train/val/test by expiration_date boundaries."""
    reference = pd.DataFrame(
        {
            "msno": ["a", "b", "c", "d"],
            "expiration_date": [20170115, 20170210, 20170310, 20170401],
            "cutoff_date": [20161216, 20170111, 20170208, 20170302],
        }
    )

    splits = time_based_split(
        reference,
        train_end="2017-01-31",
        val_end="2017-02-28",
        test_end="2017-03-31",
    )

    assert set(splits) == {"train", "val", "test"}
    assert splits["train"]["msno"].tolist() == ["a"]
    assert splits["val"]["msno"].tolist() == ["b"]
    assert splits["test"]["msno"].tolist() == ["c"]
    # 'd' is beyond test_end and should not be included
    assert "d" not in pd.concat(list(splits.values()))["msno"].tolist()

