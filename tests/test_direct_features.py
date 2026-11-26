from datetime import datetime

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from forecasting.data.direct_features import (
    build_direct_prediction_examples,
    build_direct_training_examples,
)


@pytest.fixture
def observations() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "series_id": ["A", "A", "A", "B", "B", "B", "B"],
            "timestamp": [
                datetime(2026, 1, 1),
                datetime(2026, 1, 2),
                datetime(2026, 1, 4),
                datetime(2026, 1, 1),
                datetime(2026, 1, 2),
                datetime(2026, 1, 3),
                datetime(2026, 1, 4),
            ],
            "y": [10.0, 20.0, 40.0, 100.0, 200.0, 300.0, 400.0],
        }
    )


def test_builds_direct_examples_for_multiple_series(
    observations: pl.DataFrame,
) -> None:
    result = build_direct_training_examples(
        observations,
        cutoff=datetime(2026, 1, 3),
        horizon=2,
    )

    rows = result.sort("series_id", "origin", "horizon").to_dicts()

    assert rows == [
        {
            "series_id": "A",
            "origin": datetime(2026, 1, 1),
            "horizon": 1,
            "timestamp": datetime(2026, 1, 2),
            "y_origin": 10.0,
            "y_lag_1": None,
            "y_target": 20.0,
        },
        {
            "series_id": "B",
            "origin": datetime(2026, 1, 1),
            "horizon": 1,
            "timestamp": datetime(2026, 1, 2),
            "y_origin": 100.0,
            "y_lag_1": None,
            "y_target": 200.0,
        },
        {
            "series_id": "B",
            "origin": datetime(2026, 1, 1),
            "horizon": 2,
            "timestamp": datetime(2026, 1, 3),
            "y_origin": 100.0,
            "y_lag_1": None,
            "y_target": 300.0,
        },
        {
            "series_id": "B",
            "origin": datetime(2026, 1, 2),
            "horizon": 1,
            "timestamp": datetime(2026, 1, 3),
            "y_origin": 200.0,
            "y_lag_1": 100.0,
            "y_target": 300.0,
        },
    ]


def test_future_observations_do_not_change_training_examples(
    observations: pl.DataFrame,
) -> None:
    cutoff = datetime(2026, 1, 3)

    changed_future = observations.with_columns(
        pl.when(pl.col("timestamp") > cutoff)
        .then(pl.col("y") * 100)
        .otherwise(pl.col("y"))
        .alias("y")
    )

    original = build_direct_training_examples(observations, cutoff, horizon=2)
    changed = build_direct_training_examples(changed_future, cutoff, horizon=2)

    assert_frame_equal(
        original.sort("series_id", "origin", "horizon"),
        changed.sort("series_id", "origin", "horizon"),
    )


def test_missing_previous_day_is_not_interpolated() -> None:
    data = pl.DataFrame(
        {
            "series_id": ["A", "A", "A"],
            "timestamp": [
                datetime(2026, 1, 1),
                datetime(2026, 1, 3),
                datetime(2026, 1, 4),
            ],
            "y": [10.0, 30.0, 40.0],
        }
    )

    result = build_direct_training_examples(
        data,
        cutoff=datetime(2026, 1, 4),
        horizon=1,
    )

    row = result.filter(pl.col("origin") == datetime(2026, 1, 3)).row(0, named=True)

    assert row["y_origin"] == 30.0
    assert row["y_lag_1"] is None
    assert row["y_target"] == 40.0


@pytest.mark.parametrize("horizon", [0, -1])
def test_invalid_horizon_raises(
    observations: pl.DataFrame,
    horizon: int,
) -> None:
    with pytest.raises(ValueError, match="horizon"):
        build_direct_training_examples(
            observations,
            cutoff=datetime(2026, 1, 3),
            horizon=horizon,
        )


def test_builds_prediction_examples(observations: pl.DataFrame) -> None:
    cutoff = datetime(2026, 1, 2)

    result = build_direct_prediction_examples(observations, cutoff, horizon=2).sort(
        "series_id", "horizon"
    )

    assert result.to_dicts() == [
        {
            "series_id": series_id,
            "origin": cutoff,
            "horizon": horizon,
            "timestamp": timestamp,
            "y_origin": y_origin,
            "y_lag_1": y_lag_1,
        }
        for series_id, y_origin, y_lag_1 in [
            ("A", 20.0, 10.0),
            ("B", 200.0, 100.0),
        ]
        for horizon, timestamp in [
            (1, datetime(2026, 1, 3)),
            (2, datetime(2026, 1, 4)),
        ]
    ]


def test_future_observations_do_not_change_prediction_examples(
    observations: pl.DataFrame,
) -> None:
    cutoff = datetime(2026, 1, 2)
    changed_future = observations.with_columns(
        pl.when(pl.col("timestamp") > cutoff)
        .then(pl.col("y") * 100)
        .otherwise(pl.col("y"))
        .alias("y")
    )

    original = build_direct_prediction_examples(observations, cutoff, 2)
    changed = build_direct_prediction_examples(changed_future, cutoff, 2)

    assert_frame_equal(
        original.sort("series_id", "horizon"),
        changed.sort("series_id", "horizon"),
    )


def test_prediction_keeps_missing_previous_day(
    observations: pl.DataFrame,
) -> None:
    result = build_direct_prediction_examples(observations, datetime(2026, 1, 4), horizon=1)

    row = result.filter(pl.col("series_id") == "A").row(0, named=True)

    assert row["y_origin"] == 40.0
    assert row["y_lag_1"] is None


@pytest.mark.parametrize("horizon", [0, -1])
def test_prediction_rejects_invalid_horizon(
    observations: pl.DataFrame,
    horizon: int,
) -> None:
    with pytest.raises(ValueError, match="horizon"):
        build_direct_prediction_examples(observations, datetime(2026, 1, 2), horizon)
