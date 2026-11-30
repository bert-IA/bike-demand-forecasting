from datetime import datetime, timedelta
from typing import Self

import numpy as np
import polars as pl
from lightgbm import LGBMRegressor
from mlforecast import MLForecast
from numpy.typing import NDArray
from sklearn.base import BaseEstimator  # type: ignore[import-untyped]

from forecasting.data.prepare_series import fill_imputed_values_causally


def test_mlforecast_direct_global_smoke() -> None:
    start = datetime(2026, 1, 1)
    data = pl.DataFrame(
        {
            "series_id": [series for series in ("A", "B") for _ in range(35)],
            "timestamp": [start + timedelta(days=day) for _ in ("A", "B") for day in range(35)],
            "y": [float(base + day % 7) for base in (10, 100) for day in range(35)],
        }
    )

    forecast = MLForecast(
        models={
            "lightgbm": LGBMRegressor(
                n_estimators=5,
                min_child_samples=2,
                random_state=0,
                n_jobs=1,
                verbosity=-1,
            )
        },
        freq="1d",
        lags=[1, 7],
    )

    forecast.fit(
        data,
        id_col="series_id",
        time_col="timestamp",
        target_col="y",
        static_features=[],
        max_horizon=2,
    )

    predictions = forecast.predict(h=2).sort("series_id", "timestamp")

    assert predictions.select("series_id", "timestamp").rows() == [
        ("A", datetime(2026, 2, 5)),
        ("A", datetime(2026, 2, 6)),
        ("B", datetime(2026, 2, 5)),
        ("B", datetime(2026, 2, 6)),
    ]
    assert predictions["lightgbm"].is_not_null().all()
    assert predictions["lightgbm"].is_finite().all()


def test_mlforecast_uses_causal_fill() -> None:
    start = datetime(2026, 1, 1)
    grid = pl.DataFrame(
        {
            "series_id": ["A"] * 8,
            "timestamp": [start + timedelta(days=day) for day in range(8)],
            "y": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0],
            "is_imputed": [False, True, False, False, False, False, False, False],
        }
    )

    prepared = fill_imputed_values_causally(grid)
    data = prepared.select("series_id", "timestamp", "y")

    forecast = MLForecast(
        models={
            "lightgbm": LGBMRegressor(
                n_estimators=5,
                min_child_samples=2,
                random_state=0,
                n_jobs=1,
                verbosity=-1,
            )
        },
        freq="1d",
        lags=[1],
    )

    examples = forecast.preprocess(
        data,
        id_col="series_id",
        time_col="timestamp",
        target_col="y",
        static_features=[],
        max_horizon=2,
        dropna=False,
    )
    assert isinstance(examples, pl.DataFrame)
    row = examples.filter(pl.col("timestamp") == datetime(2026, 1, 3)).row(0, named=True)
    assert row["lag1"] == 10.0
    assert row["y0"] == 30.0
    assert row["y1"] == 40.0

    forecast.fit(
        data,
        id_col="series_id",
        time_col="timestamp",
        target_col="y",
        static_features=[],
        max_horizon=2,
    )
    predictions = forecast.predict(h=2)

    assert predictions["timestamp"].to_list() == [
        datetime(2026, 1, 9),
        datetime(2026, 1, 10),
    ]
    assert predictions["lightgbm"].is_finite().all()


def test_direct_weekday_matches_target_dates() -> None:
    start = datetime(2026, 1, 1)
    horizon = 5

    train_records: list[list[tuple[int, float]]] = []
    predict_records: list[list[int]] = []

    class RecordingModel(BaseEstimator):  # type: ignore[misc]
        def fit(self, x: pl.DataFrame, y: NDArray[np.float64]) -> Self:
            train_records.append(list(zip(x["weekday"].to_list(), y.tolist(), strict=True)))
            return self

        def predict(self, x: pl.DataFrame) -> NDArray[np.float64]:
            predict_records.append(x["weekday"].to_list())
            return np.zeros(x.height, dtype=np.float64)

    data = pl.DataFrame(
        {
            "series_id": [s for s in ("A", "B") for _ in range(35)],
            "timestamp": [start + timedelta(days=day) for _ in ("A", "B") for day in range(35)],
            "y": [float(day) for _ in ("A", "B") for day in range(35)],
        }
    ).with_columns(pl.col("timestamp").dt.weekday().alias("weekday"))

    forecast = MLForecast(
        models={"recording": RecordingModel()},
        freq="1d",
        lags=[1, 7],
    )
    forecast.fit(
        data,
        id_col="series_id",
        time_col="timestamp",
        target_col="y",
        static_features=[],
        max_horizon=horizon,
    )

    future = forecast.make_future_dataframe(h=horizon).with_columns(
        pl.col("timestamp").dt.weekday().alias("weekday")
    )
    predictions = forecast.predict(h=horizon, X_df=future)

    assert len(train_records) == horizon

    for rows in train_records:
        assert rows
        assert all(
            weekday == (start + timedelta(days=int(target))).isoweekday()
            for weekday, target in rows
        )

    expected_weekdays = [
        [(start + timedelta(days=35 + day)).isoweekday()] * 2 for day in range(horizon)
    ]
    assert predict_records == expected_weekdays
    assert predictions.height == 10
