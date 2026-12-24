from datetime import datetime, timedelta
from typing import Self

import numpy as np
import polars as pl
import pytest
from mlforecast import MLForecast
from numpy.typing import NDArray
from sklearn.base import BaseEstimator  # type: ignore[import-untyped]

import forecasting.models.lightgbm as lightgbm_module
from forecasting.models.lightgbm import GlobalLightGBM


def test_predict_before_fit_raises() -> None:
    model = GlobalLightGBM()

    with pytest.raises(ValueError, match="fit"):
        model.predict()


@pytest.mark.parametrize("horizon", [0, -1])
def test_fit_rejects_invalid_horizon(horizon: int) -> None:
    model = GlobalLightGBM()

    with pytest.raises(ValueError, match="horizon"):
        model.fit(pl.DataFrame(), horizon)


@pytest.mark.parametrize("use_weekday", [False, True])
def test_global_model_fits_and_predicts(use_weekday: bool) -> None:
    start = datetime(2026, 1, 1)
    train = pl.DataFrame(
        {
            "series_id": [series for series in ("A", "B") for _ in range(35)],
            "timestamp": [start + timedelta(days=day) for _ in ("A", "B") for day in range(35)],
            "y": [float(base + day % 7) for base in (10, 100) for day in range(35)],
            "is_imputed": [False] * 70,
        }
    )

    model = GlobalLightGBM(use_weekday=use_weekday)
    model.fit(train, horizon=2)
    forecasts = model.predict().sort("series_id", "timestamp")

    assert forecasts.columns == ["series_id", "timestamp", "y_pred"]
    assert forecasts.select("series_id", "timestamp").rows() == [
        ("A", datetime(2026, 2, 5)),
        ("A", datetime(2026, 2, 6)),
        ("B", datetime(2026, 2, 5)),
        ("B", datetime(2026, 2, 6)),
    ]
    assert forecasts["y_pred"].is_not_null().all()
    assert forecasts["y_pred"].is_finite().all()


def test_global_model_passes_n_estimators(monkeypatch: pytest.MonkeyPatch) -> None:
    original = lightgbm_module.create_global_lightgbm
    received: list[int] = []

    def recording_factory(
        *,
        n_estimators: int = 5,
        num_leaves: int = 31,
        min_child_samples: int = 2,
    ) -> MLForecast:
        received.append(n_estimators)
        return original(n_estimators=n_estimators)

    monkeypatch.setattr(lightgbm_module, "create_global_lightgbm", recording_factory)

    GlobalLightGBM(n_estimators=100)

    assert received == [100]


@pytest.mark.parametrize("value", [0, -1, True])
def test_global_model_rejects_invalid_n_estimators(value: int) -> None:
    with pytest.raises(ValueError, match="n_estimators"):
        GlobalLightGBM(n_estimators=value)


def test_global_model_passes_tree_parameters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = lightgbm_module.create_global_lightgbm
    received: list[tuple[int, int, int]] = []

    def recording_factory(
        *,
        n_estimators: int = 5,
        num_leaves: int = 31,
        min_child_samples: int = 2,
    ) -> MLForecast:
        received.append((n_estimators, num_leaves, min_child_samples))
        return original(
            n_estimators=n_estimators,
            num_leaves=num_leaves,
            min_child_samples=min_child_samples,
        )

    monkeypatch.setattr(lightgbm_module, "create_global_lightgbm", recording_factory)

    GlobalLightGBM(n_estimators=200, num_leaves=15, min_child_samples=20)

    assert received == [(200, 15, 20)]


def test_factory_preserves_default_tree_parameters() -> None:
    forecaster = lightgbm_module.create_global_lightgbm()

    params = forecaster.models["lightgbm"].get_params()

    assert params["n_estimators"] == 5
    assert params["num_leaves"] == 31
    assert params["min_child_samples"] == 2


@pytest.mark.parametrize("value", [1, 0, -1, True])
def test_global_model_rejects_invalid_num_leaves(value: int) -> None:
    with pytest.raises(ValueError, match="num_leaves"):
        GlobalLightGBM(num_leaves=value)


@pytest.mark.parametrize("value", [-1, True])
def test_global_model_rejects_invalid_min_child_samples(value: int) -> None:
    with pytest.raises(ValueError, match="min_child_samples"):
        GlobalLightGBM(min_child_samples=value)


@pytest.mark.parametrize("use_weekday", [False, True])
def test_global_model_aligns_weekday_with_target_dates(
    monkeypatch: pytest.MonkeyPatch,
    use_weekday: bool,
) -> None:
    start = datetime(2026, 1, 1)
    horizon = 5

    train_records: list[tuple[pl.DataFrame, list[float]]] = []
    predict_records: list[pl.DataFrame] = []

    class RecordingModel(BaseEstimator):  # type: ignore[misc]
        def fit(self, x: pl.DataFrame, y: NDArray[np.float64]) -> Self:
            train_records.append((x.clone(), y.tolist()))
            return self

        def predict(self, x: pl.DataFrame) -> NDArray[np.float64]:
            predict_records.append(x.clone())
            return np.zeros(x.height, dtype=np.float64)

    def recording_factory(
        *,
        n_estimators: int = 5,
        num_leaves: int = 31,
        min_child_samples: int = 2,
    ) -> MLForecast:
        return MLForecast(
            models={"lightgbm": RecordingModel()},
            freq="1d",
            lags=[1, 7],
        )

    monkeypatch.setattr(lightgbm_module, "create_global_lightgbm", recording_factory)

    train = pl.DataFrame(
        {
            "series_id": [s for s in ("A", "B") for _ in range(35)],
            "timestamp": [start + timedelta(days=day) for _ in ("A", "B") for day in range(35)],
            "y": [float(day) for _ in ("A", "B") for day in range(35)],
            "is_imputed": [False] * 70,
        }
    )

    model = GlobalLightGBM(use_weekday=use_weekday)
    model.fit(train, horizon=horizon)
    predictions = model.predict().sort("series_id", "timestamp")

    assert len(train_records) == horizon
    assert len(predict_records) == horizon
    assert predictions.select("series_id", "timestamp").rows() == [
        (series, start + timedelta(days=35 + day))
        for series in ("A", "B")
        for day in range(horizon)
    ]

    for features, targets in train_records:
        if use_weekday:
            assert all(
                weekday == (start + timedelta(days=int(target))).isoweekday()
                for weekday, target in zip(features["weekday"].to_list(), targets, strict=True)
            )
        else:
            assert "weekday" not in features.columns

    for day, features in enumerate(predict_records):
        if use_weekday:
            expected = (start + timedelta(days=35 + day)).isoweekday()
            assert features["weekday"].to_list() == [expected, expected]
        else:
            assert "weekday" not in features.columns


@pytest.mark.parametrize("use_weekday", [False, True])
@pytest.mark.parametrize("use_holidays", [False, True])
def test_global_model_aligns_holidays_with_target_dates(
    monkeypatch: pytest.MonkeyPatch,
    use_weekday: bool,
    use_holidays: bool,
) -> None:
    start = datetime(2026, 11, 23)
    horizon = 5

    train_records: list[tuple[pl.DataFrame, list[float]]] = []
    predict_records: list[pl.DataFrame] = []

    class RecordingModel(BaseEstimator):  # type: ignore[misc]
        def fit(self, x: pl.DataFrame, y: NDArray[np.float64]) -> Self:
            train_records.append((x.clone(), y.tolist()))
            return self

        def predict(self, x: pl.DataFrame) -> NDArray[np.float64]:
            predict_records.append(x.clone())
            return np.zeros(x.height, dtype=np.float64)

    def recording_factory(
        *,
        n_estimators: int = 5,
        num_leaves: int = 31,
        min_child_samples: int = 2,
    ) -> MLForecast:
        return MLForecast(
            models={"lightgbm": RecordingModel()},
            freq="1d",
            lags=[1, 7],
        )

    monkeypatch.setattr(lightgbm_module, "create_global_lightgbm", recording_factory)

    train = pl.DataFrame(
        {
            "series_id": [s for s in ("A", "B") for _ in range(35)],
            "timestamp": [start + timedelta(days=day) for _ in ("A", "B") for day in range(35)],
            "y": [float(day) for _ in ("A", "B") for day in range(35)],
            "is_imputed": [False] * 70,
        }
    )

    model = GlobalLightGBM(
        use_weekday=use_weekday,
        use_holidays=use_holidays,
    )
    model.fit(train, horizon=horizon)
    predictions = model.predict().sort("series_id", "timestamp")

    assert predictions.select("series_id", "timestamp").rows() == [
        (series, start + timedelta(days=35 + day))
        for series in ("A", "B")
        for day in range(horizon)
    ]
    assert len(train_records) == horizon
    assert len(predict_records) == horizon

    for features, targets in train_records:
        assert ("is_holiday" in features.columns) == use_holidays
        assert ("weekday" in features.columns) == use_weekday

        if use_holidays:
            assert features["is_holiday"].to_list() == [
                int((start + timedelta(days=int(target))).date() == datetime(2026, 12, 25).date())
                for target in targets
            ]

        if use_weekday:
            assert features["weekday"].to_list() == [
                (start + timedelta(days=int(target))).isoweekday() for target in targets
            ]

    for day, features in enumerate(predict_records):
        target_date = start + timedelta(days=35 + day)

        assert ("is_holiday" in features.columns) == use_holidays
        assert ("weekday" in features.columns) == use_weekday

        if use_holidays:
            assert (
                features["is_holiday"].to_list()
                == [int(target_date.date() == datetime(2027, 1, 1).date())] * 2
            )

        if use_weekday:
            assert features["weekday"].to_list() == [target_date.isoweekday()] * 2


@pytest.mark.parametrize(
    ("observed", "forecasts"),
    [(None, None), (pl.DataFrame(), None), (None, pl.DataFrame())],
)
def test_weather_features_require_both_tables(
    observed: pl.DataFrame | None,
    forecasts: pl.DataFrame | None,
) -> None:
    with pytest.raises(ValueError, match="weather"):
        GlobalLightGBM(
            observed_weather=observed,
            weather_forecasts=forecasts,
            weather_features=["temperature_mean_c"],
        )


def test_global_model_aligns_weather_with_target_dates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    start = datetime(2026, 1, 1)
    cutoff = start + timedelta(days=34)
    horizon = 2

    train_records: list[tuple[pl.DataFrame, list[float]]] = []
    predict_records: list[pl.DataFrame] = []

    class RecordingModel(BaseEstimator):  # type: ignore[misc]
        def fit(self, x: pl.DataFrame, y: NDArray[np.float64]) -> Self:
            train_records.append((x.clone(), y.tolist()))
            return self

        def predict(self, x: pl.DataFrame) -> NDArray[np.float64]:
            predict_records.append(x.clone())
            return np.zeros(x.height, dtype=np.float64)

    def recording_factory(
        *,
        n_estimators: int = 5,
        num_leaves: int = 31,
        min_child_samples: int = 2,
    ) -> MLForecast:
        return MLForecast(models={"lightgbm": RecordingModel()}, freq="1d", lags=[1, 7])

    monkeypatch.setattr(lightgbm_module, "create_global_lightgbm", recording_factory)

    train = pl.DataFrame(
        {
            "series_id": [s for s in ("A", "B") for _ in range(35)],
            "timestamp": [start + timedelta(days=d) for _ in ("A", "B") for d in range(35)],
            "y": [float(d) for _ in ("A", "B") for d in range(35)],
            "is_imputed": [False] * 70,
        }
    )
    observed = pl.DataFrame(
        {
            "timestamp": [start + timedelta(days=d) for d in range(35)],
            "temperature_mean_c": [100.0 + d for d in range(35)],
            "wind_speed_mean_kmh": [200.0 + d for d in range(35)],
        }
    )
    forecasts = pl.DataFrame(
        {
            "cutoff": [cutoff] * horizon,
            "timestamp": [cutoff + timedelta(days=d) for d in range(1, horizon + 1)],
            "temperature_mean_c": [1001.0, 1002.0],
            "wind_speed_mean_kmh": [2001.0, 2002.0],
        }
    )

    model = GlobalLightGBM(
        observed_weather=observed,
        weather_forecasts=forecasts,
        weather_features=["temperature_mean_c", "wind_speed_mean_kmh"],
    )
    model.fit(train, horizon=horizon)
    model.predict()

    assert len(train_records) == horizon
    for features, targets in train_records:
        assert features["temperature_mean_c"].to_list() == [100.0 + y for y in targets]
        assert features["wind_speed_mean_kmh"].to_list() == [200.0 + y for y in targets]

    assert len(predict_records) == horizon
    for day, features in enumerate(predict_records):
        assert features["temperature_mean_c"].to_list() == [1001.0 + day] * 2
        assert features["wind_speed_mean_kmh"].to_list() == [2001.0 + day] * 2


def test_global_lightgbm_predicts_with_weather_and_calendar() -> None:
    start = datetime(2026, 1, 1)
    cutoff = start + timedelta(days=34)

    train = pl.DataFrame(
        {
            "series_id": [s for s in ("A", "B") for _ in range(35)],
            "timestamp": [start + timedelta(days=d) for _ in ("A", "B") for d in range(35)],
            "y": [float(d % 7 + 10) for _ in ("A", "B") for d in range(35)],
            "is_imputed": [False] * 70,
        }
    )
    observed = pl.DataFrame(
        {
            "timestamp": [start + timedelta(days=d) for d in range(35)],
            "temperature_mean_c": [10.0] * 35,
            "wind_speed_mean_kmh": [8.0] * 35,
            "precipitation_sum_mm": [0.0] * 35,
        }
    )
    forecasts = pl.DataFrame(
        {
            "cutoff": [cutoff] * 2,
            "timestamp": [cutoff + timedelta(days=d) for d in (1, 2)],
            "temperature_mean_c": [11.0, 12.0],
            "wind_speed_mean_kmh": [9.0, 10.0],
            "precipitation_sum_mm": [0.0, 1.0],
        }
    )

    model = GlobalLightGBM(
        use_weekday=True,
        use_holidays=True,
        observed_weather=observed,
        weather_forecasts=forecasts,
        weather_features=[
            "temperature_mean_c",
            "wind_speed_mean_kmh",
            "precipitation_sum_mm",
        ],
    )
    model.fit(train, horizon=2)
    predictions = model.predict().sort("series_id", "timestamp")

    assert predictions.select("series_id", "timestamp").rows() == [
        (series, cutoff + timedelta(days=day)) for series in ("A", "B") for day in (1, 2)
    ]
    assert predictions["y_pred"].is_not_null().all()
    assert predictions["y_pred"].is_finite().all()
