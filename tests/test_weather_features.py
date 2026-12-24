from datetime import datetime, timedelta

import polars as pl
import pytest

from forecasting.data.weather_features import build_weather_for_cutoff

CUTOFF = datetime(2026, 3, 23)
TEMPERATURE = "temperature_mean_c"
WIND = "wind_speed_mean_kmh"


def make_observed(first: datetime, days: int, value: float = 10.0) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "timestamp": [first + timedelta(days=i) for i in range(days)],
            TEMPERATURE: [value] * days,
            WIND: [5.0] * days,
        }
    )


def make_forecasts(cutoff: datetime, days: int, value: float = 20.0) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "cutoff": [cutoff] * days,
            "timestamp": [cutoff + timedelta(days=i + 1) for i in range(days)],
            TEMPERATURE: [value] * days,
            WIND: [8.0] * days,
            "n_hours": [24] * days,
        }
    )


def test_uses_observed_until_cutoff_then_forecast() -> None:
    result = build_weather_for_cutoff(
        make_observed(datetime(2026, 3, 20), 4), make_forecasts(CUTOFF, 3), CUTOFF, 3, [TEMPERATURE]
    )

    assert result.columns == ["timestamp", TEMPERATURE, "source"]
    assert result["source"].to_list() == ["observed"] * 4 + ["forecast"] * 3
    assert result[TEMPERATURE].to_list() == [10.0] * 4 + [20.0] * 3


def test_returns_every_requested_column() -> None:
    result = build_weather_for_cutoff(
        make_observed(datetime(2026, 3, 20), 4),
        make_forecasts(CUTOFF, 3),
        CUTOFF,
        3,
        [TEMPERATURE, WIND],
    )

    assert result.columns == ["timestamp", TEMPERATURE, WIND, "source"]
    assert result[WIND].to_list() == [5.0] * 4 + [8.0] * 3


def test_ignores_observations_after_cutoff() -> None:
    result = build_weather_for_cutoff(
        make_observed(datetime(2026, 3, 20), 10, value=99.0),
        make_forecasts(CUTOFF, 3),
        CUTOFF,
        3,
        [TEMPERATURE],
    )

    after = result.filter(pl.col("timestamp") > CUTOFF)
    assert after[TEMPERATURE].to_list() == [20.0] * 3
    assert set(after["source"].to_list()) == {"forecast"}


def test_keeps_only_requested_cutoff() -> None:
    forecasts = pl.concat(
        [make_forecasts(CUTOFF, 3), make_forecasts(datetime(2026, 4, 6), 3, value=-5.0)]
    )
    result = build_weather_for_cutoff(
        make_observed(datetime(2026, 3, 20), 4), forecasts, CUTOFF, 3, [TEMPERATURE]
    )

    assert result.height == 7
    assert -5.0 not in result[TEMPERATURE].to_list()


def test_result_is_daily_and_sorted() -> None:
    result = build_weather_for_cutoff(
        make_observed(datetime(2026, 3, 20), 4), make_forecasts(CUTOFF, 3), CUTOFF, 3, [TEMPERATURE]
    )

    assert result["timestamp"].is_sorted()
    assert result["timestamp"].diff().drop_nulls().unique().to_list() == [timedelta(days=1)]


def test_missing_cutoff_raises() -> None:
    with pytest.raises(ValueError, match="forecast days"):
        build_weather_for_cutoff(
            make_observed(datetime(2026, 3, 20), 4),
            make_forecasts(datetime(2026, 4, 6), 3),
            CUTOFF,
            3,
            [TEMPERATURE],
        )


def test_wrong_forecast_length_raises() -> None:
    with pytest.raises(ValueError, match="forecast days"):
        build_weather_for_cutoff(
            make_observed(datetime(2026, 3, 20), 4),
            make_forecasts(CUTOFF, 2),
            CUTOFF,
            3,
            [TEMPERATURE],
        )


def test_gap_in_observations_raises() -> None:
    with_gap = make_observed(datetime(2026, 3, 20), 4).filter(
        pl.col("timestamp") != datetime(2026, 3, 21)
    )
    with pytest.raises(ValueError, match="consecutive"):
        build_weather_for_cutoff(with_gap, make_forecasts(CUTOFF, 3), CUTOFF, 3, [TEMPERATURE])


def test_null_weather_value_raises() -> None:
    observed = make_observed(datetime(2026, 3, 20), 4).with_columns(
        pl.when(pl.col("timestamp") == datetime(2026, 3, 21))
        .then(None)
        .otherwise(pl.col(TEMPERATURE))
        .alias(TEMPERATURE)
    )
    with pytest.raises(ValueError, match="null"):
        build_weather_for_cutoff(observed, make_forecasts(CUTOFF, 3), CUTOFF, 3, [TEMPERATURE])


def test_missing_column_raises() -> None:
    with pytest.raises(ValueError, match="missing columns"):
        build_weather_for_cutoff(
            make_observed(datetime(2026, 3, 20), 4),
            make_forecasts(CUTOFF, 3),
            CUTOFF,
            3,
            ["precipitation_sum_mm"],
        )


def test_empty_columns_raises() -> None:
    with pytest.raises(ValueError, match="columns"):
        build_weather_for_cutoff(
            make_observed(datetime(2026, 3, 20), 4), make_forecasts(CUTOFF, 3), CUTOFF, 3, []
        )


def test_missing_observations_raises() -> None:
    observed = make_observed(datetime(2026, 3, 20), 4).head(0)
    forecasts = make_forecasts(CUTOFF, 3)

    with pytest.raises(ValueError, match="no observations"):
        build_weather_for_cutoff(
            observed,
            forecasts,
            CUTOFF,
            3,
            [TEMPERATURE],
        )


def test_missing_observation_on_cutoff_raises() -> None:
    observed = make_observed(datetime(2026, 3, 20), 3)
    forecasts = make_forecasts(CUTOFF - timedelta(days=1), 3).with_columns(
        pl.lit(CUTOFF).alias("cutoff")
    )

    with pytest.raises(ValueError):
        build_weather_for_cutoff(observed, forecasts, CUTOFF, 3, [TEMPERATURE])


def test_forecasts_before_cutoff_raise() -> None:
    observed = make_observed(CUTOFF, 1)
    forecasts = make_forecasts(CUTOFF - timedelta(days=4), 3).with_columns(
        pl.lit(CUTOFF).alias("cutoff")
    )

    with pytest.raises(ValueError):
        build_weather_for_cutoff(observed, forecasts, CUTOFF, 3, [TEMPERATURE])


def test_nan_weather_value_raises() -> None:
    observed = make_observed(datetime(2026, 3, 20), 4)
    forecasts = make_forecasts(CUTOFF, 3).with_columns(pl.lit(float("nan")).alias(TEMPERATURE))

    with pytest.raises(ValueError):
        build_weather_for_cutoff(observed, forecasts, CUTOFF, 3, [TEMPERATURE])
