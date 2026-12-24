from datetime import datetime, timedelta

import polars as pl


def build_weather_for_cutoff(
    observed: pl.DataFrame,
    forecasts: pl.DataFrame,
    cutoff: datetime,
    horizon_days: int,
    columns: list[str],
) -> pl.DataFrame:
    """Return daily weather: observed up to the cutoff, forecast after it."""
    if not columns:
        raise ValueError("columns must not be empty")

    selected = ["timestamp", *columns]
    for name, table in (("observed", observed), ("forecasts", forecasts)):
        missing = [column for column in selected if column not in table.columns]
        if missing:
            raise ValueError(f"{name} is missing columns: {missing}")

    # Past: observations up to the cutoff only (no leakage from later days)
    observed_part = (
        observed.filter(pl.col("timestamp") <= cutoff)
        .select(selected)
        .with_columns(pl.lit("observed").alias("source"))
    )
    if observed_part.height == 0:
        raise ValueError("there are no observations")

    if observed_part["timestamp"].max() != cutoff:
        raise ValueError(f"observations must include the cutoff day: {cutoff}")

    # Future: the forecast issued for this cutoff only
    forecast_part = (
        forecasts.filter(pl.col("cutoff") == cutoff)
        .select(selected)
        .with_columns(pl.lit("forecast").alias("source"))
    )
    if forecast_part.height != horizon_days:
        raise ValueError(
            f"expected {horizon_days} forecast days for {cutoff}, got {forecast_part.height}"
        )

    if forecast_part["timestamp"].min() != cutoff + timedelta(days=1):
        raise ValueError("forecasts must start the day after the cutoff")

    result = pl.concat([observed_part, forecast_part]).sort("timestamp")

    # Every step must be exactly one day: no gap, no duplicate
    steps = result["timestamp"].diff().drop_nulls()
    if (steps != timedelta(days=1)).any():
        raise ValueError("timestamps must be consecutive days without duplicates")

    if result.select(columns).null_count().sum_horizontal().item() != 0:
        raise ValueError("weather columns must not contain null values")

    all_finite = result.select(pl.col(columns).is_finite().all()).row(0)
    if not all(all_finite):
        raise ValueError("weather columns must contain only finite values")

    return result
