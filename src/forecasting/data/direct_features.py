from datetime import datetime

import polars as pl


def build_direct_training_examples(
    data: pl.DataFrame,
    cutoff: datetime,
    horizon: int,
) -> pl.DataFrame:
    """Build direct forecasting examples from observed historical values."""
    if horizon < 1:
        raise ValueError("horizon must be at least 1")
    history = data.filter(pl.col("timestamp") <= cutoff)

    questions = history.with_columns(pl.lit(list(range(1, horizon + 1))).alias("horizon")).explode(
        "horizon"
    )

    questions = questions.rename({"timestamp": "origin"})
    questions = questions.with_columns(
        timestamp=pl.col("origin") + pl.duration(days=pl.col("horizon"))
    )

    questions = questions.filter(pl.col("timestamp") <= cutoff)
    targets = history.rename({"y": "y_target"})
    questions = questions.join(targets, on=["series_id", "timestamp"], how="inner").rename(
        {"y": "y_origin"}
    )
    lags = history.select(
        "series_id",
        (pl.col("timestamp") + pl.duration(days=1)).alias("origin"),
        pl.col("y").alias("y_lag_1"),
    )

    questions = questions.join(lags, on=["series_id", "origin"], how="left")

    return questions


def build_direct_prediction_examples(
    data: pl.DataFrame,
    cutoff: datetime,
    horizon: int,
) -> pl.DataFrame:
    """Build direct forecasting examples for the selected series."""
    if horizon < 1:
        raise ValueError("horizon must be at least 1")

    history = data.filter(pl.col("timestamp") <= cutoff)

    origins = history.filter(pl.col("timestamp") == cutoff)

    questions = (
        origins.with_columns(pl.lit(list(range(1, horizon + 1))).alias("horizon"))
        .explode("horizon")
        .rename({"timestamp": "origin", "y": "y_origin"})
    ).with_columns(timestamp=pl.col("origin") + pl.duration(days=pl.col("horizon")))

    lags = history.select(
        "series_id",
        (pl.col("timestamp") + pl.duration(days=1)).alias("origin"),
        pl.col("y").alias("y_lag_1"),
    )

    questions = questions.join(lags, on=["series_id", "origin"], how="left")

    return questions
