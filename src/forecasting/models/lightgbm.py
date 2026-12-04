import polars as pl
from lightgbm import LGBMRegressor
from mlforecast import MLForecast

from forecasting.data.calendar_features import add_french_holidays
from forecasting.data.prepare_series import fill_imputed_values_causally


def create_global_lightgbm(
    *, n_estimators: int = 5, num_leaves: int = 31, min_child_samples: int = 2
) -> MLForecast:
    """Create a global LightGBM forecaster."""
    if isinstance(n_estimators, bool) or not isinstance(n_estimators, int) or n_estimators < 1:
        raise ValueError("n_estimators must be a positive integer")
    if isinstance(num_leaves, bool) or not isinstance(num_leaves, int) or num_leaves < 2:
        raise ValueError("num_leaves must be an integer greater than or equal to 2")

    if (
        isinstance(min_child_samples, bool)
        or not isinstance(min_child_samples, int)
        or min_child_samples < 0
    ):
        raise ValueError("min_child_samples must be a non-negative integer")
    return MLForecast(
        models={
            "lightgbm": LGBMRegressor(
                n_estimators=n_estimators,
                num_leaves=num_leaves,
                min_child_samples=min_child_samples,
                random_state=0,
                n_jobs=1,
                verbosity=-1,
            )
        },
        freq="1d",
        lags=[1, 7],
    )


class GlobalLightGBM:
    """Adapt MLForecast to the global forecasting interface."""

    def __init__(
        self,
        *,
        n_estimators: int = 5,
        num_leaves: int = 31,
        min_child_samples: int = 2,
        use_weekday: bool = False,
        use_holidays: bool = False,
    ) -> None:
        self._model = create_global_lightgbm(
            n_estimators=n_estimators,
            num_leaves=num_leaves,
            min_child_samples=min_child_samples,
        )
        self._horizon: int | None = None
        self._use_weekday = use_weekday
        self._use_holidays = use_holidays

    def fit(self, train: pl.DataFrame, horizon: int) -> None:
        if horizon < 1:
            raise ValueError(f"horizon must be at least 1, got {horizon}")

        self._horizon = None

        causal_train = fill_imputed_values_causally(train)
        model_data = causal_train.select("series_id", "timestamp", "y")
        if self._use_weekday:
            model_data = model_data.with_columns(weekday=pl.col("timestamp").dt.weekday())
        if self._use_holidays:
            model_data = add_french_holidays(model_data)
            model_data = model_data.with_columns(pl.col("is_holiday").cast(pl.Int8))
        self._model.fit(
            model_data,
            id_col="series_id",
            time_col="timestamp",
            target_col="y",
            static_features=[],
            max_horizon=horizon,
        )
        self._horizon = horizon

    def predict(self) -> pl.DataFrame:
        if self._horizon is None:
            raise ValueError("model must be fitted before prediction")
        predictions: pl.DataFrame
        if self._use_weekday or self._use_holidays:
            future = self._model.make_future_dataframe(h=self._horizon)
            if self._use_weekday:
                future = future.with_columns(weekday=pl.col("timestamp").dt.weekday())
            if self._use_holidays:
                future = add_french_holidays(future)
                future = future.with_columns(pl.col("is_holiday").cast(pl.Int8))

            predictions = self._model.predict(h=self._horizon, X_df=future)
        else:
            predictions = self._model.predict(h=self._horizon)
        return predictions.select(
            "series_id",
            "timestamp",
            pl.col("lightgbm").alias("y_pred"),
        )
