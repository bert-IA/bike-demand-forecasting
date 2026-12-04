from typing import Protocol

import numpy as np
import polars as pl
from numpy.typing import NDArray


class ForecastModel(Protocol):
    """Interface for a local point forecasting model."""

    def fit(self, train: NDArray[np.float64]) -> None:
        """Fit the model using one series of training values."""
        ...

    def predict(self, horizon: int) -> NDArray[np.float64]:
        """Return one forecast per day in the horizon."""
        ...


class GlobalForecastModel(Protocol):
    """Interface for a global point forecasting model."""

    def fit(self, train: pl.DataFrame, horizon: int) -> None:
        """Fit on the selected series for the requested horizon."""
        ...

    def predict(self) -> pl.DataFrame:
        """Return forecasts with series_id, timestamp and y_pred columns."""
        ...


class ExogenousForecastModel(Protocol):
    """Interface for a local model using one exogenous variable."""

    def fit(
        self,
        train: NDArray[np.float64],
        *,
        exog: NDArray[np.float64],
    ) -> None: ...

    def predict(
        self,
        horizon: int,
        *,
        exog: NDArray[np.float64],
    ) -> NDArray[np.float64]: ...
