import holidays
import numpy as np
import polars as pl
from numpy.typing import NDArray


def add_french_holidays(data: pl.DataFrame) -> pl.DataFrame:
    """Add an is_holiday indicator for French national holidays."""
    years = data.select(pl.col("timestamp").dt.year().unique().sort()).to_series()
    holiday_calendar = holidays.country_holidays("FR", years=years)
    holiday_day = list(holiday_calendar.keys())
    holiday_dates = pl.Series("timestamp", holiday_day, dtype=pl.Date)
    data = data.with_columns(
        is_holiday=pl.col("timestamp").dt.date().is_in(holiday_dates.implode())
    )
    return data


def french_holiday_exog(dates: pl.Series) -> NDArray[np.float64]:
    """Return one French holiday indicator per date."""
    data = pl.DataFrame({"timestamp": dates})
    date_holidays = add_french_holidays(data)
    holiday_flags = date_holidays["is_holiday"].cast(pl.Float64)
    return holiday_flags.to_numpy()
