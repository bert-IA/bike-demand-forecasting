from datetime import datetime

import numpy as np
import polars as pl

from forecasting.data.calendar_features import add_french_holidays, french_holiday_exog


def test_add_french_holidays_across_years() -> None:
    data = pl.DataFrame(
        {
            "timestamp": [
                datetime(2026, 1, 1, 12),
                datetime(2026, 5, 14),
                datetime(2026, 5, 15),
                datetime(2027, 1, 1),
            ],
            "series_id": ["A", "A", "B", "B"],
        }
    )

    result = add_french_holidays(data)

    assert result["timestamp"].to_list() == data["timestamp"].to_list()
    assert result["series_id"].to_list() == data["series_id"].to_list()
    assert result["is_holiday"].to_list() == [True, True, False, True]


def test_french_holiday_exog_preserves_date_order() -> None:
    dates = pl.Series(
        "timestamp",
        [
            datetime(2027, 1, 1),
            datetime(2026, 5, 15),
            datetime(2026, 5, 14, 12),
            datetime(2026, 1, 1),
            datetime(2027, 1, 1),
        ],
    )

    result = french_holiday_exog(dates)

    assert result.dtype == np.float64
    np.testing.assert_array_equal(result, [1.0, 0.0, 1.0, 1.0, 1.0])
