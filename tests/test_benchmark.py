from collections.abc import Callable
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandera
import polars as pl
import pytest
from numpy.typing import NDArray

import forecasting.evaluation.benchmark as benchmark_module
from forecasting.evaluation.backtest import (
    attach_actuals_to_forecasts,
    evaluate_scaled_metrics_by_series,
    evaluate_wape_by_series,
)
from forecasting.evaluation.benchmark import (
    build_cutoffs,
    cutoffs_to_datetimes,
    evaluate_validation_forecasts,
    get_config_date,
    get_data_input_path,
    get_experiment_name,
    get_positive_int,
    get_validation_cutoffs,
    get_validation_data,
    get_validation_section,
    load_benchmark_config,
    load_benchmark_data,
    parse_benchmark_config,
    parse_lightgbm_config,
    parse_sarima_config,
    parse_validation_config,
    run_benchmark,
    run_exogenous_model_benchmark,
    run_global_model_benchmark,
    run_global_validation_backtest,
    run_model_benchmark,
    run_models_benchmark,
    run_validation_backtest,
    run_validation_exogenous_backtest,
    validate_comparison_perimeter,
    validate_comparison_references,
    validate_validation_window,
)
from forecasting.models.exponential_smoothing import SeasonalExponentialSmoothing
from forecasting.models.holt_winters import DampedHoltWinters
from forecasting.models.last_value import LastValueNaive
from forecasting.models.lightgbm import GlobalLightGBM
from forecasting.models.protocol import ExogenousForecastModel, ForecastModel
from forecasting.models.sarima import SeasonalARIMA
from forecasting.models.seasonal_naive import SeasonalNaive


def test_load_benchmark_config_reads_mapping(tmp_path: Path) -> None:
    config_file = tmp_path / "benchmark.yaml"
    config_file.write_text(
        "experiment:\n  name: bike-validation-14d\n",
        encoding="utf-8",
    )

    result = load_benchmark_config(config_file)

    assert result == {"experiment": {"name": "bike-validation-14d"}}


@pytest.mark.parametrize("content", ["", "- first\n- second\n", "42\n"])
def test_load_benchmark_config_rejects_non_mapping(
    tmp_path: Path,
    content: str,
) -> None:
    config_file = tmp_path / "benchmark.yaml"
    config_file.write_text(content, encoding="utf-8")

    with pytest.raises(ValueError, match="mapping"):
        load_benchmark_config(config_file)


def test_load_benchmark_config_rejects_non_string_root_key(tmp_path: Path) -> None:
    config_file = tmp_path / "benchmark.yaml"
    config_file.write_text("42: value\n", encoding="utf-8")

    with pytest.raises(ValueError, match="keys must be strings"):
        load_benchmark_config(config_file)


def test_get_validation_section_returns_mapping() -> None:
    config: dict[str, object] = {"validation": {"horizon_days": 14}}

    result = get_validation_section(config)

    assert result == {"horizon_days": 14}


@pytest.mark.parametrize(
    "config",
    [
        {},
        {"validation": None},
        {"validation": 14},
        {"validation": ["not", "a", "mapping"]},
        {"validation": {42: "invalid key"}},
    ],
)
def test_get_validation_section_rejects_invalid_mapping(
    config: dict[str, object],
) -> None:
    with pytest.raises(ValueError, match="validation"):
        get_validation_section(config)


@pytest.mark.parametrize("name", ["horizon_days", "step_days"])
def test_get_positive_int_accepts_positive_integer(name: str) -> None:
    section: dict[str, object] = {name: 14}

    assert get_positive_int(section, name) == 14


@pytest.mark.parametrize("value", [0, -1, 2.5, "14", True, False, None])
def test_get_positive_int_rejects_invalid_value(value: object) -> None:
    section: dict[str, object] = {"horizon_days": value}

    with pytest.raises(ValueError, match="horizon_days"):
        get_positive_int(section, "horizon_days")


def test_get_positive_int_rejects_missing_parameter() -> None:
    section: dict[str, object] = {}

    with pytest.raises(ValueError, match="horizon_days"):
        get_positive_int(section, "horizon_days")


@pytest.mark.parametrize(
    ("name", "text", "expected"),
    [
        ("first_cutoff", "2026-03-23", date(2026, 3, 23)),
        ("last_cutoff", "2026-09-07", date(2026, 9, 7)),
        ("test_start", "2026-09-22", date(2026, 9, 22)),
    ],
)
def test_get_config_date_accepts_iso_date(
    name: str,
    text: str,
    expected: date,
) -> None:
    section: dict[str, object] = {name: text}

    assert get_config_date(section, name) == expected


@pytest.mark.parametrize(
    "value",
    [
        None,
        20260323,
        True,
        date(2026, 3, 23),
        "",
        "23-03-2026",
        "20260323",
        "2026-3-23",
        "2026-02-30",
        "2026-03-23T12:00:00",
    ],
)
def test_get_config_date_rejects_invalid_value(value: object) -> None:
    section: dict[str, object] = {"first_cutoff": value}

    with pytest.raises(ValueError, match="first_cutoff"):
        get_config_date(section, "first_cutoff")


def test_get_config_date_rejects_missing_parameter() -> None:
    section: dict[str, object] = {}

    with pytest.raises(ValueError, match="first_cutoff"):
        get_config_date(section, "first_cutoff")


def test_validate_validation_window_accepts_safe_window() -> None:
    validate_validation_window(
        first_cutoff=date(2026, 3, 23),
        last_cutoff=date(2026, 9, 7),
        horizon_days=14,
        test_start=date(2026, 9, 22),
    )


def test_validate_validation_window_rejects_reversed_cutoffs() -> None:
    with pytest.raises(ValueError, match="first_cutoff"):
        validate_validation_window(
            first_cutoff=date(2026, 9, 7),
            last_cutoff=date(2026, 3, 23),
            horizon_days=14,
            test_start=date(2026, 9, 22),
        )


@pytest.mark.parametrize(
    "test_start",
    [date(2026, 9, 21), date(2026, 9, 20)],
)
def test_validate_validation_window_rejects_overlap_with_test(
    test_start: date,
) -> None:
    with pytest.raises(ValueError, match="test"):
        validate_validation_window(
            first_cutoff=date(2026, 3, 23),
            last_cutoff=date(2026, 9, 7),
            horizon_days=14,
            test_start=test_start,
        )


def test_build_cutoffs_returns_regular_dates() -> None:
    result = build_cutoffs(
        first_cutoff=date(2026, 3, 1),
        last_cutoff=date(2026, 3, 15),
        step_days=7,
    )

    assert result == [
        date(2026, 3, 1),
        date(2026, 3, 8),
        date(2026, 3, 15),
    ]


def test_build_cutoffs_matches_bike_validation_dates() -> None:
    result = build_cutoffs(
        first_cutoff=date(2026, 3, 23),
        last_cutoff=date(2026, 9, 7),
        step_days=14,
    )

    assert len(result) == 13
    assert result[0] == date(2026, 3, 23)
    assert result[1] == date(2026, 4, 6)
    assert result[-1] == date(2026, 9, 7)


def test_build_cutoffs_accepts_a_single_cutoff() -> None:
    result = build_cutoffs(
        first_cutoff=date(2026, 3, 23),
        last_cutoff=date(2026, 3, 23),
        step_days=14,
    )

    assert result == [date(2026, 3, 23)]


def test_build_cutoffs_rejects_reversed_dates() -> None:
    with pytest.raises(ValueError, match="first_cutoff"):
        build_cutoffs(
            first_cutoff=date(2026, 9, 7),
            last_cutoff=date(2026, 3, 23),
            step_days=14,
        )


def test_build_cutoffs_rejects_unaligned_last_cutoff() -> None:
    with pytest.raises(ValueError, match="last_cutoff"):
        build_cutoffs(
            first_cutoff=date(2026, 3, 1),
            last_cutoff=date(2026, 3, 20),
            step_days=7,
        )


@pytest.mark.parametrize("step_days", [0, -1, True, False])
def test_build_cutoffs_rejects_invalid_step(step_days: int) -> None:
    with pytest.raises(ValueError, match="step_days"):
        build_cutoffs(
            first_cutoff=date(2026, 3, 1),
            last_cutoff=date(2026, 3, 15),
            step_days=step_days,
        )


def test_build_cutoffs_rejects_float_step() -> None:
    with pytest.raises(ValueError, match="step_days"):
        build_cutoffs(
            first_cutoff=date(2026, 3, 1),
            last_cutoff=date(2026, 3, 15),
            step_days=2.5,  # type: ignore[arg-type]
        )


def test_build_cutoffs_accepts_maximum_date_as_last_cutoff() -> None:
    result = build_cutoffs(
        first_cutoff=date(9999, 12, 30),
        last_cutoff=date.max,
        step_days=1,
    )

    assert result == [date(9999, 12, 30), date.max]


def test_get_validation_cutoffs_from_yaml(tmp_path: Path) -> None:
    config_file = tmp_path / "benchmark.yaml"
    config_file.write_text(
        "validation:\n"
        '  train_start: "2025-09-25"\n'
        "  initial_train_days: 180\n"
        '  first_cutoff: "2026-03-23"\n'
        '  last_cutoff: "2026-09-07"\n'
        "  horizon_days: 14\n"
        "  step_days: 14\n"
        '  test_start: "2026-09-22"\n',
        encoding="utf-8",
    )

    config = load_benchmark_config(config_file)
    result = get_validation_cutoffs(config)
    assert len(result) == 13
    assert result[0] == date(2026, 3, 23)
    assert result[-1] == date(2026, 9, 7)


def test_get_validation_cutoffs_rejects_missing_section() -> None:
    config: dict[str, object] = {}

    with pytest.raises(ValueError, match="validation"):
        get_validation_cutoffs(config)


@pytest.mark.parametrize(
    ("name", "value", "error_message"),
    [
        ("train_start", "2026-03-24", "train_start"),
        ("initial_train_days", 0, "initial_train_days"),
        ("first_cutoff", "2026-02-30", "first_cutoff"),
        ("horizon_days", 0, "horizon_days"),
        ("step_days", 0, "step_days"),
        ("last_cutoff", "2026-03-01", "first_cutoff"),
        ("last_cutoff", "2026-09-06", "last_cutoff"),
        ("test_start", "2026-09-21", "test_start"),
    ],
)
def test_get_validation_cutoffs_rejects_invalid_config(
    name: str,
    value: object,
    error_message: str,
) -> None:
    section: dict[str, object] = {
        "train_start": "2025-09-25",
        "initial_train_days": 180,
        "first_cutoff": "2026-03-23",
        "last_cutoff": "2026-09-07",
        "horizon_days": 14,
        "step_days": 14,
        "test_start": "2026-09-22",
    }
    section[name] = value
    config: dict[str, object] = {"validation": section}

    with pytest.raises(ValueError, match=error_message):
        get_validation_cutoffs(config)


def test_parse_validation_config_returns_validated_parameters() -> None:
    config: dict[str, object] = {
        "validation": {
            "train_start": "2025-09-25",
            "initial_train_days": 180,
            "first_cutoff": "2026-03-23",
            "last_cutoff": "2026-09-07",
            "horizon_days": 14,
            "step_days": 14,
            "test_start": "2026-09-22",
        }
    }

    result = parse_validation_config(config)

    assert result.train_start == date(2025, 9, 25)
    assert result.initial_train_days == 180
    assert result.first_cutoff == date(2026, 3, 23)
    assert result.last_cutoff == date(2026, 9, 7)
    assert result.horizon_days == 14
    assert result.step_days == 14
    assert result.test_start == date(2026, 9, 22)
    assert len(result.cutoffs) == 13
    assert result.cutoffs[0] == result.first_cutoff
    assert result.cutoffs[-1] == result.last_cutoff


def test_parse_validation_config_rejects_overlap_with_test() -> None:
    config: dict[str, object] = {
        "validation": {
            "train_start": "2025-09-25",
            "initial_train_days": 180,
            "first_cutoff": "2026-03-23",
            "last_cutoff": "2026-09-07",
            "horizon_days": 14,
            "step_days": 14,
            "test_start": "2026-09-21",
        }
    }

    with pytest.raises(ValueError, match="test_start"):
        parse_validation_config(config)


def test_cutoffs_to_datetimes_returns_midnight_datetimes() -> None:
    cutoffs = (date(2026, 3, 23), date(2026, 4, 6))

    result = cutoffs_to_datetimes(cutoffs)

    assert result == [
        datetime(2026, 3, 23, 0, 0),
        datetime(2026, 4, 6, 0, 0),
    ]
    assert all(value.tzinfo is None for value in result)


def test_cutoffs_to_datetimes_accepts_empty_tuple() -> None:
    assert cutoffs_to_datetimes(()) == []


def test_get_experiment_name_returns_name() -> None:
    config: dict[str, object] = {"experiment": {"name": "bike-validation-14d"}}

    assert get_experiment_name(config) == "bike-validation-14d"


@pytest.mark.parametrize(
    "config",
    [
        {},
        {"experiment": None},
        {"experiment": "not a mapping"},
        {"experiment": {}},
        {"experiment": {"name": 42}},
        {"experiment": {"name": ""}},
        {"experiment": {"name": "   "}},
    ],
)
def test_get_experiment_name_rejects_invalid_config(
    config: dict[str, object],
) -> None:
    with pytest.raises(ValueError, match="experiment"):
        get_experiment_name(config)


def test_get_data_input_path_returns_path() -> None:
    config: dict[str, object] = {"data": {"input_path": "data/processed/bike_daily.parquet"}}

    assert get_data_input_path(config) == "data/processed/bike_daily.parquet"


@pytest.mark.parametrize(
    "config",
    [
        {},
        {"data": None},
        {"data": "not a mapping"},
        {"data": {}},
        {"data": {"input_path": 42}},
        {"data": {"input_path": ""}},
        {"data": {"input_path": "   "}},
    ],
)
def test_get_data_input_path_rejects_invalid_config(
    config: dict[str, object],
) -> None:
    with pytest.raises(ValueError, match="data"):
        get_data_input_path(config)


def test_parse_benchmark_config_returns_settings() -> None:
    config: dict[str, object] = {
        "experiment": {"name": "bike-validation-14d"},
        "data": {"input_path": "data/processed/bike_daily.parquet"},
        "validation": {
            "train_start": "2025-09-25",
            "initial_train_days": 180,
            "first_cutoff": "2026-03-23",
            "last_cutoff": "2026-09-07",
            "horizon_days": 14,
            "step_days": 14,
            "test_start": "2026-09-22",
        },
    }

    result = parse_benchmark_config(config)

    assert result.experiment_name == "bike-validation-14d"
    assert result.input_path == "data/processed/bike_daily.parquet"
    assert result.validation.horizon_days == 14
    assert len(result.validation.cutoffs) == 13


def test_parse_benchmark_config_rejects_missing_data() -> None:
    config: dict[str, object] = {
        "experiment": {"name": "bike-validation-14d"},
        "validation": {
            "train_start": "2025-09-25",
            "initial_train_days": 180,
            "first_cutoff": "2026-03-23",
            "last_cutoff": "2026-09-07",
            "horizon_days": 14,
            "step_days": 14,
            "test_start": "2026-09-22",
        },
    }

    with pytest.raises(ValueError, match="data"):
        parse_benchmark_config(config)


def test_load_benchmark_data_reads_relative_path(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir()

    expected = pl.DataFrame(
        {
            "series_id": ["counter-1"],
            "timestamp": [datetime(2026, 3, 23)],
            "y": [42.0],
        }
    )
    expected.write_parquet(data_dir / "bike.parquet")

    result = load_benchmark_data(tmp_path, "data/bike.parquet")

    assert result.equals(expected)


def test_load_benchmark_data_rejects_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="missing.parquet"):
        load_benchmark_data(tmp_path, "data/missing.parquet")


def test_load_benchmark_data_rejects_relative_project_root() -> None:
    with pytest.raises(ValueError, match="project_root"):
        load_benchmark_data(Path("relative/project"), "data/bike.parquet")


def test_load_benchmark_data_rejects_negative_counts(tmp_path: Path) -> None:
    data = pl.DataFrame(
        {
            "series_id": ["counter-1"],
            "timestamp": [datetime(2026, 3, 23)],
            "y": [-1.0],
        }
    )
    data.write_parquet(tmp_path / "invalid.parquet")

    with pytest.raises(pandera.errors.SchemaError):
        load_benchmark_data(tmp_path, "invalid.parquet")


def test_get_validation_data_respects_date_boundaries() -> None:
    data = pl.DataFrame(
        {
            "series_id": ["counter-1"] * 4,
            "timestamp": [
                datetime(2026, 9, 20),
                datetime(2026, 9, 21),
                datetime(2026, 9, 22),
                datetime(2026, 9, 23),
            ],
            "y": [10.0, 12.0, 14.0, 100.0],
        }
    )

    result = get_validation_data(
        data,
        train_start=date(2026, 9, 21),
        test_start=date(2026, 9, 23),
    )

    assert result["timestamp"].to_list() == [
        datetime(2026, 9, 21),
        datetime(2026, 9, 22),
    ]
    assert result["y"].to_list() == [12.0, 14.0]


@pytest.mark.parametrize("train_start", ["2026-03-20", "2026-03-21"])
def test_parse_validation_config_accepts_sufficient_train_window(
    train_start: str,
) -> None:
    config: dict[str, object] = {
        "validation": {
            "train_start": train_start,
            "initial_train_days": 3,
            "first_cutoff": "2026-03-23",
            "last_cutoff": "2026-03-23",
            "horizon_days": 1,
            "step_days": 1,
            "test_start": "2026-03-25",
        }
    }

    result = parse_validation_config(config)

    assert result.initial_train_days == 3


def test_parse_validation_config_rejects_short_train_window() -> None:
    config: dict[str, object] = {
        "validation": {
            "train_start": "2026-03-22",
            "initial_train_days": 3,
            "first_cutoff": "2026-03-23",
            "last_cutoff": "2026-03-23",
            "horizon_days": 1,
            "step_days": 1,
            "test_start": "2026-03-25",
        }
    }

    with pytest.raises(ValueError, match="initial_train_days"):
        parse_validation_config(config)


def test_run_validation_backtest_uses_configured_training_window() -> None:
    config: dict[str, object] = {
        "validation": {
            "train_start": "2026-03-16",
            "initial_train_days": 8,
            "first_cutoff": "2026-03-23",
            "last_cutoff": "2026-03-23",
            "horizon_days": 1,
            "step_days": 1,
            "test_start": "2026-03-25",
        }
    }
    validation = parse_validation_config(config)

    data = pl.DataFrame(
        {
            "series_id": ["A"] * 11,
            "timestamp": [datetime(2026, 3, day) for day in range(15, 26)],
            "y": [99.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 50.0, 100.0],
        }
    )
    trained_values: list[list[float]] = []

    class FakeModel:
        def fit(self, train: NDArray[np.float64]) -> None:
            trained_values.append(train.tolist())

        def predict(self, horizon: int) -> NDArray[np.float64]:
            return np.full(horizon, 8.0, dtype=np.float64)

    reports, forecasts, references = run_validation_backtest(data, validation, FakeModel)

    validation_data = get_validation_data(data, validation.train_start, validation.test_start)
    evaluation = attach_actuals_to_forecasts(forecasts, validation_data)

    wape_scores = evaluate_wape_by_series(evaluation)
    scaled_scores = evaluate_scaled_metrics_by_series(evaluation, references)

    assert reports["eligible"].item() is True
    assert trained_values == [[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]]
    assert forecasts["timestamp"].to_list() == [datetime(2026, 3, 24)]
    assert forecasts["y_pred"].to_list() == [8.0]

    assert wape_scores["wape"].item() == pytest.approx(0.84)
    assert scaled_scores["mase"].item() == pytest.approx(6.0)


def test_run_validation_backtest_with_seasonal_naive() -> None:
    config: dict[str, object] = {
        "validation": {
            "train_start": "2026-03-16",
            "initial_train_days": 8,
            "first_cutoff": "2026-03-23",
            "last_cutoff": "2026-03-23",
            "horizon_days": 1,
            "step_days": 1,
            "test_start": "2026-03-25",
        }
    }
    validation = parse_validation_config(config)

    data = pl.DataFrame(
        {
            "series_id": ["A"] * 9,
            "timestamp": [datetime(2026, 3, day) for day in range(16, 25)],
            "y": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 50.0],
        }
    )

    reports, forecasts, references = run_validation_backtest(
        data,
        validation,
        lambda: SeasonalNaive(season_length=7),
    )

    evaluation, wape_scores, scaled_scores = evaluate_validation_forecasts(
        data, validation, forecasts, references
    )

    assert reports["eligible"].item() is True
    assert forecasts["y_pred"].item() == pytest.approx(2.0)
    assert evaluation["y_true"].item() == 50.0
    assert wape_scores["wape"].item() == pytest.approx(0.96)
    assert scaled_scores["mase"].item() == pytest.approx(48 / 7)

    result = run_model_benchmark(
        data,
        validation,
        lambda: SeasonalNaive(season_length=7),
    )

    assert result.forecasts["y_pred"].item() == pytest.approx(2.0)
    assert result.evaluation["y_true"].item() == 50.0
    assert result.wape_scores["wape"].item() == pytest.approx(0.96)
    assert result.scaled_scores["mase"].item() == pytest.approx(48 / 7)


def test_run_models_benchmark_returns_results_by_model() -> None:
    config: dict[str, object] = {
        "validation": {
            "train_start": "2026-03-16",
            "initial_train_days": 8,
            "first_cutoff": "2026-03-23",
            "last_cutoff": "2026-03-23",
            "horizon_days": 1,
            "step_days": 1,
            "test_start": "2026-03-25",
        }
    }
    validation = parse_validation_config(config)

    data = pl.DataFrame(
        {
            "series_id": ["A"] * 9,
            "timestamp": [datetime(2026, 3, day) for day in range(16, 25)],
            "y": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 50.0],
        }
    )

    models: dict[str, Callable[[], ForecastModel]] = {
        "seasonal_7": lambda: SeasonalNaive(season_length=7),
        "seasonal_3": lambda: SeasonalNaive(season_length=3),
        "last_value": LastValueNaive,
    }

    results = run_models_benchmark(data, validation, models)

    assert set(results) == {"seasonal_7", "seasonal_3", "last_value"}
    assert results["last_value"].forecasts["y_pred"].item() == pytest.approx(8.0)
    assert results["seasonal_7"].forecasts["y_pred"].item() == pytest.approx(2.0)
    assert results["seasonal_3"].forecasts["y_pred"].item() == pytest.approx(6.0)


def test_run_models_benchmark_with_baseline_models() -> None:
    start = datetime(2026, 1, 1)
    cutoff = start + timedelta(days=179)

    config: dict[str, object] = {
        "validation": {
            "train_start": start.date().isoformat(),
            "initial_train_days": 180,
            "first_cutoff": cutoff.date().isoformat(),
            "last_cutoff": cutoff.date().isoformat(),
            "horizon_days": 1,
            "step_days": 1,
            "test_start": (cutoff + timedelta(days=2)).date().isoformat(),
        }
    }
    validation = parse_validation_config(config)

    data = pl.DataFrame(
        {
            "series_id": ["A"] * 181,
            "timestamp": [start + timedelta(days=day) for day in range(181)],
            "y": [100.0 + (day % 7) * 10.0 + day * 0.01 for day in range(181)],
        }
    )

    models: dict[str, Callable[[], ForecastModel]] = {
        "last_value": LastValueNaive,
        "seasonal_naive": lambda: SeasonalNaive(season_length=7),
        "exponential_smoothing": lambda: SeasonalExponentialSmoothing(season_length=7),
        "holt_winters_damped": lambda: DampedHoltWinters(season_length=7),
    }

    results = run_models_benchmark(data, validation, models)

    assert set(results) == set(models)
    for result in results.values():
        assert result.reports["eligible"].item() is True
        assert result.forecasts.height == 1
        assert result.forecasts["y_pred"].is_finite().all()
        assert result.scaled_scores["mase_status"].item() == "ok"


def test_run_benchmark_loads_config_and_data(tmp_path: Path) -> None:
    data = pl.DataFrame(
        {
            "series_id": ["A"] * 9,
            "timestamp": [datetime(2026, 3, day) for day in range(16, 25)],
            "y": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 50.0],
        }
    )
    data.write_parquet(tmp_path / "data.parquet")

    config_path = tmp_path / "benchmark.yaml"
    config_path.write_text(
        "experiment:\n"
        "  name: test-benchmark\n"
        "data:\n"
        "  input_path: data.parquet\n"
        "validation:\n"
        '  train_start: "2026-03-16"\n'
        "  initial_train_days: 8\n"
        '  first_cutoff: "2026-03-23"\n'
        '  last_cutoff: "2026-03-23"\n'
        "  horizon_days: 1\n"
        "  step_days: 1\n"
        '  test_start: "2026-03-25"\n',
        encoding="utf-8",
    )

    config_load = load_benchmark_config(config_path)
    config = parse_benchmark_config(config_load)

    data = load_benchmark_data(tmp_path, config.input_path)

    models: dict[str, Callable[[], ForecastModel]] = {
        "last_value": LastValueNaive,
    }

    config_returned, results = run_benchmark(config, data, models)

    assert config_returned.experiment_name == "test-benchmark"
    assert results["last_value"].wape_scores["wape"].item() == pytest.approx(0.84)
    assert results["last_value"].forecasts["y_pred"].item() == pytest.approx(8.0)


@pytest.fixture
def comparison_evaluation() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "series_id": ["A", "A"],
            "cutoff": [datetime(2026, 3, 23)] * 2,
            "timestamp": [datetime(2026, 3, 24), datetime(2026, 3, 25)],
            "y_true": [10.0, None],
            "is_evaluable": [True, False],
            "y_pred": [9.0, 9.0],
        }
    )


def test_comparison_accepts_different_order_and_predictions(
    comparison_evaluation: pl.DataFrame,
) -> None:
    other = comparison_evaluation.reverse().with_columns(pl.lit(42.0).alias("y_pred"))

    validate_comparison_perimeter({"first": comparison_evaluation, "second": other})


def test_comparison_rejects_different_forecast_dates(
    comparison_evaluation: pl.DataFrame,
) -> None:
    other = comparison_evaluation.with_columns(
        (pl.col("timestamp") + pl.duration(days=1)).alias("timestamp")
    )

    with pytest.raises(ValueError):
        validate_comparison_perimeter({"first": comparison_evaluation, "second": other})


def test_comparison_rejects_different_actuals(
    comparison_evaluation: pl.DataFrame,
) -> None:
    other = comparison_evaluation.with_columns(pl.lit(42.0).alias("y_true"))

    with pytest.raises(ValueError):
        validate_comparison_perimeter({"first": comparison_evaluation, "second": other})


def test_comparison_rejects_duplicate_keys(
    comparison_evaluation: pl.DataFrame,
) -> None:
    duplicate = pl.concat([comparison_evaluation, comparison_evaluation.head(1)])

    with pytest.raises(ValueError):
        validate_comparison_perimeter({"first": duplicate, "second": duplicate})


def test_run_models_benchmark_rejects_different_perimeters(
    monkeypatch: pytest.MonkeyPatch,
    comparison_evaluation: pl.DataFrame,
) -> None:
    import forecasting.evaluation.benchmark as benchmark_module

    config: dict[str, object] = {
        "validation": {
            "train_start": "2026-03-16",
            "initial_train_days": 8,
            "first_cutoff": "2026-03-23",
            "last_cutoff": "2026-03-23",
            "horizon_days": 1,
            "step_days": 1,
            "test_start": "2026-03-25",
        }
    }
    validation = parse_validation_config(config)

    different_evaluation = comparison_evaluation.with_columns(
        (pl.col("timestamp") + pl.duration(days=1)).alias("timestamp")
    )

    def make_result(evaluation: pl.DataFrame) -> benchmark_module.ModelBenchmarkResult:
        return benchmark_module.ModelBenchmarkResult(
            reports=pl.DataFrame(),
            forecasts=pl.DataFrame(),
            references=pl.DataFrame(),
            evaluation=evaluation,
            wape_scores=pl.DataFrame(),
            scaled_scores=pl.DataFrame(),
        )

    fake_results = iter(
        [
            make_result(comparison_evaluation),
            make_result(different_evaluation),
        ]
    )

    def fake_run_model_benchmark(
        data: pl.DataFrame,
        validation: benchmark_module.ValidationConfig,
        model_factory: Callable[[], ForecastModel],
    ) -> benchmark_module.ModelBenchmarkResult:
        return next(fake_results)

    monkeypatch.setattr(
        benchmark_module,
        "run_model_benchmark",
        fake_run_model_benchmark,
    )

    models: dict[str, Callable[[], ForecastModel]] = {
        "first": LastValueNaive,
        "second": LastValueNaive,
    }

    with pytest.raises(ValueError, match="Evaluation perimeter differs.*second"):
        run_models_benchmark(pl.DataFrame(), validation, models)


@pytest.fixture
def comparison_references() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "series_id": ["A", "B"],
            "cutoff": [datetime(2026, 3, 23)] * 2,
            "season_length": [7, 7],
            "naive_mae": [10.0, 20.0],
            "naive_mse": [120.0, 450.0],
            "reference_status": ["ok", "ok"],
        }
    )


def test_comparison_references_accepts_different_order(
    comparison_references: pl.DataFrame,
) -> None:
    other = comparison_references.reverse()

    validate_comparison_references({"first": comparison_references, "second": other})


@pytest.mark.parametrize(
    ("column", "different_value"),
    [
        ("season_length", 3),
        ("naive_mae", 99.0),
        ("naive_mse", 999.0),
        ("reference_status", "zero_reference"),
    ],
)
def test_comparison_references_rejects_different_values(
    comparison_references: pl.DataFrame,
    column: str,
    different_value: int | float | str,
) -> None:
    other = comparison_references.with_columns(pl.lit(different_value).alias(column))

    with pytest.raises(ValueError, match="References differ.*second"):
        validate_comparison_references({"first": comparison_references, "second": other})


def test_comparison_references_rejects_missing_key(
    comparison_references: pl.DataFrame,
) -> None:
    other = comparison_references.head(1)

    with pytest.raises(ValueError, match="References differ.*second"):
        validate_comparison_references({"first": comparison_references, "second": other})


def test_comparison_references_rejects_duplicate_keys(
    comparison_references: pl.DataFrame,
) -> None:
    duplicate_row = comparison_references.head(1).with_columns(pl.lit(99.0).alias("naive_mae"))
    other = pl.concat([comparison_references, duplicate_row])

    with pytest.raises(ValueError, match="Duplicate references keys.*second"):
        validate_comparison_references({"first": comparison_references, "second": other})


def test_run_models_benchmark_rejects_different_references(
    monkeypatch: pytest.MonkeyPatch,
    comparison_evaluation: pl.DataFrame,
    comparison_references: pl.DataFrame,
) -> None:
    import forecasting.evaluation.benchmark as benchmark_module

    config: dict[str, object] = {
        "validation": {
            "train_start": "2026-03-16",
            "initial_train_days": 8,
            "first_cutoff": "2026-03-23",
            "last_cutoff": "2026-03-23",
            "horizon_days": 1,
            "step_days": 1,
            "test_start": "2026-03-25",
        }
    }
    validation = parse_validation_config(config)

    different_references = comparison_references.with_columns(pl.lit(99.0).alias("naive_mae"))

    def make_result(references: pl.DataFrame) -> benchmark_module.ModelBenchmarkResult:
        return benchmark_module.ModelBenchmarkResult(
            reports=pl.DataFrame(),
            forecasts=pl.DataFrame(),
            references=references,
            evaluation=comparison_evaluation,
            wape_scores=pl.DataFrame(),
            scaled_scores=pl.DataFrame(),
        )

    fake_results = iter(
        [
            make_result(comparison_references),
            make_result(different_references),
        ]
    )

    def fake_run_model_benchmark(
        data: pl.DataFrame,
        validation: benchmark_module.ValidationConfig,
        model_factory: Callable[[], ForecastModel],
    ) -> benchmark_module.ModelBenchmarkResult:
        return next(fake_results)

    monkeypatch.setattr(
        benchmark_module,
        "run_model_benchmark",
        fake_run_model_benchmark,
    )

    models: dict[str, Callable[[], ForecastModel]] = {
        "first": LastValueNaive,
        "second": LastValueNaive,
    }

    with pytest.raises(ValueError, match="References differ.*second"):
        run_models_benchmark(pl.DataFrame(), validation, models)


def test_sarima_runs_with_other_models() -> None:
    start = datetime(2026, 1, 1)
    cutoff = start + timedelta(days=209)

    config: dict[str, object] = {
        "validation": {
            "train_start": start.date().isoformat(),
            "initial_train_days": 210,
            "first_cutoff": cutoff.date().isoformat(),
            "last_cutoff": cutoff.date().isoformat(),
            "horizon_days": 1,
            "step_days": 1,
            "test_start": (cutoff + timedelta(days=2)).date().isoformat(),
        }
    }

    rng = np.random.default_rng(42)
    days = np.arange(211)
    values = 100 + 10 * np.sin(2 * np.pi * days / 7) + rng.normal(0, 5, 211)

    data = pl.DataFrame(
        {
            "series_id": ["A"] * 211,
            "timestamp": [start + timedelta(days=day) for day in range(211)],
            "y": values,
        }
    )

    models: dict[str, Callable[[], ForecastModel]] = {
        "last_value": LastValueNaive,
        "seasonal_naive": lambda: SeasonalNaive(season_length=7),
        "smoothing": lambda: SeasonalExponentialSmoothing(season_length=7),
        "holt_winters": lambda: DampedHoltWinters(season_length=7),
        "sarima": lambda: SeasonalARIMA(
            seasonal_order=(1, 1, 1, 7),
            normalize=True,
        ),
    }

    results = run_models_benchmark(data, parse_validation_config(config), models)

    assert set(results) == set(models)
    for result in results.values():
        assert result.forecasts.height == 1
        assert result.forecasts["y_pred"].is_finite().all()
        assert result.scaled_scores["mase_status"].item() == "ok"


@pytest.mark.parametrize("use_holidays", [False, True])
def test_parse_sarima_config_reads_yaml(tmp_path: Path, use_holidays: bool) -> None:
    config_file = tmp_path / "benchmark.yaml"
    config_file.write_text(
        f"""
models:
  sarima:
    order: [1, 0, 0]
    seasonal_order: [1, 1, 1, 7]
    trend: "c"
    normalize: true
    optimizer: "powell"
    maxiter: 200
    use_holidays: {str(use_holidays).lower()}
""",
        encoding="utf-8",
    )

    config = load_benchmark_config(config_file)
    result = parse_sarima_config(config)

    assert result.order == (1, 0, 0)
    assert result.seasonal_order == (1, 1, 1, 7)
    assert result.trend == "c"
    assert result.normalize is True
    assert result.optimizer == "powell"
    assert result.maxiter == 200
    assert result.use_holidays is use_holidays


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("order", [1, 0]),
        ("order", [-1, 0, 0]),
        ("order", [True, 0, 0]),
        ("seasonal_order", [1, 1, 1]),
        ("seasonal_order", [1, 1, 1, 0]),
        ("normalize", "true"),
        ("optimizer", ""),
        ("maxiter", 0),
        ("use_holidays", "false"),
        ("use_holidays", 0),
        ("use_holidays", 1),
        ("use_holidays", None),
    ],
)
def test_parse_sarima_config_rejects_invalid_values(
    key: str,
    value: object,
) -> None:
    parameters: dict[str, object] = {
        "order": [1, 0, 0],
        "seasonal_order": [1, 1, 1, 7],
        "trend": "c",
        "normalize": True,
        "optimizer": "powell",
        "maxiter": 200,
        "use_holidays": False,
    }
    parameters[key] = value

    with pytest.raises(ValueError, match=key):
        parse_sarima_config({"models": {"sarima": parameters}})


def test_parse_sarima_config_requires_use_holidays() -> None:
    parameters: dict[str, object] = {
        "order": [1, 0, 0],
        "seasonal_order": [1, 1, 1, 7],
        "trend": "c",
        "normalize": True,
        "optimizer": "powell",
        "maxiter": 200,
    }

    with pytest.raises(ValueError, match="use_holidays"):
        parse_sarima_config({"models": {"sarima": parameters}})


def test_parse_sarima_config_requires_sarima_section() -> None:
    with pytest.raises(ValueError):
        parse_sarima_config({"models": {}})


def test_global_validation_backtest_uses_configured_window() -> None:
    config: dict[str, object] = {
        "validation": {
            "train_start": "2026-03-16",
            "initial_train_days": 8,
            "first_cutoff": "2026-03-23",
            "last_cutoff": "2026-03-23",
            "horizon_days": 1,
            "step_days": 1,
            "test_start": "2026-03-25",
        }
    }
    validation = parse_validation_config(config)

    data = pl.DataFrame(
        {
            "series_id": ["A"] * 11,
            "timestamp": [datetime(2026, 3, day) for day in range(15, 26)],
            "y": [99.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 50.0, 100.0],
        }
    )
    trained_values: list[list[float]] = []

    class FakeGlobalModel:
        def fit(self, train: pl.DataFrame, horizon: int) -> None:
            trained_values.append(train.sort("timestamp")["y"].to_list())

        def predict(self) -> pl.DataFrame:
            return pl.DataFrame(
                {
                    "series_id": ["A"],
                    "timestamp": [datetime(2026, 3, 24)],
                    "y_pred": [8.0],
                }
            )

    reports, forecasts, references = run_global_validation_backtest(
        data, validation, FakeGlobalModel
    )

    evaluation, wape_scores, scaled_scores = evaluate_validation_forecasts(
        data, validation, forecasts, references
    )

    assert reports["eligible"].item() is True
    assert trained_values == [[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]]
    assert forecasts["timestamp"].to_list() == [datetime(2026, 3, 24)]
    assert evaluation["y_true"].item() == 50.0
    assert wape_scores["wape"].item() == pytest.approx(0.84)
    assert scaled_scores["mase"].item() == pytest.approx(6.0)


def test_global_model_benchmark_matches_local_perimeter() -> None:
    config: dict[str, object] = {
        "validation": {
            "train_start": "2026-03-16",
            "initial_train_days": 8,
            "first_cutoff": "2026-03-23",
            "last_cutoff": "2026-03-23",
            "horizon_days": 1,
            "step_days": 1,
            "test_start": "2026-03-25",
        }
    }
    validation = parse_validation_config(config)
    data = pl.DataFrame(
        {
            "series_id": ["A"] * 9,
            "timestamp": [datetime(2026, 3, day) for day in range(16, 25)],
            "y": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 50.0],
        }
    )

    class FakeGlobalModel:
        def fit(self, train: pl.DataFrame, horizon: int) -> None:
            pass

        def predict(self) -> pl.DataFrame:
            return pl.DataFrame(
                {
                    "series_id": ["A"],
                    "timestamp": [datetime(2026, 3, 24)],
                    "y_pred": [8.0],
                }
            )

    local = run_model_benchmark(data, validation, LastValueNaive)
    global_result = run_global_model_benchmark(data, validation, FakeGlobalModel)

    validate_comparison_perimeter({"local": local.evaluation, "global": global_result.evaluation})
    validate_comparison_references({"local": local.references, "global": global_result.references})

    assert global_result.evaluation["y_true"].item() == 50.0
    assert global_result.wape_scores["wape"].item() == pytest.approx(0.84)
    assert global_result.scaled_scores["mase"].item() == pytest.approx(6.0)


def test_run_models_benchmark_combines_local_and_global_models() -> None:
    config: dict[str, object] = {
        "validation": {
            "train_start": "2026-03-16",
            "initial_train_days": 8,
            "first_cutoff": "2026-03-23",
            "last_cutoff": "2026-03-23",
            "horizon_days": 1,
            "step_days": 1,
            "test_start": "2026-03-25",
        }
    }
    validation = parse_validation_config(config)
    data = pl.DataFrame(
        {
            "series_id": ["A"] * 9,
            "timestamp": [datetime(2026, 3, day) for day in range(16, 25)],
            "y": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 50.0],
        }
    )

    class FakeGlobalModel:
        def fit(self, train: pl.DataFrame, horizon: int) -> None:
            pass

        def predict(self) -> pl.DataFrame:
            return pl.DataFrame(
                {
                    "series_id": ["A"],
                    "timestamp": [datetime(2026, 3, 24)],
                    "y_pred": [8.0],
                }
            )

    results = run_models_benchmark(
        data,
        validation,
        models={"last_value": LastValueNaive},
        global_models={"global": FakeGlobalModel},
    )

    assert set(results) == {"last_value", "global"}
    assert results["last_value"].evaluation["y_true"].item() == 50.0
    assert results["global"].evaluation["y_true"].item() == 50.0
    assert results["global"].wape_scores["wape"].item() == pytest.approx(0.84)

    with pytest.raises(ValueError, match="Duplicate model names"):
        run_models_benchmark(
            pl.DataFrame(),
            validation,
            models={"same_name": LastValueNaive},
            global_models={"same_name": FakeGlobalModel},
        )


def test_run_benchmark_accepts_global_models() -> None:
    config = parse_benchmark_config(
        {
            "experiment": {"name": "test-global"},
            "data": {"input_path": "data.parquet"},
            "validation": {
                "train_start": "2026-03-16",
                "initial_train_days": 8,
                "first_cutoff": "2026-03-23",
                "last_cutoff": "2026-03-23",
                "horizon_days": 1,
                "step_days": 1,
                "test_start": "2026-03-25",
            },
        }
    )
    data = pl.DataFrame(
        {
            "series_id": ["A"] * 9,
            "timestamp": [datetime(2026, 3, day) for day in range(16, 25)],
            "y": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 50.0],
        }
    )

    class FakeGlobalModel:
        def fit(self, train: pl.DataFrame, horizon: int) -> None:
            pass

        def predict(self) -> pl.DataFrame:
            return pl.DataFrame(
                {
                    "series_id": ["A"],
                    "timestamp": [datetime(2026, 3, 24)],
                    "y_pred": [8.0],
                }
            )

    returned_config, results = run_benchmark(
        config,
        data,
        models={"last_value": LastValueNaive},
        global_models={"global": FakeGlobalModel},
    )

    assert returned_config == config
    assert set(results) == {"last_value", "global"}
    assert results["global"].evaluation["y_true"].item() == 50.0


def test_benchmark_with_real_global_lightgbm() -> None:
    config = parse_benchmark_config(
        {
            "experiment": {"name": "test-lightgbm"},
            "data": {"input_path": "data.parquet"},
            "validation": {
                "train_start": "2026-01-01",
                "initial_train_days": 14,
                "first_cutoff": "2026-01-14",
                "last_cutoff": "2026-01-14",
                "horizon_days": 2,
                "step_days": 2,
                "test_start": "2026-01-17",
            },
        }
    )
    start = datetime(2026, 1, 1)
    data = pl.DataFrame(
        {
            "series_id": [series for series in ("A", "B") for _ in range(16)],
            "timestamp": [start + timedelta(days=day) for _ in ("A", "B") for day in range(16)],
            "y": [float(base + day) for base in (10, 100) for day in range(16)],
        }
    )

    _, results = run_benchmark(
        config,
        data,
        models={"last_value": LastValueNaive},
        global_models={"lightgbm": GlobalLightGBM},
    )

    assert set(results) == {"last_value", "lightgbm"}
    forecasts = results["lightgbm"].forecasts
    assert forecasts.height == 4
    assert forecasts["y_pred"].is_finite().all()
    assert results["lightgbm"].evaluation["is_evaluable"].all()


def test_parse_lightgbm_config_reads_yaml(tmp_path: Path) -> None:
    config_file = tmp_path / "benchmark.yaml"
    config_file.write_text(
        """
models:
    lightgbm:
        n_estimators: 200
        num_leaves: 15
        min_child_samples: 20
        use_weekday : false
        use_holidays : true
""",
        encoding="utf-8",
    )

    config = load_benchmark_config(config_file)
    result = parse_lightgbm_config(config)

    assert result.n_estimators == 200
    assert result.num_leaves == 15
    assert result.min_child_samples == 20
    assert result.use_weekday is False
    assert result.use_holidays is True


def test_parse_lightgbm_config_accepts_boundary_values() -> None:
    result = parse_lightgbm_config(
        {
            "models": {
                "lightgbm": {
                    "n_estimators": 1,
                    "num_leaves": 2,
                    "min_child_samples": 0,
                    "use_weekday": True,
                    "use_holidays": False,
                }
            }
        }
    )

    assert result.n_estimators == 1
    assert result.num_leaves == 2
    assert result.min_child_samples == 0
    assert result.use_weekday is True
    assert result.use_holidays is False


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("n_estimators", 0),
        ("n_estimators", True),
        ("num_leaves", 1),
        ("num_leaves", True),
        ("min_child_samples", -1),
        ("min_child_samples", True),
        ("min_child_samples", "20"),
        ("use_weekday", "false"),
        ("use_weekday", 0),
        ("use_weekday", 1),
        ("use_weekday", None),
        ("use_holidays", 0),
        ("use_holidays", 1),
        ("use_holidays", None),
        ("use_holidays", "false"),
    ],
)
def test_parse_lightgbm_config_rejects_invalid_values(
    key: str,
    value: object,
) -> None:
    parameters: dict[str, object] = {
        "n_estimators": 200,
        "num_leaves": 15,
        "min_child_samples": 20,
        "use_weekday": False,
        "use_holidays": False,
    }
    parameters[key] = value

    with pytest.raises(ValueError, match=key):
        parse_lightgbm_config({"models": {"lightgbm": parameters}})


@pytest.mark.parametrize(
    "missing", ["n_estimators", "num_leaves", "min_child_samples", "use_weekday", "use_holidays"]
)
def test_parse_lightgbm_config_requires_each_parameter(missing: str) -> None:
    parameters: dict[str, object] = {
        "n_estimators": 200,
        "num_leaves": 15,
        "min_child_samples": 20,
        "use_weekday": False,
        "use_holidays": False,
    }
    del parameters[missing]

    with pytest.raises(ValueError, match=missing):
        parse_lightgbm_config({"models": {"lightgbm": parameters}})


@pytest.mark.parametrize(
    "config",
    [
        {},
        {"models": []},
        {"models": {}},
        {"models": {"lightgbm": []}},
        {"models": {"lightgbm": {1: 42}}},
    ],
)
def test_parse_lightgbm_config_rejects_invalid_sections(
    config: dict[str, object],
) -> None:
    with pytest.raises(ValueError):
        parse_lightgbm_config(config)


def test_validation_exogenous_backtest_filters_and_passes_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config: dict[str, object] = {
        "validation": {
            "train_start": "2026-03-16",
            "initial_train_days": 8,
            "first_cutoff": "2026-03-23",
            "last_cutoff": "2026-03-23",
            "horizon_days": 1,
            "step_days": 1,
            "test_start": "2026-03-25",
        }
    }
    validation = parse_validation_config(config)

    data = pl.DataFrame(
        {
            "series_id": ["A"] * 6,
            "timestamp": [datetime(2026, 3, day) for day in (15, 16, 23, 24, 25, 26)],
            "y": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        }
    )

    def make_model() -> ExogenousForecastModel:
        raise AssertionError("The fake backtest should not create a model")

    def provider(dates: pl.Series) -> NDArray[np.float64]:
        return np.zeros(len(dates), dtype=np.float64)

    expected = (
        pl.DataFrame({"report": [1]}),
        pl.DataFrame({"forecast": [2]}),
        pl.DataFrame({"reference": [3]}),
    )
    called: list[bool] = []

    def fake_backtest(
        filtered_data: pl.DataFrame,
        cutoffs: list[datetime],
        model_factory: Callable[[], ExogenousForecastModel],
        horizon: int,
        season_length: int = 7,
        *,
        exog_provider: Callable[[pl.Series], NDArray[np.float64]],
        initial_train_days: int,
    ) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
        called.append(True)

        assert filtered_data["timestamp"].to_list() == [
            datetime(2026, 3, 16),
            datetime(2026, 3, 23),
            datetime(2026, 3, 24),
        ]
        assert cutoffs == [datetime(2026, 3, 23)]
        assert model_factory is make_model
        assert exog_provider is provider
        assert horizon == 1
        assert initial_train_days == 8

        return expected

    monkeypatch.setattr(benchmark_module, "run_exogenous_backtest", fake_backtest)

    result = run_validation_exogenous_backtest(
        data,
        validation,
        make_model,
        exog_provider=provider,
    )

    assert called == [True]
    assert all(actual is wanted for actual, wanted in zip(result, expected, strict=True))


def test_run_exogenous_model_benchmark() -> None:
    config: dict[str, object] = {
        "validation": {
            "train_start": "2026-03-16",
            "initial_train_days": 8,
            "first_cutoff": "2026-03-23",
            "last_cutoff": "2026-03-23",
            "horizon_days": 1,
            "step_days": 1,
            "test_start": "2026-03-25",
        }
    }
    validation = parse_validation_config(config)

    data = pl.DataFrame(
        {
            "series_id": ["A"] * 11,
            "timestamp": [datetime(2026, 3, day) for day in range(15, 26)],
            "y": [99.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 50.0, 100.0],
        }
    )

    train_records: list[tuple[list[float], list[float]]] = []
    future_records: list[list[float]] = []

    class FakeModel:
        def fit(
            self,
            train: NDArray[np.float64],
            *,
            exog: NDArray[np.float64],
        ) -> None:
            train_records.append((train.tolist(), exog.tolist()))

        def predict(
            self,
            horizon: int,
            *,
            exog: NDArray[np.float64],
        ) -> NDArray[np.float64]:
            future_records.append(exog.tolist())
            return np.full(horizon, 8.0, dtype=np.float64)

    def provider(dates: pl.Series) -> NDArray[np.float64]:
        return np.array(
            [float(date.day % 2 == 0) for date in dates.to_list()],
            dtype=np.float64,
        )

    result = run_exogenous_model_benchmark(
        data,
        validation,
        FakeModel,
        exog_provider=provider,
    )

    assert result.reports["eligible"].item() is True
    assert train_records == [
        ([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], [1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0])
    ]
    assert future_records == [[1.0]]
    assert result.forecasts["y_pred"].item() == 8.0
    assert result.evaluation["y_true"].item() == 50.0
    assert result.wape_scores["wape"].item() == pytest.approx(0.84)
    assert result.scaled_scores["mase"].item() == pytest.approx(6.0)
    assert result.scaled_scores["rmsse"].item() == pytest.approx(6.0)


def test_run_models_benchmark_combines_exogenous_models() -> None:
    config: dict[str, object] = {
        "validation": {
            "train_start": "2026-03-16",
            "initial_train_days": 8,
            "first_cutoff": "2026-03-23",
            "last_cutoff": "2026-03-23",
            "horizon_days": 1,
            "step_days": 1,
            "test_start": "2026-03-25",
        }
    }
    validation = parse_validation_config(config)
    data = pl.DataFrame(
        {
            "series_id": ["A"] * 9,
            "timestamp": [datetime(2026, 3, day) for day in range(16, 25)],
            "y": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 50.0],
        }
    )

    received: list[list[float]] = []

    class FakeExogenousModel:
        def fit(
            self,
            train: NDArray[np.float64],
            *,
            exog: NDArray[np.float64],
        ) -> None:
            received.append(exog.tolist())

        def predict(
            self,
            horizon: int,
            *,
            exog: NDArray[np.float64],
        ) -> NDArray[np.float64]:
            received.append(exog.tolist())
            return np.full(horizon, 8.0, dtype=np.float64)

    class FakeGlobalModel:
        def fit(self, train: pl.DataFrame, horizon: int) -> None:
            pass

        def predict(self) -> pl.DataFrame:
            return pl.DataFrame(
                {
                    "series_id": ["A"],
                    "timestamp": [datetime(2026, 3, 24)],
                    "y_pred": [8.0],
                }
            )

    def provider(dates: pl.Series) -> NDArray[np.float64]:
        return np.ones(len(dates), dtype=np.float64)

    results = run_models_benchmark(
        data,
        validation,
        models={"local": LastValueNaive},
        global_models={"global": FakeGlobalModel},
        exogenous_models={"exog": (FakeExogenousModel, provider)},
    )

    assert set(results) == {"local", "global", "exog"}
    assert received == [[1.0] * 8, [1.0]]
    assert results["exog"].evaluation["y_true"].item() == 50.0
    assert results["exog"].wape_scores["wape"].item() == pytest.approx(0.84)

    with pytest.raises(ValueError, match="Duplicate model names"):
        run_models_benchmark(
            pl.DataFrame(),
            validation,
            models={"same": LastValueNaive},
            exogenous_models={"same": (FakeExogenousModel, provider)},
        )

    with pytest.raises(ValueError, match="Duplicate model names"):
        run_models_benchmark(
            pl.DataFrame(),
            validation,
            models={},
            global_models={"same": FakeGlobalModel},
            exogenous_models={"same": (FakeExogenousModel, provider)},
        )


def test_run_benchmark_accepts_exogenous_models() -> None:
    config = parse_benchmark_config(
        {
            "experiment": {"name": "test-exogenous"},
            "data": {"input_path": "data.parquet"},
            "validation": {
                "train_start": "2026-03-16",
                "initial_train_days": 8,
                "first_cutoff": "2026-03-23",
                "last_cutoff": "2026-03-23",
                "horizon_days": 1,
                "step_days": 1,
                "test_start": "2026-03-25",
            },
        }
    )
    data = pl.DataFrame(
        {
            "series_id": ["A"] * 9,
            "timestamp": [datetime(2026, 3, day) for day in range(16, 25)],
            "y": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 50.0],
        }
    )

    received: list[list[float]] = []

    class FakeExogenousModel:
        def fit(
            self,
            train: NDArray[np.float64],
            *,
            exog: NDArray[np.float64],
        ) -> None:
            received.append(exog.tolist())

        def predict(
            self,
            horizon: int,
            *,
            exog: NDArray[np.float64],
        ) -> NDArray[np.float64]:
            received.append(exog.tolist())
            return np.full(horizon, 8.0, dtype=np.float64)

    def provider(dates: pl.Series) -> NDArray[np.float64]:
        return np.ones(len(dates), dtype=np.float64)

    returned_config, results = run_benchmark(
        config,
        data,
        models={"local": LastValueNaive},
        exogenous_models={"exog": (FakeExogenousModel, provider)},
    )

    assert returned_config == config
    assert set(results) == {"local", "exog"}
    assert received == [[1.0] * 8, [1.0]]
    assert results["exog"].evaluation["y_true"].item() == 50.0
    assert results["exog"].wape_scores["wape"].item() == pytest.approx(0.84)
