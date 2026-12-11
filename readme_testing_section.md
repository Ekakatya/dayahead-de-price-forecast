## Testing

Tests live in `tests/` and run on every push in CI (GitHub Actions), together with the `ruff` linter.
None of them needs an ENTSO-E token or downloaded data: they use small synthetic series and a fake
ENTSO-E client, so they also run on a clean machine.

```bash
pip install -e ".[dev]"
ruff check .
pytest          # add -v to list every test
```

One test file per module of the package. The focus is on places where a mistake would be **silent**
(the code runs, the numbers are just wrong).

### `test_smoke.py`: packaging and paths

| Test | What it checks |
|---|---|
| `test_package_is_importable_and_versioned` | `import dayahead` works and the package has a version (catches a misnamed `__init__.py` or broken install) |
| `test_project_root_is_found` | the project root used to build data paths contains `pyproject.toml` |

### `test_metrics.py`: metric formulas (`metrics.py`)

All expected values are calculated by hand.

| Test | What it checks |
|---|---|
| `test_mae` | mean absolute error on a small example (errors 2, -2, 5 give 3.0) |
| `test_rmse` | root mean squared error on the same example |
| `test_me_is_forecast_minus_actual` | bias sign convention: positive means the forecast is too high |
| `test_rmae` | error relative to the reference forecast (0.5 = half the reference error) |
| `test_pinball_penalises_underprediction_more_for_high_quantile` | pinball loss at the 0.9 quantile: 9 for under-prediction, 1 for over-prediction |
| `test_pinball_at_median_is_half_of_mae` | known property: pinball loss at tau = 0.5 equals MAE / 2 |

### `test_data.py`: time handling and cleaning (`data.py`)

| Test | What it checks |
|---|---|
| `test_to_hourly_mean` | four quarter-hours become their hourly mean |
| `test_to_hourly_works_on_dataframes` | the same for several columns at once, column names preserved |
| `test_to_hourly_keeps_missing_hours_as_nan` | an hour without data stays as NaN (the data checks rely on it) |
| `test_day_hours_length` | a local day has 23 hours at the spring change, 24 on a normal day, 25 at the autumn change, with a one-hour step |
| `test_day_hours_start_at_local_midnight` | the day starts at local midnight in UTC terms (UTC+1 in winter, UTC+2 in summer) |
| `test_load_forecast_is_normalised_to_a_named_series` | the load forecast is turned into a series named `load_forecast_mw`, from a DataFrame or a Series |
| `test_wind_solar_columns_are_renamed_and_missing_type_becomes_nan` | ENTSO-E column names are replaced by ours; a missing type becomes an all-NaN column |
| `test_missing_hours_by_day_finds_gaps_and_missing_days` | counts missing hours per local day, including a completely missing day |
| `test_missing_hours_use_the_real_length_of_a_dst_day` | on a 25-hour day, 24 present hours mean exactly one is missing |
| `test_dataframe_hour_is_missing_if_any_column_is_missing` | for several columns an hour counts as missing if any column is missing |
| `test_check_prices_counts_gaps_and_duplicates` | share of missing values, min/max and duplicated timestamps |

### `test_fetch.py`: loading from ENTSO-E (`data.py`)

Uses a fake ENTSO-E client: no network, no token, no real waiting between retries.

| Test | What it checks |
|---|---|
| `test_prices_are_cut_to_the_requested_days_and_converted_to_utc` | the extra boundary interval returned by ENTSO-E is cut off (96 rows, not 97); the index is in UTC |
| `test_load_forecast_is_loaded_as_a_series` | the load forecast comes back as a 96-row series with our name |
| `test_wind_solar_forecast_gets_our_column_names` | solar, onshore and offshore wind columns are renamed |
| `test_transient_errors_are_retried` | two connection errors followed by a good answer still give the data (3 calls) |
| `test_gives_up_after_four_attempts` | a persistent error is raised after exactly 4 attempts |
| `test_no_data_is_not_retried` | "no matching data" is raised immediately, without retries |

### `test_models.py`: benchmark models (`models.py`)

| Test | What it checks |
|---|---|
| `test_naive_uses_previous_day_same_hour` | the naive forecast equals yesterday's price at the same local hour |
| `test_seasonal_naive_uses_same_weekday_last_week` | the seasonal naive forecast equals the price a week earlier at the same local hour |
| `test_forecast_is_complete_around_dst` | both models give 23 / 24 / 25 / 24 values without gaps on the spring change, the day after, the autumn change and the day after |
| `test_lag_follows_local_clock_not_24_hours` | the lag is counted in local clock time, not as a plain 24-hour shift, across the autumn change |

### `test_validation.py`: backtest (`validation.py`)

| Test | What it checks |
|---|---|
| `test_harness_hides_target_day_from_models` | no data leakage: a deliberately cheating "peeker" model cannot see the prices of the target day |
| `test_all_models_are_scored_on_the_same_hours` | hours where any model or the actual is missing are dropped for all models |
| `test_score_by_hand` | MAE and rMAE of the score table match a hand calculation |
| `test_backtest_has_one_row_per_real_hour_on_dst_days` | the backtest gives 23 rows on the spring change day and 25 on the autumn change day |

### Principles

- Expected values come from hand calculation or known facts (for example, Germany has 25 hours on
  25 Oct 2026), never from the code under test.
- Key tests were verified to be able to fail by temporarily breaking the logic.
- Data leakage is the main risk of a forecasting project, so it is tested at the level of the backtest
  and will be tested again for every feature.

### Planned

Feature leakage tests (`features.py`), structured data-quality checks, pipeline status logic
(OK / DEGRADED / FAILED) and monitoring thresholds are tested together with the code once it is written.
