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
| `test_coverage_counts_observations_inside_the_interval` | share of actual values inside an interval, borders included |
| `test_interval_width_is_the_mean_distance_between_the_bounds` | mean interval width on a small example |
| `test_mean_pinball_averages_over_the_quantile_levels` | pinball loss averaged over several quantile levels |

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
| `test_lag_benchmarks_have_only_the_median_as_a_quantile_forecast` | the point benchmarks give a single median column, the same as their point forecast |
| `test_historical_error_quantiles_by_hand` | benchmark quantiles = point forecast + quantiles of its recent errors (errors with a known distribution give known quantiles) |
| `test_historical_error_quantiles_need_enough_history` | with too few past errors the forecast is NaN, not a guess |
| `test_historical_error_quantiles_ignore_the_target_day_and_later` | no leakage: changing prices from the target day on changes nothing (a short error window makes the test sensitive) |
| `test_lightgbm_quantiles_have_the_right_shape_and_never_cross` | 7 quantile columns for 24 hours, no gaps, quantiles never cross |
| `test_lightgbm_learns_the_relationship_and_beats_naive` | on synthetic data with a known relationship the median is far more accurate than naive and the 90% interval is roughly honest |
| `test_lightgbm_gives_no_forecast_for_hours_with_missing_inputs` | a missing input gives NaN for the whole forecast of that hour |
| `test_lightgbm_must_be_fitted_before_predicting` | predicting with an untrained model raises an error |
| `test_lightgbm_save_and_load_give_the_same_forecasts` | a saved and reloaded quantile model gives exactly the same forecasts |
| `test_calibration_shifts_each_quantile_by_the_recent_misses` | each quantile moves by the matching quantile of the recent misses (misses with a known distribution give known shifts) |
| `test_calibration_returns_the_base_forecast_without_enough_out_of_sample_days` | with too few out-of-sample days the base forecast is returned unchanged |
| `test_calibration_ignores_the_target_day_and_later` | no leakage: changing prices from the target day on changes nothing (a short window makes the test sensitive) |
| `test_calibration_repairs_intervals_that_are_too_narrow_after_a_regime_change` | after a change in noise and level the calibrated 90% interval covers clearly more than the base model's |
| `test_calibration_can_be_saved_and_loaded` | a saved and reloaded calibrated model gives the same forecasts |
| `test_asinh_transform_by_hand` | the median maps to zero and one scaled step maps to exactly 1 (and back) |
| `test_asinh_transform_is_monotone_invertible_and_compresses_spikes` | order is preserved, the transformation can be undone, and a rise among spike prices counts for less than the same-sized rise among ordinary prices |
| `test_asinh_transform_is_fitted_on_median_and_mad_of_the_prices` | the centre is the median and the scale the median absolute deviation of the training prices |
| `test_lightgbm_with_asinh_target_forecasts_in_prices_and_beats_naive` | a model trained on transformed prices still forecasts in EUR/MWh, with ordered quantiles, and is far more accurate than naive |
| `test_asinh_model_can_be_saved_and_loaded` | a saved and reloaded asinh model (with its transformation parameters) gives the same forecasts |
| `test_models_saved_before_the_transformation_existed_still_load` | versions saved before v03 (no transformation entry) still load and forecast as before |
| `test_lightgbm_can_use_the_robust_feature_set_and_keeps_it_when_saved` | the 26-feature model trains, and its feature list survives saving and loading |
| `test_base_model_still_forecasts_when_only_the_robust_inputs_are_missing` | with 12 days of history the base model forecasts and the robust one gives NaN (no 30-day median) |

### `test_features.py`: features and training table (`features.py`)

Synthetic data where every value encodes where it comes from (price = 100 x day number + hour), so
expected feature values can be calculated by hand.

| Test | What it checks |
|---|---|
| `test_price_features_by_hand` | price lags of 1, 2, 3 and 7 days, previous-day mean / min / max and the 7-day same-hour mean |
| `test_fundamental_features_by_hand` | load, wind total, residual load, its change versus yesterday and last week, and the hourly ramp (including the first hour of the day) |
| `test_calendar_features` | holidays (Christmas Day, German Unity Day; Christmas Eve is not national), weekday, month, hour |
| `test_calendar_on_the_25_hour_day` | the repeated hour appears twice and the DST-day flag is set |
| `test_features_are_complete_when_history_is_complete` | 22 features, 24 rows, no gaps |
| `test_features_are_complete_around_dst` | 23 / 24 / 25 / 24 rows without gaps on and after the DST changes |
| `test_missing_input_gives_nan_not_a_guess` | a missing previous day gives NaN lags and statistics, not a substitute value |
| `test_features_do_not_depend_on_prices_from_the_target_day_on` | no leakage: changing prices from the target day on changes no feature |
| `test_features_do_not_depend_on_forecasts_after_the_target_day` | no leakage: forecasts for later days are never used |
| `test_dataset_label_is_the_real_price` | the label of every row is the real price of that hour |
| `test_dataset_drops_hours_with_missing_values` | an hour with a missing input is dropped together with the rows that depend on it (next hour, same hour next day) |
| `test_dataset_features_never_use_the_future` | across a whole table, changing the price of one day changes only the lags of later days, never earlier features |
| `test_robust_price_features_by_hand` | 7-day and 30-day medians, the same-hour median and yesterday's excess over the 7-day median match hand calculations |
| `test_robust_features_hardly_move_when_one_hour_spikes` | one extreme hour moves the medians by one rank while the same-hour mean jumps by thousands |
| `test_robust_medians_need_at_least_half_of_their_hours` | a median is computed with a few missing days but not from fewer than half of the hours |
| `test_dataset_only_drops_hours_missing_in_the_columns_it_uses` | a model is never affected by features it does not use (the base set keeps hours the robust set must drop) |
| `test_robust_dataset_features_never_use_the_future` | no leakage: changing the price of one day changes no robust feature of that day or earlier ones |

### `test_experiments.py`: saving model versions (`experiments.py`)

| Test | What it checks |
|---|---|
| `test_a_saved_version_has_config_scores_notes_and_forecasts` | a saved version contains its config (with description and commit), the score table, the notes and the forecasts |
| `test_registry_has_one_line_per_version_with_the_key_metrics` | the registry gets one line per version with MAE, rMAE, coverage and so on |
| `test_a_saved_version_is_never_overwritten` | saving an existing version name raises an error and leaves the registry unchanged |
| `test_saved_forecasts_can_be_loaded_again` | saved forecasts come back identical |
| `test_the_registry_is_empty_before_the_first_version` | no registry file means an empty table, not an error |
| `test_versions_are_compared_side_by_side_on_their_common_hours` | the comparison of versions scores every model on the hours all versions share, names rows `<version> \| <model>`, and rMAE is relative to naive |

### `test_validation.py`: backtest (`validation.py`)

| Test | What it checks |
|---|---|
| `test_harness_hides_target_day_from_models` | no data leakage: a deliberately cheating "peeker" model cannot see the prices of the target day |
| `test_all_models_are_scored_on_the_same_hours` | hours where any model or the actual is missing are dropped for all models |
| `test_score_by_hand` | MAE and rMAE of the score table match a hand calculation |
| `test_backtest_has_one_row_per_real_hour_on_dst_days` | the backtest gives 23 rows on the spring change day and 25 on the autumn change day |
| `test_quantile_backtest_hides_the_target_day_from_models` | no leakage in the quantile backtest: a cheating quantile model gets nothing |
| `test_quantile_backtest_keeps_only_hours_complete_for_all_models` | hours where the actual or any model forecast is missing are dropped for all models |
| `test_score_quantiles_by_hand` | MAE, ME, rMAE, coverage and width of the 50% and 90% intervals match a hand calculation; a median-only model has no interval metrics |
| `test_backtest_results_survive_saving_and_loading` | backtest results saved to parquet and loaded back are identical (actual prices and every model's quantiles) |
| `test_post_spike_mask_marks_the_days_after_a_spike_day` | the hours of the day after a day with a price of at least 300 are marked, the spike day itself is not |
| `test_score_quantiles_reports_errors_on_expensive_and_post_spike_hours` | MAE on the 5% most expensive hours and on the days after a spike match a hand calculation |

### Principles

- Expected values come from hand calculation or known facts (for example, Germany has 25 hours on
  25 Oct 2026), never from the code under test.
- Key tests were verified to be able to fail by temporarily breaking the logic.
- Data leakage is the main risk of a forecasting project, so it is tested at the level of the backtest
  and will be tested again for every feature.

### Planned

Feature leakage tests (`features.py`), structured data-quality checks, pipeline status logic
(OK / DEGRADED / FAILED) and monitoring thresholds are tested together with the code once it is written.

### `test_evaluation.py`: acceptance rules (`evaluation.py`)

A better version is accepted; a version worse than the champion or a benchmark, or with dishonest
intervals, is rejected; RMSE growth only warns; the Diebold-Mariano test points the right way.
