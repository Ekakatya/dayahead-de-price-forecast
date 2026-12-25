"""Run model candidates on several test years and decide which changes are real.

Fold Y: train on everything from TRAIN_START to 31 December of Y-1, forecast every day of Y
without retraining. 2025 and later are the final test and cannot be used here.

A run is saved once and never overwritten:

  experiments/folds/<run>/            in git      config.json, fold_scores.csv, summary.csv,
                                                  tests.csv
  local_data/experiments/<run>/       not in git  fold_<year>.parquet (all forecasts)
"""

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from dayahead import significance
from dayahead.config import (
    CALIBRATION_MIN_DAYS,
    CALIBRATION_WINDOW_DAYS,
    EXPERIMENTS_DIR,
    LOCAL_EXPERIMENTS_DIR,
)
from dayahead.experiments import current_commit
from dayahead.features import ALL_FEATURE_COLUMNS, FEATURE_COLUMNS
from dayahead.models import (
    HistoricalErrorQuantiles,
    QuantileLightGBM,
    RollingCalibration,
    naive,
    seasonal_naive,
)
from dayahead.validation import forecasts_to_frame, run_quantile_backtest, score_quantiles

TRAIN_START = "2019-01-08"
FOLD_YEARS = (2021, 2022, 2023, 2024)
FIRST_FINAL_TEST_YEAR = 2025


@dataclass(frozen=True)
class Candidate:
    """One model chain to evaluate. `reference` is the candidate it must beat (None: no test)."""

    name: str
    target_transform: str | None = None
    feature_set: str = "base"
    calibrate: bool = False
    reference: str | None = None


STAGE1 = (
    Candidate("v01_baseline"),
    Candidate("v02_conformal", calibrate=True, reference="v01_baseline"),
    Candidate("v03_asinh", "asinh", calibrate=True, reference="v02_conformal"),
    Candidate("v04_robust", "asinh", "robust", calibrate=True, reference="v03_asinh"),
)


@dataclass(frozen=True)
class AcceptanceRule:
    """When is a candidate accepted over its reference? All conditions must hold.

    Fixed BEFORE looking at the results. `folds` are the years used for the decision.
    """

    folds: tuple = (2021, 2022, 2023)   # 2024 was already used to choose v02-v04
    alpha: float = 0.05                 # DM test on pinball, after the Holm correction
    min_folds_better: int = 2           # years in which the pinball must improve
    max_fold_worsening: float = 0.02    # no year may get worse by more than 2%
    max_coverage_loss: float = 0.02     # mean |cover90 - 0.90| may not grow by more than this


def build_models(candidates, fundamentals: pd.DataFrame, prices: pd.Series, year: int) -> dict:
    """Fit what the candidates need for fold `year`; candidates share identical base models."""
    fitted, models = {}, {}
    for c in candidates:
        key = (c.target_transform, c.feature_set)
        if key not in fitted:
            columns = ALL_FEATURE_COLUMNS if c.feature_set == "robust" else FEATURE_COLUMNS
            model = QuantileLightGBM(
                fundamentals, target_transform=c.target_transform, feature_columns=columns
            )
            fitted[key] = model.fit(prices, TRAIN_START, f"{year - 1}-12-31")
        model = fitted[key]
        if c.calibrate:
            model = RollingCalibration(
                model,
                out_of_sample_from=f"{year}-01-01",
                window_days=CALIBRATION_WINDOW_DAYS,
                min_days=CALIBRATION_MIN_DAYS,
            )
        models[c.name] = model
    return models


class _Named:
    """Give a model the candidate's name (several candidates use the same model class)."""

    def __init__(self, name, model):
        self.name = name
        self.model = model

    def predict_quantiles(self, prices, target_date):
        return self.model.predict_quantiles(prices, target_date)


def run_fold(candidates, prices, fundamentals, year: int, first_day=None, last_day=None):
    """Actual prices and forecasts of all candidates and benchmarks for one test year.

    `first_day` / `last_day` shorten the fold (for quick checks and tests).
    """
    if year >= FIRST_FINAL_TEST_YEAR:
        raise ValueError(f"{year} belongs to the final test and is not a development fold")
    benchmarks = [naive(), seasonal_naive()]
    benchmarks += [HistoricalErrorQuantiles(naive()), HistoricalErrorQuantiles(seasonal_naive())]
    models = build_models(candidates, fundamentals, prices, year)
    named = [_Named(name, model) for name, model in models.items()]
    return run_quantile_backtest(
        prices, benchmarks + named, first_day or f"{year}-01-01", last_day or f"{year}-12-31"
    )


def fold_scores(results: dict) -> pd.DataFrame:
    """One row per (fold, model). `results` is {year: (actual, forecasts)}."""
    tables = []
    for year, (actual, forecasts) in results.items():
        table = score_quantiles(actual, forecasts).rename_axis("model").reset_index()
        table.insert(0, "fold", year)
        table["hours"] = len(actual)
        tables.append(table)
    return pd.concat(tables, ignore_index=True)


def summarise(scores: pd.DataFrame) -> pd.DataFrame:
    """Mean and standard deviation over the folds, one row per model."""
    metrics = ["MAE", "rMAE", "pinball", "cover50", "cover90", "width90"]
    grouped = scores.groupby("model", sort=False)[metrics]
    table = grouped.mean().join(grouped.std().add_suffix("_std"))
    return table[[column for m in metrics for column in (m, f"{m}_std")]]


def compare(results: dict, candidates, rule: AcceptanceRule) -> pd.DataFrame:
    """Every candidate against its reference: DM test, bootstrap interval, per-fold change.

    Rows with period "rule" pool the folds of the rule, rows with a year show that year alone.
    Differences are candidate minus reference, so negative = better.
    """
    missing = set(rule.folds) - set(results)
    if missing:
        raise ValueError(f"the rule needs folds that were not run: {sorted(missing)}")

    rows = []
    for c in candidates:
        if c.reference is None:
            continue
        for loss in significance.LOSSES:
            daily = {}
            for year, (actual, forecasts) in results.items():
                new = significance.daily_loss(actual, forecasts[c.name], loss)
                old = significance.daily_loss(actual, forecasts[c.reference], loss)
                daily[year] = (new - old, old)
            periods = {"rule": list(rule.folds)} | {str(year): [year] for year in results}
            for period, years in periods.items():
                difference = pd.concat([daily[y][0] for y in years])
                reference = pd.concat([daily[y][1] for y in years])
                _, p_value = significance.diebold_mariano(difference)
                low, high = significance.bootstrap_ci(difference)
                rows.append(
                    {
                        "model": c.name,
                        "reference": c.reference,
                        "loss": loss,
                        "period": period,
                        "days": len(difference),
                        "difference": difference.mean(),
                        "change_pct": 100 * difference.mean() / reference.mean(),
                        "ci_low": low,
                        "ci_high": high,
                        "p_value": p_value,
                    }
                )
    table = pd.DataFrame(rows)
    if table.empty:
        return table
    # several candidates are tested at once: correct the p-values of the decision rows
    decision = (table["period"] == "rule") & (table["loss"] == "pinball")
    table.loc[decision, "p_holm"] = significance.holm(table.loc[decision, "p_value"])
    return table


def verdicts(scores: pd.DataFrame, tests: pd.DataFrame, rule: AcceptanceRule) -> pd.DataFrame:
    """Apply the acceptance rule: one row per tested candidate."""
    if tests.empty:
        return pd.DataFrame()
    pinball = tests[tests["loss"] == "pinball"]
    coverage_gap = (
        scores[scores["fold"].isin(rule.folds)]
        .assign(gap=lambda s: (s["cover90"] - 0.90).abs())
        .groupby("model")["gap"]
        .mean()
    )
    rows = []
    for row in pinball[pinball["period"] == "rule"].itertuples():
        by_fold = pinball[
            (pinball["model"] == row.model)
            & pinball["period"].isin([str(y) for y in rule.folds])
        ]["change_pct"]
        checks = {
            "significant": bool(row.difference < 0 and row.p_holm < rule.alpha),
            "enough_folds_better": int((by_fold < 0).sum()) >= rule.min_folds_better,
            "no_bad_fold": bool(by_fold.max() <= 100 * rule.max_fold_worsening),
            "coverage_kept": bool(
                coverage_gap[row.model] - coverage_gap[row.reference] <= rule.max_coverage_loss
            ),
        }
        rows.append(
            {"model": row.model, "reference": row.reference, "change_pct": row.change_pct,
             "p_holm": row.p_holm, **checks, "accepted": all(checks.values())}
        )
    return pd.DataFrame(rows)


def save_run(
    run: str,
    config: dict,
    results: dict,
    scores: pd.DataFrame,
    tests: pd.DataFrame,
    decision: pd.DataFrame,
    root=EXPERIMENTS_DIR,
    local_root=LOCAL_EXPERIMENTS_DIR,
) -> Path:
    """Write one run of the fold comparison; an existing run is never overwritten."""
    folder = Path(root) / "folds" / run
    if folder.exists():
        raise FileExistsError(f"run {run} already exists; saved runs are never overwritten")
    folder.mkdir(parents=True)
    local = Path(local_root) / run
    local.mkdir(parents=True, exist_ok=True)

    info = {"run": run, "commit": current_commit(), **config}
    (folder / "config.json").write_text(json.dumps(info, indent=2, default=str))
    scores.round(4).to_csv(folder / "fold_scores.csv", index=False)
    summarise(scores).round(4).to_csv(folder / "summary.csv", index_label="model")
    tests.to_csv(folder / "tests.csv", index=False, float_format="%.6g")
    decision.to_csv(folder / "verdicts.csv", index=False, float_format="%.6g")
    for year, (actual, forecasts) in results.items():
        forecasts_to_frame(actual, forecasts).to_parquet(local / f"fold_{year}.parquet")
    return folder
