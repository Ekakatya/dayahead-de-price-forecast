# Model versions

Every model version of the project is saved here as a separate folder and is never overwritten,
so the evolution of the models stays visible and every result can be reproduced.

## What is stored where

| Place | In git | Content |
|---|---|---|
| `experiments/<version>/config.json` | yes | what the version is: training and validation periods, features, hyperparameters, git commit, date |
| `experiments/<version>/score.csv` | yes | scores of all models of the run (benchmarks included) on the validation year |
| `experiments/<version>/notes.md` | yes | what changed, the hypothesis, the conclusions (written by hand) |
| `experiments/registry.csv` | yes | one line per version with the key metrics |
| `local_data/experiments/<version>/forecasts.parquet` | no | the saved forecasts of every model |
| `local_data/experiments/<version>/models/` | no | the trained model files (one per quantile) |

## Adding a version

1. Commit the code change (so that the saved result points at a clean commit, not `+dirty`).
2. Run `python scripts/run_quantile_backtest.py v02_<short_name> "what changed"`.
   A name can only be used once; the script refuses to overwrite a saved version.
3. Run `python scripts/check_model.py v02_<short_name>`: it says ACCEPTED or REJECTED and updates
   `experiments/EVOLUTION.md`. Fill in `notes.md` of the new folder: what changed, why, what the numbers say.
4. Commit the new folder and `registry.csv`, and tag the code: `git tag model-v02`.
5. Compare all versions: `python scripts/compare_versions.py` (every model of every version on the
   same hours) or `notebooks/04_model_evolution.ipynb`.

## Rules

- One change per version, so that every improvement or loss has one visible cause.
- Every version is scored on the same period (the validation year 2024) against the same benchmarks.
- The final test year 2025 is not used for choosing between versions.
- A version that turned out worse is kept too, with a note why: it is part of the history.

## When is a version better?

The rules are in `src/dayahead/evaluation.py`. A version must beat every benchmark of its run on MAE
and pinball. It must also have a lower pinball and a not higher MAE than the champion (the last
accepted version), with cover50 in 0.47-0.53 and cover90 in 0.87-0.93. An RMSE growth above 3% is a
warning. The Diebold-Mariano p-value is shown when the forecasts are stored locally; it informs the
decision but does not block it. The seasonal naive benchmarks are no longer part of new runs.

## Versions

See `registry.csv` (or the notebook) for the metrics. Short log:

| Version | What it is |
|---|---|
| `v01_baseline` | first quantile LightGBM: 22 features, default hyperparameters, raw prices, trained once on 2019-2023 |
| `v02_conformal` | v01 model (not retrained) plus rolling recalibration of every quantile on its own misses of the last 90 days (asymmetric conformalized quantile regression, 30-day warm-up) |
| `v03_asinh` | LightGBM trained on asinh-transformed prices (median and MAD of the training prices), evaluated together with the same rolling calibration as v02 |
| `v04_robust` | v03 plus four robust price-history features: 7-day and 30-day medians, same-hour median, yesterday's excess over the 7-day median (26 features) |
