"""How much do the price forecasts lose without wind and solar? Measured on 2024.

lgbm_nw is trained and calibrated exactly like v05 (2019-2023, frozen), only without the wind,
solar and residual-load inputs. lear_nw is refitted daily like LEAR. Also tested: the average of
each model without wind and solar with naive_q. v05 and LEAR with wind and solar are read from
their saved forecasts.

Usage: python scripts/run_gap.py
"""

import pandas as pd

from dayahead import storage
from dayahead.config import (
    CALIBRATION_MIN_DAYS,
    CALIBRATION_WINDOW_DAYS,
    EXPERIMENTS_DIR,
    FUNDAMENTALS_PATH,
    LOCAL_EXPERIMENTS_DIR,
    PRICES_PATH,
)
from dayahead.evaluation import diebold_mariano, pinball_by_day
from dayahead.experiments import forecasts_to_frame, load_forecasts
from dayahead.lear import LEAR
from dayahead.live import NO_WIND_COLUMNS
from dayahead.models import (
    HistoricalErrorQuantiles,
    QuantileLightGBM,
    RollingCalibration,
    naive,
)
from dayahead.sources import FUELS_PATH, add_fuel_features
from dayahead.validation import run_quantile_backtest, score_quantiles

TRAIN = ("2019-01-08", "2023-12-31")
VALIDATION = ("2024-01-01", "2024-12-31")

prices = pd.read_parquet(PRICES_PATH)["price_eur_mwh"]
fundamentals = pd.read_parquet(FUNDAMENTALS_PATH)
with_fuels = add_fuel_features(fundamentals, pd.read_parquet(FUELS_PATH))

# read the saved results first: a missing file should not cost a long run
v05_actual, v05 = load_forecasts("v05_fuel")
lear_actual, lear = load_forecasts("lear")
forecasts = {"lgbm_v05": v05["lightgbm_q_cal"], "lear": lear["lear_q"]}

print("1/3 naive_q ...", flush=True)
actual, result = run_quantile_backtest(
    prices, [naive(), HistoricalErrorQuantiles(naive())], *VALIDATION
)
forecasts |= result
hours = actual.index.intersection(v05_actual.index).intersection(lear_actual.index)

print("2/3 lgbm_nw: training and forecasting ...", flush=True)
base = QuantileLightGBM(
    with_fuels, target_transform="asinh", feature_columns=NO_WIND_COLUMNS
).fit(prices, *TRAIN)
model = RollingCalibration(
    base, out_of_sample_from=VALIDATION[0],
    window_days=CALIBRATION_WINDOW_DAYS, min_days=CALIBRATION_MIN_DAYS,
)
model.name = "lgbm_nw"
nw_actual, result = run_quantile_backtest(prices, [model], *VALIDATION)
forecasts |= result
hours = hours.intersection(nw_actual.index)

print("3/3 lear_nw: refitted every day, takes longest ...", flush=True)
model = LEAR(fundamentals, use_renewables=False)
model.name = "lear_nw"
lear_nw_actual, result = run_quantile_backtest(prices, [model], *VALIDATION)
forecasts |= result
hours = hours.intersection(lear_nw_actual.index)

actual = actual[hours]
forecasts = {name: frame.loc[hours] for name, frame in forecasts.items()}
for name in ("lgbm_nw", "lear_nw"):
    forecasts[f"{name}+naive"] = (forecasts[name] + forecasts["naive_q"]) / 2

storage.write(forecasts_to_frame(actual, forecasts),
              LOCAL_EXPERIMENTS_DIR / "gap" / "forecasts.parquet")
score = score_quantiles(actual, forecasts)
folder = EXPERIMENTS_DIR / "gap"
folder.mkdir(parents=True, exist_ok=True)
score.to_csv(folder / "score.csv", index_label="model")
columns = ["MAE", "pinball", "MAE_top5", "MAE_post_spike", "cover90"]
print(f"\n{len(hours)} hours\n{score[columns].round(2).to_string()}\n")


def p_better(first: str, second: str) -> float:
    return diebold_mariano(pinball_by_day(actual, forecasts[first]),
                           pinball_by_day(actual, forecasts[second]))


lines = []
for full, without in (("lgbm_v05", "lgbm_nw"), ("lear", "lear_nw")):
    gap = score.loc[without, "MAE"] - score.loc[full, "MAE"]
    lines.append(f"- {full}: wind and solar lower MAE by {gap:.2f} EUR/MWh "
                 f"({gap / score.loc[without, 'MAE']:.0%}), p = {p_better(full, without):.3f}")
    blend = f"{without}+naive"
    change = score.loc[blend, "MAE"] - score.loc[without, "MAE"]
    lines.append(f"- {blend}: MAE {change:+.2f} against {without} alone, "
                 f"p (blend better) = {p_better(blend, without):.3f}")
(folder / "notes.md").write_text(
    "# What the models lose without wind and solar (2024)\n\n" + "\n".join(lines) + "\n",
    encoding="utf-8",
)
print("\n".join(lines))
