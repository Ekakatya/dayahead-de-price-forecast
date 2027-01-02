"""Own wind and solar forecast from weather: how good is it, and what does it give the price?

1. trains weather -> ENTSO-E forecast on Dec 2022 - 2023 and tests it on 2024 (48 h ahead);
2. puts the result into v05 and LEAR for the delivery days of 2024 and compares the price error
   with the same models with the published forecasts and without wind and solar (run_gap.py).

Usage: python scripts/run_weather.py [--model icon_eu]
"""

import argparse

import pandas as pd

from dayahead import storage, weather
from dayahead.config import (
    EXPERIMENTS_DIR,
    FUNDAMENTALS_PATH,
    LOCAL_DATA_DIR,
    LOCAL_EXPERIMENTS_DIR,
    PRICES_PATH,
)
from dayahead.data import day_hours
from dayahead.experiments import forecasts_to_frame, load_forecasts
from dayahead.lear import LEAR, _scale
from dayahead.models import RollingCalibration
from dayahead.sources import FUELS_PATH, add_fuel_features
from dayahead.validation import run_quantile_backtest, score_quantiles

TRAIN = ("2022-12-01", "2023-12-31")
TEST = ("2024-02-29", "2024-12-31")      # 80 m and 120 m wind are archived from February 2024
DAYS = ("2024-03-01", "2024-12-31")


class LearWithOwnForecast(LEAR):
    """LEAR learns from published forecasts; only the delivery day gets our own."""

    def __init__(self, fundamentals, own_fundamentals):
        super().__init__(fundamentals)
        self.own = LEAR(own_fundamentals).exogenous[1]

    def _inputs(self, prices, days):
        inputs, price_scale = super()._inputs(prices, days)
        published = self.exogenous[1].reindex(days[:-1]).to_numpy()
        target = self.own.reindex(days[-1:]).to_numpy()
        inputs[-1, 168:192] = _scale(published).forward(target)[0]    # renewables of day d
        return inputs, price_scale


parser = argparse.ArgumentParser(description="Test an own wind and solar forecast.")
parser.add_argument("--model", default="icon_eu", help="Open-Meteo weather model")
args = parser.parse_args()

prices = pd.read_parquet(PRICES_PATH)["price_eur_mwh"]
fundamentals = pd.read_parquet(FUNDAMENTALS_PATH)
if not (LOCAL_EXPERIMENTS_DIR / "gap" / "forecasts.parquet").exists():    # needed at the end
    raise SystemExit("Run python scripts/run_gap.py first.")

cache = LOCAL_DATA_DIR / "weather"
print("Downloading weather ...", flush=True)
train = weather.download(*TRAIN, None, cache, args.model)
test = weather.download(*TEST, 2, cache, args.model)

print("Training weather -> wind and solar ...", flush=True)
models = weather.fit(train, fundamentals)
own = weather.predict(models, test, fundamentals)

published = fundamentals[weather.TARGETS].reindex(own.index)
yesterday = fundamentals[weather.TARGETS].shift(24, freq="h").reindex(own.index)
rows = []
for target in weather.TARGETS:
    known = own[target].notna() & published[target].notna() & yesterday[target].notna()
    error = (own.loc[known, target] - published.loc[known, target]).abs().mean()
    naive_error = (yesterday.loc[known, target] - published.loc[known, target]).abs().mean()
    rows.append({"series": target, "MAE_MW": error,
                 "share_of_mean": error / published.loc[known, target].mean(),
                 "MAE_yesterday_MW": naive_error})
generation = pd.DataFrame(rows).set_index("series")
print(f"\nWind and solar, 2024\n{generation.round(2).to_string()}\n", flush=True)

# replace the published forecasts of 2024 by our own
mixed = fundamentals.copy()
hours = own.index.intersection(mixed.index)
hours = hours[(hours >= day_hours(DAYS[0])[0]) & (hours <= day_hours(DAYS[1])[-1])]
mixed.loc[hours, weather.TARGETS] = own.loc[hours]

print("Price forecasts with our wind and solar (takes long) ...", flush=True)
v05 = RollingCalibration.load(LOCAL_EXPERIMENTS_DIR / "v05_fuel" / "models",
                              add_fuel_features(mixed, pd.read_parquet(FUELS_PATH)))
v05.name = "lgbm_own"
actual, first = run_quantile_backtest(prices, [v05], *DAYS)
lear = LearWithOwnForecast(fundamentals, mixed)
lear.name = "lear_own"
lear_actual, second = run_quantile_backtest(prices, [lear], *DAYS)

saved_actual, saved = load_forecasts("gap")
gap_frames = {n: saved[n] for n in ("naive", "lgbm_v05", "lgbm_nw", "lear", "lear_nw")}

forecasts = first | second | gap_frames
common = actual.index.intersection(lear_actual.index).intersection(
    saved_actual.index)
score = score_quantiles(actual[common], {k: v.loc[common] for k, v in forecasts.items()})

folder = EXPERIMENTS_DIR / "weather"
folder.mkdir(parents=True, exist_ok=True)
generation.to_csv(folder / "generation.csv")
score.to_csv(folder / "score.csv", index_label="model")
storage.write(
    forecasts_to_frame(actual[common], {k: v.loc[common] for k, v in forecasts.items()}),
    LOCAL_EXPERIMENTS_DIR / "weather" / "forecasts.parquet")
print(f"\n{len(common)} hours\n"
      f"{score[['MAE', 'pinball', 'MAE_top5', 'MAE_post_spike', 'cover90']].round(2)}\n")

lines = []
for full, without, mine in (("lgbm_v05", "lgbm_nw", "lgbm_own"), ("lear", "lear_nw", "lear_own")):
    gap = score.loc[without, "MAE"] - score.loc[full, "MAE"]
    closed = (score.loc[without, "MAE"] - score.loc[mine, "MAE"]) / gap
    lines.append(f"- {mine}: MAE {score.loc[mine, 'MAE']:.2f}, closes {closed:.0%} of the gap")
(folder / "notes.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
