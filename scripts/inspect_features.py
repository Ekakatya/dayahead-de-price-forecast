"""Build the training table from the real data and look at it: size, dropped hours, correlations.

Takes about half a minute: the feature function is called once per day since 2019.
"""

import pandas as pd

from dayahead.config import FUNDAMENTALS_PATH, LOCAL_TZ, PRICES_PATH
from dayahead.data import day_hours
from dayahead.features import make_dataset

prices = pd.read_parquet(PRICES_PATH)["price_eur_mwh"]
fundamentals = pd.read_parquet(FUNDAMENTALS_PATH)

first_day = "2019-01-08"      # the first days have no 7-day history for the lags
last_day = prices.index.max().tz_convert(LOCAL_TZ).strftime("%Y-%m-%d")
print(f"Building the table for {first_day} -> {last_day} ...")

dataset = make_dataset(prices, fundamentals, first_day, last_day)

days = pd.date_range(first_day, last_day)
expected = pd.Series({d.date(): len(day_hours(d.strftime("%Y-%m-%d"))) for d in days})
print(f"\nrows: {len(dataset)} of {int(expected.sum())} possible hours")
print(f"columns: {dataset.shape[1]} (22 features + the label 'price')")

got = dataset.groupby(dataset.index.tz_convert(LOCAL_TZ).date).size()
lost = (expected - got.reindex(expected.index, fill_value=0))
lost = lost[lost > 0]
print(f"\n--- days with dropped hours: {len(lost)} (total {int(lost.sum())} hours) ---")
if len(lost):
    print(lost.head(20).to_string())
if len(lost) > 20:
    print(f"... and {len(lost) - 20} more days")

print("\n--- rows per year ---")
print(dataset.groupby(dataset.index.tz_convert(LOCAL_TZ).year).size().to_string())

print("\n--- correlation of each feature with the price ---")
print(dataset.corr(numeric_only=True)["price"].drop("price").sort_values().round(2).to_string())
