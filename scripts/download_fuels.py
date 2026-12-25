"""Download TTF (Yahoo Finance) and EUA (EEX) into local_data/fuels_daily.parquet."""

import pandas as pd

from dayahead.config import LOCAL_TZ
from dayahead.sources import FUELS_PATH, fetch_co2, fetch_ttf

co2 = fetch_co2(2018, pd.Timestamp.now(tz=LOCAL_TZ).year)
ttf = fetch_ttf("2018-11-01")
fuels = pd.concat([ttf, co2], axis=1).sort_index()

FUELS_PATH.parent.mkdir(parents=True, exist_ok=True)
fuels.to_parquet(FUELS_PATH)
for column in fuels:
    series = fuels[column].dropna()
    gap = series.index.to_series().diff().max()
    print(f"{column}: {series.index[0].date()} -> {series.index[-1].date()}, "
          f"{len(series)} values, longest gap {gap.days} days, "
          f"range {series.min():.2f} - {series.max():.2f}")
