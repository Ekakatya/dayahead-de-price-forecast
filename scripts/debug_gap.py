import pandas as pd

from dayahead.data import _client

s = pd.Timestamp("2026-11-20", tz="Europe/Berlin")
e = pd.Timestamp("2026-11-23", tz="Europe/Berlin")
p = _client().query_day_ahead_prices("DE_LU", start=s, end=e)
print(p.groupby(p.index.tz_convert("Europe/Berlin").date).size())
