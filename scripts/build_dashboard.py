"""Build site/index.html from live/ and the cached data."""

import pandas as pd

from dayahead import checks, sources, storage
from dayahead.config import (
    LOCAL_TZ,
    PRICES_PATH,
    RAW_LOAD_PATH,
    RAW_PRICES_PATH,
    RAW_WIND_SOLAR_PATH,
    ROOT,
)
from dayahead.dashboard import build

today = pd.Timestamp.now(tz=LOCAL_TZ).tz_localize(None).normalize()
frames = {"prices": storage.read(RAW_PRICES_PATH), "load": storage.read(RAW_LOAD_PATH),
          "wind_solar": storage.read(RAW_WIND_SOLAR_PATH)}
results = checks.all_checks(ROOT / "live", frames, storage.read(sources.FUELS_PATH), today)
prices = pd.read_parquet(PRICES_PATH)["price_eur_mwh"]
build(ROOT / "live", prices, ROOT / "site" / "index.html", results)
print(ROOT / "site" / "index.html")
