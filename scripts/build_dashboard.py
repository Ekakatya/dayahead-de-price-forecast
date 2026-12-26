"""Build site/index.html from live/ and the cached prices."""

import pandas as pd

from dayahead.config import PRICES_PATH, ROOT
from dayahead.dashboard import build

prices = pd.read_parquet(PRICES_PATH)["price_eur_mwh"]
build(ROOT / "live", prices, ROOT / "site" / "index.html")
print(ROOT / "site" / "index.html")
