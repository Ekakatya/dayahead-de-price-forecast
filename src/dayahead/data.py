"""Loading day-ahead prices from ENTSO-E and basic quality checks."""

import os

import pandas as pd
from dotenv import load_dotenv
from entsoe import EntsoePandasClient
from tenacity import retry, stop_after_attempt, wait_exponential

from dayahead.config import LOCAL_TZ, ZONE


def _client() -> EntsoePandasClient:
    load_dotenv()
    return EntsoePandasClient(api_key=os.environ["ENTSOE_TOKEN"])


@retry(stop=stop_after_attempt(4), wait=wait_exponential(multiplier=2, min=2, max=60), reraise=True)
def fetch_day_ahead_prices(start: str, end: str) -> pd.Series:
    """Day-ahead prices for DE-LU, EUR/MWh, index in UTC.

    start, end: local dates 'YYYY-MM-DD'; end is EXCLUSIVE.
    The raw resolution is kept (hourly before Oct 2025, 15 min after).
    """
    s = pd.Timestamp(start, tz=LOCAL_TZ)
    e = pd.Timestamp(end, tz=LOCAL_TZ)
    prices = _client().query_day_ahead_prices(ZONE, start=s, end=e)
    # entsoe-py includes the first interval of the end day: cut it off
    prices = prices[(prices.index >= s) & (prices.index < e)]
    prices.index = prices.index.tz_convert("UTC")
    return prices.rename("price_eur_mwh")


def day_hours(target_date: str) -> pd.DatetimeIndex:
    """UTC hourly timestamps of one local (Europe/Berlin) calendar day: 23, 24 or 25 hours."""
    start = pd.Timestamp(target_date).tz_localize(LOCAL_TZ)
    end = (pd.Timestamp(target_date) + pd.Timedelta(days=1)).tz_localize(LOCAL_TZ)
    return pd.date_range(start, end, freq="h", inclusive="left").tz_convert("UTC")


def to_hourly(prices: pd.Series) -> pd.Series:
    """Aggregate to hourly mean. Missing hours stay as NaN so checks can see them."""
    return prices.resample("1h").mean()


def check_prices(hourly: pd.Series) -> dict:
    """Basic quality numbers; structured checks come later."""
    return {
        "n_rows": int(len(hourly)),
        "missing_share": float(hourly.isna().mean()),
        "n_duplicated_index": int(hourly.index.duplicated().sum()),
        "min": float(hourly.min()),
        "max": float(hourly.max()),
        "first": hourly.index.min(),
        "last": hourly.index.max(),
    }

