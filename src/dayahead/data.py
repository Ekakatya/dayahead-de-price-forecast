"""Loading data from ENTSO-E and basic quality checks."""

import os

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from entsoe import EntsoePandasClient
from entsoe.exceptions import NoMatchingDataError
from tenacity import retry, retry_if_not_exception_type, stop_after_attempt, wait_exponential

from dayahead.config import LOCAL_TZ, ZONE

# Retry on anything except "no data": an empty answer will not fill up by asking again.
_retry = retry(
    stop=stop_after_attempt(4),
    wait=wait_exponential(multiplier=2, min=2, max=60),
    retry=retry_if_not_exception_type(NoMatchingDataError),
    reraise=True,
)

# ENTSO-E column name -> our column name
WIND_SOLAR_COLUMNS = {
    "Solar": "solar_mw",
    "Wind Onshore": "wind_onshore_mw",
    "Wind Offshore": "wind_offshore_mw",
}


def _client() -> EntsoePandasClient:
    load_dotenv()
    return EntsoePandasClient(api_key=os.environ["ENTSOE_TOKEN"])


def _window(start: str, end: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    return pd.Timestamp(start, tz=LOCAL_TZ), pd.Timestamp(end, tz=LOCAL_TZ)


def _cut_to_utc(data, start: pd.Timestamp, end: pd.Timestamp):
    """Keep [start, end) and express the index in UTC.

    entsoe-py also returns the first interval of the end day, so it is cut off here.
    """
    return data[(data.index >= start) & (data.index < end)].tz_convert("UTC")


def _as_load_series(data) -> pd.Series:
    """entsoe-py returns a one-column DataFrame (or a Series) for the load forecast."""
    if isinstance(data, pd.DataFrame):
        data = data.iloc[:, 0]
    return data.rename("load_forecast_mw")


def _as_wind_solar_frame(data: pd.DataFrame) -> pd.DataFrame:
    """Rename columns; a type missing in the answer becomes an all-NaN column."""
    frame = data.rename(columns=WIND_SOLAR_COLUMNS)
    return frame.reindex(columns=list(WIND_SOLAR_COLUMNS.values()))


@_retry
def fetch_day_ahead_prices(start: str, end: str) -> pd.Series:
    """Day-ahead prices for DE-LU, EUR/MWh, index in UTC.

    start, end: local dates 'YYYY-MM-DD'; end is EXCLUSIVE.
    The raw resolution is kept (hourly before Oct 2025, 15 min after).
    """
    s, e = _window(start, end)
    prices = _client().query_day_ahead_prices(ZONE, start=s, end=e)
    return _cut_to_utc(prices, s, e).rename("price_eur_mwh")


@_retry
def fetch_load_forecast(start: str, end: str) -> pd.Series:
    """Day-ahead load forecast for DE-LU, MW, index in UTC. Same date rules as the prices."""
    s, e = _window(start, end)
    data = _client().query_load_forecast(ZONE, start=s, end=e)
    return _as_load_series(_cut_to_utc(data, s, e))


@_retry
def fetch_wind_solar_forecast(start: str, end: str) -> pd.DataFrame:
    """Day-ahead solar and wind forecasts for DE-LU, MW, index in UTC.

    Columns: solar_mw, wind_onshore_mw, wind_offshore_mw.
    """
    s, e = _window(start, end)
    data = _client().query_wind_and_solar_forecast(ZONE, start=s, end=e)
    return _as_wind_solar_frame(_cut_to_utc(data, s, e))


def day_hours(target_date: str) -> pd.DatetimeIndex:
    """UTC hourly timestamps of one local (Europe/Berlin) calendar day: 23, 24 or 25 hours."""
    start = pd.Timestamp(target_date).tz_localize(LOCAL_TZ)
    end = (pd.Timestamp(target_date) + pd.Timedelta(days=1)).tz_localize(LOCAL_TZ)
    return pd.date_range(start, end, freq="h", inclusive="left").tz_convert("UTC")


def values_days_ago(series: pd.Series, index: pd.DatetimeIndex, days: int) -> np.ndarray:
    """Value at the same LOCAL clock time `days` days earlier, for each timestamp in `index`.

    `series` and `index` are in UTC. Shifting by local calendar days (not by 24 h) keeps hours
    aligned across DST changes. Repeated autumn hour -> its first occurrence; skipped spring
    hour -> the next hour. Missing values stay NaN.
    """
    wall = index.tz_convert(LOCAL_TZ).tz_localize(None) - pd.Timedelta(days=days)
    source = wall.tz_localize(
        LOCAL_TZ,
        ambiguous=np.ones(len(wall), dtype=bool),
        nonexistent="shift_forward",
    )
    return series.reindex(source.tz_convert("UTC")).to_numpy()


def to_hourly(data: pd.Series | pd.DataFrame) -> pd.Series | pd.DataFrame:
    """Aggregate to hourly mean. Missing hours stay as NaN so checks can see them."""
    return data.resample("1h").mean()


def missing_hours_by_day(
    hourly: pd.Series | pd.DataFrame, start: str | None = None, end: str | None = None
) -> pd.Series:
    """Number of missing hours per local day, only for days where something is missing.

    start, end: first and last local date ('YYYY-MM-DD', both included). If given, the data is
    compared with the full expected hourly grid, so days missing at the edges show up too.
    For a DataFrame an hour counts as missing when ANY column is missing.
    """
    if start is not None and end is not None:
        grid = pd.date_range(day_hours(start)[0], day_hours(end)[-1], freq="h")
        hourly = hourly.reindex(grid)
    missing = hourly.isna()
    if isinstance(missing, pd.DataFrame):
        missing = missing.any(axis=1)
    by_day = missing.groupby(missing.index.tz_convert(LOCAL_TZ).date).sum()
    return by_day[by_day > 0]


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
