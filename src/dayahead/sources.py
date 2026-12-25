"""Fuel and carbon prices: TTF gas (Yahoo Finance) and EUA (EEX auction reports over HTTP).

Both are daily series indexed by date. A forecast for delivery day T is issued on D = T - 1 in
the morning, so only values dated before D may be used.
"""

from io import BytesIO

import numpy as np
import pandas as pd
import requests

from dayahead.config import LOCAL_DATA_DIR, LOCAL_TZ

FUELS_PATH = LOCAL_DATA_DIR / "fuels_daily.parquet"
# one public file per year, updated by EEX during the year
EEX_URL = ("https://public.eex-group.com/eex/eua-auction-report/"
           "emission-spot-primary-market-auction-report-{year}-data.{extension}")

# older than this the value counts as missing (EUA auctions pause for weeks around New Year)
MAX_AGE_DAYS = {"ttf": 10, "co2": 35}


def fetch_ttf(start: str) -> pd.Series:
    """Daily close of the TTF front-month future, EUR/MWh. Unofficial source."""
    import yfinance as yf

    close = yf.Ticker("TTF=F").history(start=start, auto_adjust=False)["Close"].dropna()
    if close.empty:
        raise RuntimeError("Yahoo Finance returned no TTF data")
    close.index = close.index.tz_localize(None).normalize()
    return close.rename("ttf")


def fetch_co2(first_year: int, last_year: int) -> pd.Series:
    """EUA auction prices of all years from first_year to last_year, downloaded from EEX.

    The report of last_year may not exist yet in early January; any other failure raises.
    """
    reports = []
    for year in range(first_year, last_year + 1):
        url = EEX_URL.format(year=year, extension="xls" if year < 2020 else "xlsx")
        response = requests.get(url, timeout=60)
        if response.status_code == 404 and year == last_year and reports:
            break
        response.raise_for_status()
        reports.append(read_eex_report(BytesIO(response.content)))
    return pd.concat(reports).groupby(level=0).mean()


def read_eex_report(source) -> pd.Series:
    """EUA auction price per auction date, EUR/t, from one EEX report (path or file object)."""
    raw = pd.read_excel(source, header=None)
    for row_number, row in raw.iterrows():
        names = [str(v).strip().lower() for v in row]
        dates = [i for i, n in enumerate(names) if n == "date"]
        prices = [i for i, n in enumerate(names) if n.startswith("auction price")]
        if dates and prices:
            header = row_number
            break
    else:
        raise ValueError("EEX report: no header row with 'Date' and 'Auction Price'")
    body = raw.iloc[header + 1 :]
    series = pd.Series(
        pd.to_numeric(body.iloc[:, prices[0]], errors="coerce").to_numpy(),
        index=pd.to_datetime(body.iloc[:, dates[0]], errors="coerce"),
        name="co2",
    )
    series = series[series.index.notna()].dropna()
    return series.groupby(series.index.normalize()).mean()


def add_fuel_features(fundamentals: pd.DataFrame, fuels: pd.DataFrame) -> pd.DataFrame:
    """Add ttf_last, ttf_change_5d and co2_last to the hourly fundamentals.

    fuels: daily columns `ttf` and `co2`, indexed by date (gaps are NaN).
    """
    days = fundamentals.index.tz_convert(LOCAL_TZ).tz_localize(None).normalize()
    issue_days = days - pd.Timedelta(days=1)
    ttf = fuels["ttf"].dropna().sort_index()
    inputs = {
        "ttf_last": (ttf, "ttf"),
        "ttf_change_5d": (ttf.pct_change(5, fill_method=None), "ttf"),
        "co2_last": (fuels["co2"].dropna().sort_index(), "co2"),
    }
    result = fundamentals.copy()
    for column, (series, source) in inputs.items():
        position = series.index.searchsorted(issue_days, side="left") - 1   # strictly before D
        values = np.full(len(days), np.nan)
        found = position >= 0
        age = issue_days[found] - series.index[position[found]]
        values[found] = np.where(
            age <= pd.Timedelta(days=MAX_AGE_DAYS[source]),
            series.to_numpy()[position[found]],
            np.nan,
        )
        result[column] = values
    return result
