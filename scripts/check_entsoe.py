import os

import pandas as pd
from dotenv import load_dotenv
from entsoe import EntsoePandasClient

load_dotenv()
client = EntsoePandasClient(api_key=os.environ["ENTSOE_TOKEN"])

start = pd.Timestamp("2026-12-01", tz="Europe/Brussels")
end = pd.Timestamp("2026-12-02", tz="Europe/Brussels")

prices = client.query_day_ahead_prices("DE_LU", start=start, end=end)
print(prices.head())
print("rows:", len(prices), "| duplicated index:", prices.index.duplicated().sum())