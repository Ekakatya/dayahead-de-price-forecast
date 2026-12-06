"""Project-wide constants: market zone, time zone, paths."""

from pathlib import Path

# --- Market ---
ZONE = "DE_LU"                 # bidding zone Germany-Luxembourg
LOCAL_TZ = "Europe/Berlin"     # market local time (display / day boundaries)
HISTORY_START = "2019-01-01"   # start of the history we download

# --- Paths ---
ROOT = Path(__file__).resolve().parents[2]
LOCAL_DATA_DIR = ROOT / "local_data"          # local only, in .gitignore

RAW_PRICES_PATH = LOCAL_DATA_DIR / "prices_raw.parquet"      # исходное разрешение
PRICES_PATH = LOCAL_DATA_DIR / "prices_hourly.parquet"       # часовая версия для первой модели