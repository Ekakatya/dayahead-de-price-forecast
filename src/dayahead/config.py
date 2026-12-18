"""Project-wide constants: market zone, time zone, paths."""

from pathlib import Path

# --- Market ---
ZONE = "DE_LU"                 # bidding zone Germany-Luxembourg
LOCAL_TZ = "Europe/Berlin"     # market local time (display / day boundaries)
HISTORY_START = "2019-01-01"   # start of the history we download

# --- Paths ---
ROOT = Path(__file__).resolve().parents[2]
LOCAL_DATA_DIR = ROOT / "local_data"          # local only, in .gitignore
RAW_PRICES_PATH = LOCAL_DATA_DIR / "prices_raw.parquet"      # original resolution, untouched
PRICES_PATH = LOCAL_DATA_DIR / "prices_hourly.parquet"       # hourly version for the first model
RAW_LOAD_PATH = LOCAL_DATA_DIR / "load_forecast_raw.parquet"
RAW_WIND_SOLAR_PATH = LOCAL_DATA_DIR / "wind_solar_forecast_raw.parquet"
FUNDAMENTALS_PATH = LOCAL_DATA_DIR / "fundamentals_hourly.parquet"   # load + wind + solar, hourly

# saved model versions
EXPERIMENTS_DIR = ROOT / "experiments"                    # small files, in git
LOCAL_EXPERIMENTS_DIR = LOCAL_DATA_DIR / "experiments"    # forecasts and model files, not in git

# rolling calibration of the quantiles
CALIBRATION_WINDOW_DAYS = 90    # recent days whose misses are used
CALIBRATION_MIN_DAYS = 30       # until this many out-of-sample days exist, no calibration
