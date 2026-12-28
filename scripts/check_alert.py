"""Fail if neither LEAR nor LightGBM has a forecast for tomorrow, made before the auction.

Reads live/final.csv. Uses the standard library only, so it needs no installation.
Exit code 1 = alert: GitHub then sends an e-mail about the failed run.
"""

import csv
import sys
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

REQUIRED = ("LEAR", "LightGBM")
FINAL = Path(__file__).resolve().parents[1] / "live" / "final.csv"


def missing_lines(path: Path, delivery: str) -> list[str]:
    """The lines without an on-time forecast for the delivery day."""
    found = set()
    if path.exists():
        with path.open(newline="", encoding="utf-8") as file:
            for row in csv.DictReader(file):
                if row["delivery_day"] == delivery and row["on_time"] == "True" and row["q50"]:
                    found.add(row["model"])
    return [line for line in REQUIRED if line not in found]


def main() -> int:
    now = datetime.now(ZoneInfo("Europe/Berlin"))
    delivery = f"{now + timedelta(days=1):%Y-%m-%d}"
    missing = missing_lines(FINAL, delivery)
    if len(missing) < len(REQUIRED):      # one of the two is enough
        print(f"OK: there is a forecast for {delivery} ({now:%H:%M} German time). "
              f"Missing: {', '.join(missing) or 'none'}.")
        return 0
    message = (f"No forecast before the auction for {delivery} from LEAR or LightGBM "
               f"(checked {now:%H:%M} German time).")
    print(f"::error title=Forecast missing::{message}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
