"""Update every data source and print a report.

Usage:
    python scripts/update_data.py          # only the new days
    python scripts/update_data.py --full   # the whole history again

Exit code 1 if a required source failed. Run it every morning: what ENTSO-E showed for tomorrow
is logged in local_data/snapshots/log.csv.
"""

import argparse
import sys

import pandas as pd

from dayahead import pipeline
from dayahead.config import LOCAL_DATA_DIR

parser = argparse.ArgumentParser(description="Update the data caches.")
parser.add_argument("--full", action="store_true", help="download the whole history again")
args = parser.parse_args()

results = []
for source in pipeline.default_sources():
    print(f"updating {source.name} ...", flush=True)
    now = pd.Timestamp.now(tz="UTC")
    results.append(pipeline.update(source, LOCAL_DATA_DIR / "snapshots", args.full, now))
pipeline.build_hourly()

report = pd.DataFrame(results)
print()
print(report.drop(columns="message").to_string(index=False))
for row in results:
    if row["message"]:
        print(f"\n{row['source']}: {row['message']}")
sys.exit(1 if any(r["required"] and r["status"] != "OK" for r in results) else 0)
