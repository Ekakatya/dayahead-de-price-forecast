"""Morning check: download the last weeks of every source, check them, keep tomorrow's forecasts.

Needs no cache, only ENTSOE_TOKEN. The table goes to stdout (the run summary on GitHub).
Exit code 1 if a required source could not be downloaded.
"""

import sys

import pandas as pd
from entsoe.exceptions import NoMatchingDataError

from dayahead import monitoring, pipeline
from dayahead.config import LOCAL_DATA_DIR, LOCAL_TZ

now = pd.Timestamp.now(tz="UTC")
today = now.tz_convert(LOCAL_TZ).normalize()
start = f"{today - pd.Timedelta(days=60):%Y-%m-%d}"
end = f"{today + pd.Timedelta(days=2):%Y-%m-%d}"

rows, errors, tomorrow = [], [], []
failed = False
for source in pipeline.default_sources():
    frame = None
    try:
        try:
            frame = source.fetch(start, end)
        except NoMatchingDataError:       # not published yet
            frame = pd.DataFrame(columns=source.columns, index=pd.DatetimeIndex([], tz="UTC"),
                                 dtype=float)
        if source.snapshot:
            count = pipeline.save_snapshot(frame, source.name, LOCAL_DATA_DIR / "snapshots", now)
            tomorrow.append(f"- {source.name}: {count} rows for tomorrow")
    except Exception as error:            # the other sources must still be checked
        failed = failed or source.required
        errors.append(f"- {source.name}: {type(error).__name__}: "
                      f"{monitoring.redact(str(error))}")
    rows.append(monitoring.check(source.name, frame, today))

print(f"### Data check, {now:%Y-%m-%d %H:%M} UTC\n")
print(monitoring.as_markdown(rows))
print("\n" + "\n".join(tomorrow))
if errors:
    print("\n#### Download errors\n\n" + "\n".join(errors))
sys.exit(1 if failed else 0)
