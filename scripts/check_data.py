"""Check the local caches (run update_data.py first) and write local_data/quality_report.md."""

import pandas as pd

from dayahead import monitoring, pipeline, storage
from dayahead.config import LOCAL_DATA_DIR, LOCAL_TZ

today = pd.Timestamp.now(tz=LOCAL_TZ).normalize()
rows, history = [], []
for source in pipeline.default_sources():
    cached = storage.read(source.path)
    frame = None
    if cached is not None and set(source.columns) <= set(cached.columns):
        frame = cached[source.columns]
    rows.append(monitoring.check(source.name, frame, today))
    if frame is not None and source.name in monitoring.HOURLY_SOURCES:
        first = frame.dropna(how="all").index.min().tz_convert(LOCAL_TZ)
        gaps = [monitoring.hour_gaps(frame[c], f"{first:%Y-%m-%d}", f"{today:%Y-%m-%d}")
                for c in frame]
        history.append({"source": source.name,
                        "since": f"{first:%Y-%m-%d}",
                        "missing h": max(len(m) for m, _ in gaps),
                        "incomplete h": max(len(i) for _, i in gaps)})

report = f"## Last {monitoring.WINDOW_DAYS} days\n\n{monitoring.as_markdown(rows)}\n"
if history:
    report += f"\n## Whole history (worst column)\n\n{monitoring.as_markdown(history)}\n"
(LOCAL_DATA_DIR / "quality_report.md").write_text(report, encoding="utf-8")
print(report)
