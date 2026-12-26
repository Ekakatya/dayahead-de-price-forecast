import pandas as pd

from dayahead.dashboard import build
from dayahead.live import KEY_COLUMNS, Q_COLUMNS, RAW_COLUMNS, write_journal


def test_empty_folder_still_gives_a_page(tmp_path):
    build(tmp_path, pd.Series(dtype=float), tmp_path / "index.html")
    assert "__DATA__" not in (tmp_path / "index.html").read_text(encoding="utf-8")


def test_forecasts_errors_and_quality_are_on_the_page(tmp_path):
    hours = pd.date_range("2024-03-09 23:00", periods=24, freq="h", tz="UTC")
    rows = pd.DataFrame({"delivery_day": "2024-03-10", "hour_utc": hours, "model": "naive_q",
                         "kind": "live", "issued_at_utc": "2024-03-09 07:30", "on_time": True})
    rows[Q_COLUMNS + RAW_COLUMNS] = 50.0
    write_journal(rows[KEY_COLUMNS + Q_COLUMNS + RAW_COLUMNS], tmp_path / "journal")
    pd.DataFrame([{"checked_at": "2024-03-09 07:30", "source": "load", "status": "WARN"}]
                 ).to_csv(tmp_path / "quality.csv", index=False)
    build(tmp_path, pd.Series(60.0, index=hours), tmp_path / "index.html")
    page = (tmp_path / "index.html").read_text(encoding="utf-8")
    assert '"MAE": 10.0' in page
    assert '"WARN"' in page
