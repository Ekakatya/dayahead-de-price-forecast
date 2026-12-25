import pandas as pd

from dayahead import storage
from dayahead.pipeline import Source, start_date, update

NOW = pd.Timestamp("2026-12-25 07:00", tz="UTC")


def frame(start, values):
    index = pd.date_range(start, periods=len(values), freq="h", tz="UTC")
    return pd.DataFrame({"x": values}, index=index, dtype=float)


def source(path, fetch, **kwargs):
    return Source("x", path, ["x"], fetch, "2019-01-01", **kwargs)


def test_merge_takes_new_values_but_keeps_old_ones_over_gaps():
    merged = storage.merge(frame("2026-12-01", [1, 2]), frame("2026-12-01", [10, None]))
    assert merged["x"].tolist() == [10, 2]


def test_second_run_adds_no_duplicates(tmp_path):
    item = source(tmp_path / "x.parquet", lambda s, e: frame("2026-12-01", [1, 2, 3]))
    assert update(item, tmp_path, False, NOW)["new rows"] == 3
    assert update(item, tmp_path, False, NOW)["new rows"] == 0
    assert len(storage.read(item.path)) == 3


def test_failure_keeps_the_cache(tmp_path):
    path = tmp_path / "x.parquet"
    storage.write(frame("2026-12-01", [1, 2]), path)

    def broken(start, end):
        raise ConnectionError("offline")

    result = update(source(path, broken), tmp_path, False, NOW)
    assert result["status"] == "ERROR"
    assert result["last date"] == "2026-12-01"
    assert len(storage.read(path)) == 2


def test_start_date_overlaps_the_cache_unless_full(tmp_path):
    item = source(tmp_path / "x.parquet", None)
    cached = frame("2026-12-20", [1])
    assert start_date(cached, item, full=False) == "2026-12-13"
    assert start_date(cached, item, full=True) == "2019-01-01"
    assert start_date(None, item, full=False) == "2019-01-01"


def test_snapshot_logs_tomorrow_also_when_missing(tmp_path):
    for start, expected in (("2026-12-25 23:00", 24), ("2026-12-20", 0)):
        item = source(
            tmp_path / "x.parquet", lambda s, e, start=start: frame(start, [1.0] * 24),
            snapshot=True,
        )
        assert update(item, tmp_path, False, NOW)["tomorrow rows"] == expected
    assert pd.read_csv(tmp_path / "log.csv")["rows"].tolist() == [24, 0]
    assert len(list((tmp_path / "x").glob("*.parquet"))) == 1
