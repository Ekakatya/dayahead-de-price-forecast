import pandas as pd

from dayahead.dashboard import build
from dayahead.final import BEFORE, pick, update_final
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


def test_fallback_uses_the_best_variant_that_was_on_time():
    rows = pd.DataFrame({
        "delivery_day": ["d1", "d1", "d2", "d2"],
        "model": ["lgbm_nw", "lgbm_v05", "lgbm_nw", "lgbm_v05"],
        "on_time": [True, False, True, True],
    })
    chosen = pick(rows, BEFORE, on_time_only=True).sort_values("delivery_day")
    assert chosen["variant"].tolist() == ["lgbm_nw", "lgbm_v05"]
    assert set(chosen["model"]) == {"LightGBM"}


def _rows(model, on_time, value):
    hours = pd.date_range("2024-03-09 23:00", periods=24, freq="h", tz="UTC")
    rows = pd.DataFrame({"delivery_day": "2024-03-10", "hour_utc": hours, "model": model,
                         "kind": "live", "issued_at_utc": "x", "on_time": on_time})
    rows[Q_COLUMNS + RAW_COLUMNS] = value
    return rows


def test_final_is_upgraded_before_the_auction_only(tmp_path):
    path = tmp_path / "final.csv"
    journal = _rows("lgbm_nw", True, 1.0)
    assert set(update_final(journal, path)["variant"]) == {"lgbm_nw"}
    # the evening model is better but late: the decision stays
    journal = pd.concat([journal, _rows("lgbm_v05", False, 2.0)])
    assert set(update_final(journal, path)["variant"]) == {"lgbm_nw"}
    # a better model that was still in time replaces it
    journal = pd.concat([journal, _rows("lgbm_v04", True, 3.0)])
    final = update_final(journal, path)
    assert set(final["variant"]) == {"lgbm_v04"}
    assert len(final) == 24
