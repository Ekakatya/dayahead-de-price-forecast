import pandas as pd

from dayahead.alerts import build_alerts

NOW = pd.Timestamp("2024-03-10 11:00", tz="Europe/Berlin").tz_convert("UTC")


def write(folder, name, rows):
    pd.DataFrame(rows).to_csv(folder / name, index=False)


def test_missing_late_and_failed_forecasts_raise_alerts(tmp_path):
    write(tmp_path, "final.csv", [
        {"delivery_day": "2024-03-10", "model": "LEAR", "on_time": True},
        {"delivery_day": "2024-03-10", "model": "LightGBM", "on_time": False},
        {"delivery_day": "2024-03-11", "model": "LEAR", "on_time": True},
    ])
    write(tmp_path, "runs.csv", [
        {"delivery_day": "2024-03-11", "model": "lgbm_nw", "status": "failed: ValueError"},
    ])
    found = {(a["delivery day"], a["alert"], a["source"]) for a in build_alerts(tmp_path, NOW)}
    assert found == {
        ("2024-03-10", "forecast missing", "LightGBM"),
        ("2024-03-11", "forecast missing", "LightGBM"),
        ("2024-03-11", "model failed", "lgbm_nw"),
    }


def test_tomorrow_is_not_judged_early_in_the_morning(tmp_path):
    write(tmp_path, "final.csv", [
        {"delivery_day": "2024-03-10", "model": m, "on_time": True} for m in ("LEAR", "LightGBM")
    ])
    early = pd.Timestamp("2024-03-10 08:00", tz="Europe/Berlin").tz_convert("UTC")
    assert build_alerts(tmp_path, early) == []
    assert len(build_alerts(tmp_path, NOW)) == 2
