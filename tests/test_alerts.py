import pandas as pd

from dayahead.alerts import build_alerts


def at(text):
    return pd.Timestamp(text, tz="Europe/Berlin").tz_convert("UTC")


def write(folder, name, rows):
    pd.DataFrame(rows).to_csv(folder / name, index=False)


def test_alert_only_when_both_lines_are_missing(tmp_path):
    write(tmp_path, "final.csv", [
        {"delivery_day": "2026-12-29", "model": "LEAR", "on_time": True},
        {"delivery_day": "2026-12-30", "model": "LightGBM", "on_time": False},
    ])
    write(tmp_path, "runs.csv", [
        {"run_at": "2026-12-29 10:15", "delivery_day": "2026-12-30", "model": "lear_nw",
         "status": "skipped: forecasts for the delivery day not published"},
    ])
    found = build_alerts(tmp_path, at("2026-12-29 11:30"))
    assert [a["delivery day"] for a in found] == ["2026-12-30"]
    assert found[0]["time (Germany)"] == "29.12 11:15"
    assert "lear_nw: skipped" in found[0]["reason"]


def test_tomorrow_is_not_judged_before_the_last_morning_run(tmp_path):
    assert build_alerts(tmp_path, at("2026-12-28 10:00")) == []
    assert len(build_alerts(tmp_path, at("2026-12-28 11:30"))) == 1
