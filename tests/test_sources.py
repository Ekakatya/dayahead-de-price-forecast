from io import BytesIO

import pandas as pd

from dayahead import sources
from dayahead.data import day_hours
from dayahead.sources import add_fuel_features, fetch_co2, read_eex_report

DATES = pd.date_range("2024-03-01", "2024-03-20", freq="D")


def fuels():
    return pd.DataFrame({"ttf": range(20, 40), "co2": range(60, 80)}, index=DATES, dtype=float)


def hourly(day):
    return pd.DataFrame(index=day_hours(day))


def test_uses_only_values_before_the_issue_day():
    # delivery 11 March, issued on 10 March: the last usable value is from 9 March
    result = add_fuel_features(hourly("2024-03-11"), fuels())
    assert (result["ttf_last"] == 28).all()
    assert (result["co2_last"] == 68).all()


def test_later_values_change_nothing():
    changed = fuels()
    changed.loc["2024-03-10":] = 9999.0
    pd.testing.assert_frame_equal(
        add_fuel_features(hourly("2024-03-11"), fuels()),
        add_fuel_features(hourly("2024-03-11"), changed),
    )


def test_stale_value_is_missing():
    result = add_fuel_features(hourly("2024-04-10"), fuels())
    assert result["ttf_last"].isna().all()
    assert (result["co2_last"] == 79).all()


def test_reads_report_with_title_rows(tmp_path):
    path = tmp_path / "report.xlsx"
    pd.DataFrame(
        [
            ["EEX report", None],
            ["Date", "Auction Price €/tCO2"],
            [pd.Timestamp("2024-03-01"), 60.0],
            [pd.Timestamp("2024-03-01"), 62.0],
        ]
    ).to_excel(path, header=False, index=False)
    assert read_eex_report(path).to_dict() == {pd.Timestamp("2024-03-01"): 61.0}


def test_downloads_every_year_and_tolerates_a_missing_new_year(monkeypatch):
    def fake_get(url, timeout):
        year = 2025 if "2025" in url else 2026
        buffer = BytesIO()
        pd.DataFrame(
            [["Date", "Auction Price"], [pd.Timestamp(f"{year}-12-01"), 80.0]]
        ).to_excel(buffer, header=False, index=False)

        class Response:
            status_code = 404 if "2027" in url else 200
            content = buffer.getvalue()

            def raise_for_status(self):
                assert self.status_code == 200

        return Response()

    monkeypatch.setattr(sources.requests, "get", fake_get)
    result = fetch_co2(2025, 2027)
    assert list(result.index.year) == [2025, 2026]
