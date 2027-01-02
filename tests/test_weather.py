import numpy as np
import pandas as pd

from dayahead import weather


def fake_payload(url, params):
    index = pd.date_range(params["start_date"], params["end_date"] + " 23:00", freq="h")
    hourly = {"time": [f"{t:%Y-%m-%dT%H:%M}" for t in index]}
    for name in params["hourly"].split(","):
        hourly[name] = [float(len(url))] * len(index)
    return [{"hourly": hourly}] * len(weather.POINTS)


def test_evaluation_uses_the_48_hour_old_run(monkeypatch):
    asked = []

    def request(url, params):
        asked.append((url, params["hourly"]))
        return fake_payload(url, params)

    monkeypatch.setattr(weather, "_request", request)
    table = weather.fetch("2024-01-01", "2024-01-02", lead_days=2)
    assert asked[0][0] == weather.PREVIOUS_URL
    assert all(name.endswith("_previous_day2") for name in asked[0][1].split(","))
    assert table.shape == (48, len(weather.POINTS) * len(weather.VARIABLES))


def test_capacity_only_looks_back():
    index = pd.date_range("2023-01-01", periods=24 * 60, freq="h", tz="UTC")
    series = pd.Series(1.0, index=index)
    series.iloc[24 * 50] = 100.0
    result = weather.capacity(series)
    assert result.iloc[24 * 50 + 47] == 1.0
    assert result.iloc[24 * 50 + 48] == 100.0


def test_proxy_learns_wind_from_weather():
    rng = np.random.default_rng(0)
    index = pd.date_range("2022-12-01", "2023-12-01", freq="h", tz="UTC")
    wind = pd.Series(rng.uniform(2, 12, len(index)), index=index)
    table = pd.DataFrame(
        {f"{v}_{p}": wind for v in weather.VARIABLES for p in range(len(weather.POINTS))},
        index=index,
    )
    generation = pd.DataFrame({t: wind * 1000 for t in weather.TARGETS})
    models = weather.fit(table, generation)
    result = weather.predict(models, table, generation).iloc[24 * 200:]
    error = (result["wind_onshore_mw"] - generation["wind_onshore_mw"].reindex(result.index)).abs()
    assert error.mean() < 700
