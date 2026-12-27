import pandas as pd

from dayahead.data import day_hours
from dayahead.inputs import known_at, read_inputs, save_inputs, save_versions

RUN1 = pd.Timestamp("2024-03-09 09:15", tz="UTC")
RUN2 = pd.Timestamp("2024-03-09 10:15", tz="UTC")


def load(value):
    hours = day_hours("2024-03-10")
    return {"load": pd.DataFrame({"load_forecast_mw": value}, index=hours), "wind_solar": None}


def test_only_new_and_changed_values_are_written(tmp_path):
    assert save_inputs(tmp_path, load(1.0), RUN1) == 24
    assert save_inputs(tmp_path, load(1.0), RUN2) == 0
    revised = load(1.0)
    revised["load"].iloc[0] = 2.0
    assert save_inputs(tmp_path, revised, RUN2) == 1
    assert len(read_inputs(tmp_path)) == 25
    assert known_at(tmp_path, "2024-03-09 09:15")["load_forecast_mw"].iloc[0] == 1.0
    assert known_at(tmp_path, "2024-03-09 10:15")["load_forecast_mw"].iloc[0] == 2.0


def test_versions_name_the_data_behind_each_stored_model(tmp_path):
    fuels = pd.DataFrame({"ttf": [30.0, 31.0], "co2": [80.0, None]},
                         index=pd.to_datetime(["2024-03-08", "2024-03-09"]))
    path = tmp_path / "versions.csv"
    save_versions(path, RUN1, "2024-03-10", {"lgbm_v05": "stored (late)", "lear": "skipped: x"},
                  {"lgbm_v05": "2024-03-03"}, fuels, "abc1234")
    rows = pd.read_csv(path)
    assert rows["model"].tolist() == ["lgbm_v05"]
    assert rows.loc[0, "ttf_date"] == "2024-03-08"       # the value of the run day is not used
    assert rows.loc[0, "trained_up_to"] == "2024-03-03"
