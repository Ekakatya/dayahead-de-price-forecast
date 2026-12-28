import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "check_alert", Path(__file__).parents[1] / "scripts" / "check_alert.py"
)
check_alert = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check_alert)


def test_only_on_time_forecasts_of_the_delivery_day_count(tmp_path):
    path = tmp_path / "final.csv"
    path.write_text(
        "delivery_day,model,on_time,q50\n"
        "2024-03-10,LEAR,True,50.0\n"
        "2024-03-10,LightGBM,False,50.0\n"
        "2024-03-09,LightGBM,True,50.0\n",
        encoding="utf-8",
    )
    assert check_alert.missing_lines(path, "2024-03-10") == ["LightGBM"]
    assert check_alert.missing_lines(tmp_path / "none.csv", "2024-03-10") == ["LEAR", "LightGBM"]
