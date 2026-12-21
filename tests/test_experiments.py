import json

import pandas as pd
import pytest

from dayahead.experiments import compare_versions, load_forecasts, load_registry, save_experiment

LEVELS = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]


def tiny_results():
    """Four hours: naive has only a median, the model has all quantiles; MAE 2.5 and 1.0."""
    idx = pd.date_range("2026-12-01", periods=4, freq="h", tz="UTC")
    actual = pd.Series([10.0, 20.0, 30.0, 40.0], index=idx)
    naive_q = pd.DataFrame({0.5: [12.0, 18.0, 35.0, 39.0]}, index=idx)
    rows = [
        [-2, 2, 8, 11, 12, 18, 22],
        [8, 12, 15, 19, 19.5, 28, 32],
        [18, 22, 26, 31, 34, 38, 42],
        [28, 32, 35, 39, 39.5, 48, 52],
    ]
    model_q = pd.DataFrame(rows, index=idx, columns=LEVELS)
    return actual, {"naive": naive_q, "model": model_q}


def save(tmp_path, version, **kwargs):
    actual, forecasts = tiny_results()
    return save_experiment(
        version, f"description of {version}", {"window": 90}, actual, forecasts, "model",
        commit="abc123", root=tmp_path / "experiments", local_root=tmp_path / "local", **kwargs,
    )


def test_a_saved_version_has_config_scores_notes_and_forecasts(tmp_path):
    folder = save(tmp_path, "v01_test")

    config = json.loads((folder / "config.json").read_text())
    assert config["version"] == "v01_test"
    assert config["commit"] == "abc123"
    assert config["description"] == "description of v01_test"
    assert config["config"] == {"window": 90}

    score = pd.read_csv(folder / "score.csv", index_col="model")
    assert score.loc["model", "MAE"] == pytest.approx(1.0)
    assert score.loc["naive", "MAE"] == pytest.approx(2.5)
    assert "description of v01_test" in (folder / "notes.md").read_text()
    assert (tmp_path / "local" / "v01_test" / "forecasts.parquet").exists()


def test_registry_has_one_line_per_version_with_the_key_metrics(tmp_path):
    save(tmp_path, "v01_test")
    save(tmp_path, "v02_test")
    registry = load_registry(tmp_path / "experiments")

    assert list(registry["version"]) == ["v01_test", "v02_test"]
    assert registry.loc[0, "MAE"] == pytest.approx(1.0)
    assert registry.loc[0, "rMAE"] == pytest.approx(0.4)        # 1.0 / 2.5
    assert registry.loc[0, "cover90"] == pytest.approx(1.0)
    assert registry.loc[0, "commit"] == "abc123"


def test_a_saved_version_is_never_overwritten(tmp_path):
    save(tmp_path, "v01_test")
    with pytest.raises(FileExistsError):
        save(tmp_path, "v01_test")
    assert len(load_registry(tmp_path / "experiments")) == 1


def test_saved_forecasts_can_be_loaded_again(tmp_path):
    save(tmp_path, "v01_test")
    actual, forecasts = tiny_results()
    actual_back, forecasts_back = load_forecasts("v01_test", local_root=tmp_path / "local")

    pd.testing.assert_series_equal(actual, actual_back, check_freq=False, check_names=False)
    for name, frame in forecasts.items():
        pd.testing.assert_frame_equal(frame, forecasts_back[name], check_freq=False)


def test_the_registry_is_empty_before_the_first_version(tmp_path):
    assert load_registry(tmp_path / "nothing_here").empty


def test_versions_are_compared_side_by_side_on_their_common_hours(tmp_path):
    save(tmp_path, "v01_test")                       # 4 hours; model median errors 1, 1, 1, 1
    actual, forecasts = tiny_results()
    keep = actual.index[1:]                          # the second version lacks the first hour
    actual_b = actual.loc[keep]
    model_b = pd.DataFrame(
        {level: actual_b + 2 + (level - 0.5) * 10 for level in LEVELS}, index=keep
    )
    forecasts_b = {"naive": forecasts["naive"].loc[keep], "model": model_b}
    save_experiment(
        "v02_test", "second", {}, actual_b, forecasts_b, "model",
        commit="abc123", root=tmp_path / "experiments", local_root=tmp_path / "local",
    )

    table = compare_versions(["v01_test", "v02_test"], local_root=tmp_path / "local")

    assert list(table.index) == ["naive", "v01_test | model", "v02_test | model"]
    # the three common hours: naive misses 2, 5 and 1; v01 misses 1, 1, 1; v02 misses 2, 2, 2
    assert table.loc["naive", "MAE"] == pytest.approx(8 / 3)
    assert table.loc["v01_test | model", "MAE"] == pytest.approx(1.0)
    assert table.loc["v02_test | model", "MAE"] == pytest.approx(2.0)
    assert table.loc["v01_test | model", "rMAE"] == pytest.approx(3 / 8)
    assert table.loc["v02_test | model", "rMAE"] == pytest.approx(6 / 8)
