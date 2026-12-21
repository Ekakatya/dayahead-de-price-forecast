"""""Saving and comparing model versions, so that the evolution of the models stays visible.

Every version has its own name (v01_..., v02_...) and is never overwritten:

  experiments/<version>/            in git      config.json, score.csv, notes.md
  local_data/experiments/<version>/ not in git  forecasts.parquet, models/
  experiments/registry.csv          in git      one line per version with the key metrics
"""

import json
import subprocess
from datetime import date
from pathlib import Path

import pandas as pd

from dayahead.config import EXPERIMENTS_DIR, LOCAL_EXPERIMENTS_DIR, ROOT
from dayahead.validation import forecasts_to_frame, frame_to_forecasts, score_quantiles

BENCHMARKS = ("naive", "seasonal_naive", "naive_q", "seasonal_naive_q")

REGISTRY_METRICS = [
    "MAE", "RMSE", "ME", "rMAE", "pinball", "cover50", "width50", "cover90", "width90",
    "MAE_top5", "MAE_post_spike",
]

NOTES_TEMPLATE = """# {version}

{description}

Date: {date} | code: {commit}

## What changed compared with the previous version

(fill in)

## Hypothesis

(fill in: what should improve and why)

## Results

See score.csv (all models of this run on the validation period) and registry.csv.

## Conclusions

(fill in after looking at the results)
"""


def current_commit() -> str:
    """Short git hash of the code that produced a result ('+dirty' if changes are uncommitted)."""
    try:
        run = {"capture_output": True, "text": True, "check": True, "cwd": ROOT}
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], **run).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], **run).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return f"{commit}+dirty" if dirty else commit


def save_experiment(
    version: str,
    description: str,
    config: dict,
    actual: pd.Series,
    forecasts: dict,
    model_name: str,
    model=None,
    commit: str | None = None,
    root=EXPERIMENTS_DIR,
    local_root=LOCAL_EXPERIMENTS_DIR,
) -> Path:
    """Save one model version: config, scores, forecasts, the model itself and a registry line.

    `model_name` is the entry of `forecasts` that this version is about (the other entries are
    the benchmarks of the same run). `model` (optional) must have a `save(directory)` method.
    A version that already exists is never overwritten.
    """
    folder = Path(root) / version
    local_folder = Path(local_root) / version
    if folder.exists():
        raise FileExistsError(f"{version} already exists; saved versions are never overwritten")
    folder.mkdir(parents=True)
    local_folder.mkdir(parents=True, exist_ok=True)

    commit = commit or current_commit()
    today = date.today().isoformat()
    score = score_quantiles(actual, forecasts)

    info = {
        "version": version,
        "date": today,
        "commit": commit,
        "description": description,
        "model": model_name,
        "hours_scored": int(len(actual)),
        "config": config,
    }
    (folder / "config.json").write_text(json.dumps(info, indent=2, default=str))
    score.round(4).to_csv(folder / "score.csv", index_label="model")
    notes = NOTES_TEMPLATE.format(
        version=version, description=description, date=today, commit=commit
    )
    (folder / "notes.md").write_text(notes)

    forecasts_to_frame(actual, forecasts).to_parquet(local_folder / "forecasts.parquet")
    if model is not None:
        model.save(local_folder / "models")

    row = {"version": version, "date": today, "commit": commit, "model": model_name}
    row |= {"hours": len(actual), "description": description}
    row |= {metric: score.loc[model_name].get(metric) for metric in REGISTRY_METRICS}
    registry_path = Path(root) / "registry.csv"
    registry = load_registry(root)
    pd.concat([registry, pd.DataFrame([row])], ignore_index=True).to_csv(registry_path, index=False)
    return folder


def load_registry(root=EXPERIMENTS_DIR) -> pd.DataFrame:
    """One line per saved version (empty if there is none yet)."""
    path = Path(root) / "registry.csv"
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def load_forecasts(version: str, local_root=LOCAL_EXPERIMENTS_DIR) -> tuple[pd.Series, dict]:
    """The actual prices and the forecasts of every model of a saved version."""
    frame = pd.read_parquet(Path(local_root) / version / "forecasts.parquet")
    return frame_to_forecasts(frame)


def compare_versions(versions, local_root=LOCAL_EXPERIMENTS_DIR) -> pd.DataFrame:
    """Score the models of several saved versions side by side, on the hours they all share.

    Rows: the naive benchmark and every model of every version that is not a benchmark, named
    '<version> | <model>' (so the uncalibrated and the calibrated model of a version both show up).
    rMAE is relative to naive. Because the hours are the common ones, the numbers can differ a
    little from the score.csv of a single version.
    """
    versions = list(versions)
    loaded = {version: load_forecasts(version, local_root) for version in versions}
    common = None
    for actual, _ in loaded.values():
        common = actual.index if common is None else common.intersection(actual.index)
    common = common.sort_values()

    first_actual, first_forecasts = loaded[versions[0]]
    forecasts = {"naive": first_forecasts["naive"].loc[common]}
    for version, (_, version_forecasts) in loaded.items():
        for name, quantiles in version_forecasts.items():
            if name not in BENCHMARKS:
                forecasts[f"{version} | {name}"] = quantiles.loc[common]
    return score_quantiles(first_actual.loc[common], forecasts)