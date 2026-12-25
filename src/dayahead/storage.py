"""Local parquet caches: read, merge new rows in, write without ever leaving a broken file."""

import os
from pathlib import Path

import pandas as pd


def read(path: Path) -> pd.DataFrame | None:
    return pd.read_parquet(path) if path.exists() else None


def merge(old: pd.DataFrame | None, new: pd.DataFrame) -> pd.DataFrame:
    """New values win; a missing new value never erases a stored one."""
    new = new[~new.index.duplicated(keep="last")]
    merged = new if old is None else new.combine_first(old)
    return merged.sort_index()


def write(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    frame.to_parquet(temporary)
    os.replace(temporary, path)
