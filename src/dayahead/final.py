"""The forecast the system actually issues: one variant per family, depending on the data.

A variant is in the journal only if all its inputs were there. Of those, the first in the list is
taken. The decision is stored in live/final.csv and stays, with one exception: a better variant
that was also made before the auction replaces it.
"""

from pathlib import Path

import pandas as pd

BEFORE = {"naive": ["naive_q"], "LEAR": ["lear", "lear_nw"],
          "LightGBM": ["lgbm_v05", "lgbm_v04", "lgbm_nw"]}       # only forecasts made in time
AFTER = {"naive": ["naive_q"], "LEAR": ["lear"],
         "LightGBM": ["lgbm_v05", "lgbm_v04"]}                   # with wind and solar


def pick(live: pd.DataFrame, families: dict, on_time_only: bool) -> pd.DataFrame:
    """One variant per family and delivery day; `model` becomes the family."""
    if on_time_only:
        live = live[live["on_time"].astype(bool)]
    parts = []
    for family, variants in families.items():
        rows = live[live["model"].isin(variants)]
        if rows.empty:
            continue
        rank = rows["model"].map({name: n for n, name in enumerate(variants)})
        rows = rows[rank == rank.groupby(rows["delivery_day"]).transform("min")]
        parts.append(rows.assign(variant=rows["model"], model=family))
    return pd.concat(parts) if parts else live.iloc[0:0].assign(variant="")


def read_final(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=["delivery_day", "hour_utc", "model", "kind", "on_time",
                                     "variant"])
    final = pd.read_csv(path)
    final["hour_utc"] = pd.to_datetime(final["hour_utc"], utc=True)
    return final


def update_final(journal: pd.DataFrame, path: Path) -> pd.DataFrame:
    """Add the decisions for new delivery days and families; returns the whole table."""
    live = journal[journal["kind"] == "live"]
    in_time = pick(live, BEFORE, on_time_only=True)
    late = pick(live, BEFORE, on_time_only=False)
    candidates = {key: rows for key, rows in late.groupby(["delivery_day", "model"])}
    candidates |= {key: rows for key, rows in in_time.groupby(["delivery_day", "model"])}

    stored = {key: rows for key, rows in read_final(path).groupby(["delivery_day", "model"])}
    for key, rows in candidates.items():
        family = key[1]
        old = stored.get(key)
        if old is not None:
            better = BEFORE[family].index(rows["variant"].iloc[0]) < BEFORE[family].index(
                old["variant"].iloc[0]
            )
            if not (better and rows["on_time"].astype(bool).all()):
                continue
        stored[key] = rows

    if not stored:
        return read_final(path)
    final = pd.concat(stored.values()).sort_values(["delivery_day", "model", "hour_utc"])
    final = final.loc[:, ~final.columns.str.startswith("raw")]
    path.parent.mkdir(parents=True, exist_ok=True)
    final.to_csv(path, index=False, float_format="%.3f")
    return final
