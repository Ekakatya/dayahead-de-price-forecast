"""Scores of the live forecasts and a readable page: live/README.md and a chart."""

from pathlib import Path

import matplotlib
import pandas as pd

from dayahead.config import LOCAL_TZ
from dayahead.data import day_hours
from dayahead.live import MODELS, Q_COLUMNS
from dayahead.models import QUANTILES

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def daily_scores(journal: pd.DataFrame, prices: pd.Series) -> pd.DataFrame:
    """One row per live delivery day and model whose prices are all known."""
    rows = []
    live = journal[journal["kind"] == "live"]
    for (day, model), group in live.groupby(["delivery_day", "model"]):
        group = group.set_index("hour_utc").sort_index()
        actual = prices.reindex(group.index)
        if actual.isna().any() or len(group) != len(day_hours(day)):
            continue
        loss = 0.0
        for tau, column in zip(QUANTILES, Q_COLUMNS, strict=True):
            diff = actual - group[column]
            loss += pd.concat([tau * diff, (tau - 1) * diff], axis=1).max(axis=1).mean()
        inside = actual.between(group["q05"], group["q95"])
        rows.append({
            "delivery_day": day, "model": model, "on_time": bool(group["on_time"].all()),
            "MAE": (actual - group["q50"]).abs().mean(), "pinball": loss / len(QUANTILES),
            "cover90": inside.mean(),
        })
    return pd.DataFrame(rows)


def _table(frame: pd.DataFrame) -> str:
    header = "| " + " | ".join(map(str, frame.columns)) + " |"
    lines = [header, "|" + "---|" * len(frame.columns)]
    for row in frame.itertuples(index=False):
        cells = ["-" if pd.isna(v) else f"{v:.2f}" if isinstance(v, float) else str(v)
                 for v in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _day_table(journal: pd.DataFrame, prices: pd.Series, day: str) -> pd.DataFrame:
    wide = journal[journal["delivery_day"] == day].pivot(
        index="hour_utc", columns="model", values="q50"
    )
    wide = wide[[m for m in MODELS if m in wide]]
    wide.insert(0, "actual", prices.reindex(wide.index))
    wide.insert(0, "hour", wide.index.tz_convert(LOCAL_TZ).strftime("%H:%M"))
    return wide


def write_report(journal: pd.DataFrame, prices: pd.Series, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    scores = daily_scores(journal, prices)
    text = ["# Live forecasts", "",
            "EUR/MWh, medians. naive_q, lear_nw, lgbm_nw do not use wind and solar; the others "
            "are usually made after the auction (late).", "", "## Errors", ""]
    if scores.empty:
        text.append("No live forecast has been scored yet.")
    else:
        scores.round(3).to_csv(folder / "scores.csv", index=False)
        last = pd.Timestamp(scores["delivery_day"].max())
        summary = []
        for model in MODELS:
            own = scores[scores["model"] == model]
            if own.empty:
                continue
            row = {"model": model, "days": len(own),
                   "on time": int(own["on_time"].sum())}
            for label, days in (("MAE last day", 1), ("MAE 7 days", 7), ("MAE 30 days", 30)):
                since = f"{last - pd.Timedelta(days=days - 1):%Y-%m-%d}"
                row[label] = own.loc[own["delivery_day"] >= since, "MAE"].mean()
            row |= {"MAE all": own["MAE"].mean(), "pinball all": own["pinball"].mean(),
                    "cover90": own["cover90"].mean()}
            summary.append(row)
        text += [_table(pd.DataFrame(summary)), "",
                 "Compare models only over the same days (see scores.csv)."]

    live = journal[journal["kind"] == "live"]
    shown = sorted(live["delivery_day"].unique())[-2:]
    for day in reversed(shown):
        text += ["", f"## Delivery {day}", "", _table(_day_table(live, prices, day))]

    scored = sorted(scores["delivery_day"].unique()) if not scores.empty else []
    if scored:
        wide = _day_table(live, prices, scored[-1])
        figure, axis = plt.subplots(figsize=(10, 5))
        for column in wide.columns[1:]:
            axis.plot(wide["hour"], wide[column], label=column,
                      linewidth=2.5 if column == "actual" else 1,
                      color="black" if column == "actual" else None)
        axis.set_title(f"{scored[-1]}, EUR/MWh")
        axis.set_xticks(range(0, len(wide), 3))
        axis.legend()
        figure.tight_layout()
        figure.savefig(folder / "last_day.png", dpi=110)
        plt.close(figure)
        text[2:2] = ["", "![last scored day](last_day.png)"]
    (folder / "README.md").write_text("\n".join(text) + "\n", encoding="utf-8")
