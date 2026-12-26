"""One static HTML page: data quality, forecasts against real prices, errors."""

import json
from pathlib import Path

import pandas as pd

from dayahead.live import MODELS, read_journal
from dayahead.report import daily_scores

PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Day-ahead DE monitoring</title>
<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.js"></script>
<style>
:root{color-scheme:light dark}
body{font:14px system-ui,sans-serif;max-width:1100px;margin:auto;padding:16px}
div.t{overflow-x:auto}table{border-collapse:collapse;width:100%}
td,th{border:1px solid #8885;padding:4px 8px;text-align:left}
.OK{color:#2a9d4b}.WARN{color:#c98a00}.FAIL{color:#d64545}
.c{position:relative;height:360px}
</style></head><body>
<h1>Day-ahead DE: monitoring</h1><p id="stamp"></p>
<h2>Data quality, last check</h2><div class="t" id="quality"></div>
<h2>Data quality, history (worst status of each day)</h2><div class="t" id="history"></div>
<h2>Forecasts and real prices, last 7 delivery days (EUR/MWh)</h2>
<p>Click a name to hide it. *_nw and naive_q do not use wind and solar.</p>
<div class="c"><canvas id="prices"></canvas></div>
<h2>Errors</h2><div class="t" id="errors"></div>
<h2>Daily MAE</h2><div class="c"><canvas id="mae"></canvas></div>
<h2>Last runs</h2><div class="t" id="runs"></div>
<script>
const D = __DATA__;
const colors = {actual:"#888",naive_q:"#4e79a7",lear_nw:"#f28e2b",lgbm_nw:"#59a14f",
  lear:"#e15759",lgbm_v04:"#b07aa1",lgbm_v05:"#9c755f"};
function table(id, rows){
  const box = document.getElementById(id);
  if(!rows.length){box.textContent = "No data yet."; return;}
  const t = box.appendChild(document.createElement("table"));
  const add = (cells, tag) => { const tr = t.insertRow(); for(const v of cells){
    const c = tr.appendChild(document.createElement(tag)); c.textContent = v ?? "-";
    if(["OK","WARN","FAIL"].includes(v)) c.className = v; } };
  add(Object.keys(rows[0]), "th"); rows.forEach(r => add(Object.values(r), "td"));
}
function chart(id, data){
  if(!data.labels.length || !window.Chart) return;
  new Chart(document.getElementById(id), {type:"line", options:{maintainAspectRatio:false,
    interaction:{mode:"index",intersect:false}}, data:{labels:data.labels,
    datasets:Object.entries(data.series).map(([k,v]) => ({label:k, data:v,
      borderColor:colors[k], backgroundColor:colors[k], pointRadius:0,
      borderWidth:k==="actual"?4:1.5}))}});
}
document.getElementById("stamp").textContent = "Built " + D.built + " (UTC)";
["quality","history","errors","runs"].forEach(k => table(k, D[k]));
chart("prices", D.prices); chart("mae", D.mae);
</script></body></html>
"""


def _records(frame: pd.DataFrame) -> list[dict]:
    return json.loads(frame.to_json(orient="records", double_precision=3))


def _series(frame: pd.DataFrame) -> dict:
    values = json.loads(frame.to_json(orient="split", double_precision=2))
    return {"labels": [str(i) for i in frame.index],
            "series": {name: [row[n] for row in values["data"]]
                       for n, name in enumerate(frame.columns)}}


def _read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def build(folder: Path, prices: pd.Series, target: Path) -> None:
    """folder: live/ with journal, quality.csv and runs.csv. target: the HTML file."""
    quality, runs = _read(folder / "quality.csv"), _read(folder / "runs.csv")
    journal = read_journal(folder / "journal")
    live = journal[journal["kind"] == "live"]
    data = {"built": f"{pd.Timestamp.now(tz='UTC'):%Y-%m-%d %H:%M}", "quality": [],
            "history": [], "errors": [], "runs": [],
            "prices": {"labels": [], "series": {}}, "mae": {"labels": [], "series": {}}}

    if not quality.empty:
        data["quality"] = _records(quality[quality["checked_at"] == quality["checked_at"].max()])
        rank = {"OK": 0, "WARN": 1, "FAIL": 2}
        worst = quality.assign(day=quality["checked_at"].str[:10],
                               rank=quality["status"].map(rank))
        worst = worst.groupby(["day", "source"])["rank"].max().unstack()
        worst = worst.apply(lambda c: c.map({v: k for k, v in rank.items()}))
        data["history"] = _records(worst.sort_index(ascending=False).head(30).reset_index())
    if not runs.empty:
        data["runs"] = _records(runs.tail(18).iloc[::-1])

    if not live.empty:
        wide = live.pivot(index="hour_utc", columns="model", values="q50")
        days = sorted(live["delivery_day"].unique())[-7:]
        keep = live.loc[live["delivery_day"].isin(days), "hour_utc"].unique()
        wide = wide.loc[wide.index.isin(keep), [m for m in MODELS if m in wide]].sort_index()
        wide.insert(0, "actual", prices.reindex(wide.index))
        wide.index = wide.index.tz_convert("Europe/Berlin").strftime("%d.%m %H:%M")
        data["prices"] = _series(wide)

    scores = daily_scores(journal, prices) if not live.empty else pd.DataFrame()
    if not scores.empty:
        summary = scores.groupby("model").agg(
            days=("MAE", "size"), on_time_days=("on_time", "sum"), MAE=("MAE", "mean"),
            pinball=("pinball", "mean"), cover90=("cover90", "mean"))
        data["errors"] = _records(summary.sort_values("MAE").reset_index())
        data["mae"] = _series(scores.pivot(index="delivery_day", columns="model", values="MAE"))

    target.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, allow_nan=False).replace("<", "\\u003c")
    target.write_text(PAGE.replace("__DATA__", text), encoding="utf-8")
