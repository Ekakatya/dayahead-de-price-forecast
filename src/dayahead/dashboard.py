"""One static HTML page: data quality, forecasts against real prices, errors."""

import json
from pathlib import Path

import pandas as pd

from dayahead.alerts import build_alerts
from dayahead.final import AFTER, BEFORE, pick, read_final
from dayahead.live import read_journal
from dayahead.report import daily_scores

PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Day-ahead DE monitoring</title>
<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.js"></script>
<style>
:root{color-scheme:light dark;--bg:#f5f6fa;--card:#fff;--text:#151a2d;--mute:#6b7287;
  --line:#e6e8f0;--accent:#4f46e5;--shadow:0 1px 2px #10183010,0 8px 24px #10183010}
@media (prefers-color-scheme:dark){:root{--bg:#0e1117;--card:#171b25;--text:#e8eaf2;
  --mute:#8d94a8;--line:#272c3a;--accent:#818cf8;--shadow:none}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--text);
  font:14px/1.5 Inter,system-ui,"Segoe UI",sans-serif}
header,main{max-width:1200px;margin:auto;padding:0 20px}
header{padding-top:28px}h1{margin:0;font-size:26px;letter-spacing:-.02em}
#stamp,p{color:var(--mute);margin:4px 0}
.tabs{display:flex;gap:28px;border-bottom:1px solid var(--line);margin:20px 0}
.tabs button{background:none;border:0;border-bottom:3px solid transparent;padding:10px 2px;
  font:600 15px inherit;font-family:inherit;color:var(--mute);cursor:pointer}
.tabs button.on{color:var(--text);border-bottom-color:var(--accent)}
.bar{display:flex;flex-wrap:wrap;gap:12px;align-items:center;justify-content:space-between;
  margin-bottom:16px}
.seg{display:inline-flex;background:var(--card);border:1px solid var(--line);
  border-radius:10px;padding:3px;gap:2px}
.seg button,input{font:inherit;color:inherit;background:none;border:0;border-radius:8px;
  padding:6px 14px;cursor:pointer}
.seg button.on{background:var(--accent);color:#fff}
input{background:var(--card);border:1px solid var(--line)}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:16px;
  margin-bottom:16px}
.card,section{background:var(--card);border:1px solid var(--line);border-radius:16px;
  box-shadow:var(--shadow);padding:18px 20px}
section{margin-bottom:16px}h2{font-size:15px;margin:0 0 10px}
.card{border-top:4px solid var(--c)}
.card b{display:block;font-size:34px;letter-spacing:-.03em}
.card span{color:var(--mute)}
.badge{float:right;background:#10b98122;color:#10b981;border-radius:99px;padding:1px 10px;
  font-size:12px;font-weight:600}
div.t{overflow:auto;max-height:420px}table{border-collapse:collapse;width:100%}
th{position:sticky;top:0;background:var(--card);color:var(--mute);font-size:12px;
  text-transform:uppercase;letter-spacing:.04em}
td,th{border-bottom:1px solid var(--line);padding:9px 10px;text-align:left;white-space:nowrap}
.pill{border-radius:99px;padding:2px 10px;font-weight:600;font-size:12px}
.ok{background:#10b98122;color:#10b981}.warn{background:#f59e0b22;color:#d97706}
.fail{background:#ef444422;color:#ef4444}
.c{position:relative;height:380px}.c.small{height:240px}
[hidden]{display:none!important}
table.tests td{white-space:normal;vertical-align:middle}
table.tests td:first-child{width:230px}table.tests td:nth-child(3){width:170px;white-space:nowrap}
table.tests td:last-child{width:80px}td.about{color:var(--mute);font-size:13px}
table.tests tr{cursor:pointer}
.light{font-size:16px;color:inherit;margin:8px 0}
tr.child{background:#8881;font-size:13px;cursor:default}
tr.child td:first-child{padding-left:32px}
button.open{font:600 14px inherit;font-family:inherit;color:inherit;background:none;border:0;
  padding:0;cursor:pointer;text-align:left}
#overview{display:flex;gap:28px;align-items:center;flex-wrap:wrap}
.lamp{display:flex;flex-direction:column;gap:12px;padding:14px;border-radius:40px;
  background:linear-gradient(160deg,#2b3142,#12151e);box-shadow:0 10px 30px #0004}
.lamp i{width:46px;height:46px;border-radius:50%;background:var(--l);opacity:.14}
.lamp i.lit{opacity:1;box-shadow:0 0 24px 4px var(--l),inset 0 -6px 10px #0004}
.over{flex:1;min-width:260px}.over strong{display:block;font-size:30px;letter-spacing:-.02em}
.blocks{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;
  margin-top:14px}
.block{border:1px solid var(--line);border-radius:14px;padding:12px 14px;
  border-left:5px solid var(--c)}
.block b{display:block;font-size:22px}.block span{color:var(--mute);font-size:12px}
h2[id^=title_]{display:flex;gap:10px;align-items:center;flex-wrap:wrap}
.dot{width:14px;height:14px;border-radius:50%;display:inline-block}
</style></head><body>
<header><h1>⚡ Day-ahead price monitor · Germany</h1><p id="stamp"></p>
<div class="tabs"><button data-tab="models" class="on">Forecasts</button>
<button data-tab="data">Data quality</button>
<button data-tab="checks">Validation</button>
<button data-tab="alerts">Alerts
<span id="count" class="pill fail" hidden></span></button></div></header><main>
<div class="bar"><div class="seg" id="modes">
<button data-mode="before" class="on">Before the auction</button>
<button data-mode="after">With wind and solar</button></div>
<div><input type="date" id="from"> – <input type="date" id="to">
<span class="seg"><button data-days="7">7 d</button><button data-days="30">30 d</button>
<button data-days="0">All</button></span></div></div>
<div id="models"><div class="cards" id="cards"></div>
<section><h2>Forecast vs. real price, EUR/MWh</h2><p id="about"></p>
<div class="c"><canvas id="prices"></canvas></div></section>
<section><h2>Daily mean absolute error</h2>
<div class="c small"><canvas id="mae"></canvas></div></section>
<section><h2>Errors in the selected period</h2><div class="t" id="errors"></div></section></div>
<div id="data" hidden>
<section><h2>Source availability per check (UTC)</h2><div class="t" id="matrix"></div></section>
<section><h2>Check details</h2><div class="t" id="quality"></div></section>
<section><h2>Model runs</h2><div class="t" id="runs"></div></section></div>
<div id="alerts" hidden>
<section><h2>Alerts by delivery day</h2>
<p>Raised only if neither LEAR nor LightGBM had a forecast before the 12:00 auction.</p>
<div class="t" id="alert_list"></div></section></div>
<div id="checks" hidden>
<section id="overview"></section>
<section><h2 id="title_data"></h2><p>Click a test to see each source.</p>
<div id="sum_data"></div></section>
<section><h2 id="title_implementation"></h2><p>Click a test to see each line.</p>
<div id="sum_implementation"></div></section></div></main>
<script>
const D = __DATA__;
const colors = {actual:"#8b93a7",naive:"#38bdf8",LEAR:"#f97316",LightGBM:"#6366f1"};
const about = {before:"Only forecasts made before 12:00 German time. Without wind and solar data "
  + "the model falls back to a variant that does not need them.",
  after:"Variants with wind and solar, usually made after the auction: not tradable."};
let mode = "before";
const $ = id => document.getElementById(id), charts = {};
const word = {OK:["available","ok"], WARN:["available, gaps","warn"], FAIL:["missing","fail"],
  PASS:["PASS","ok"]};
function table(id, rows){
  const box = $(id); box.textContent = "";
  if(!rows.length){box.textContent = "No data for this period."; return;}
  const t = box.appendChild(document.createElement("table"));
  const add = (cells, tag) => { const tr = t.insertRow(); for(const v of cells){
    const c = tr.appendChild(document.createElement(tag)); const w = word[v];
    const e = w ? c.appendChild(document.createElement("span")) : c;
    const raw = id !== "matrix" && (v === "WARN" || v === "FAIL");
    e.textContent = w ? (raw ? v : w[0]) : v ?? "-";
    if(w) e.className = "pill " + w[1]; } };
  add(Object.keys(rows[0]), "th"); rows.forEach(r => add(Object.values(r), "td"));
}
function chart(id, labels, series, band){
  if(!window.Chart) return;
  if(charts[id]) charts[id].destroy();
  const sets = Object.entries(series).map(([k,v]) => ({label:k, data:v, borderColor:colors[k],
    backgroundColor:colors[k], tension:.3, pointRadius:labels.length<3?4:0,
    borderWidth:k==="actual"?3.5:2, borderDash:k==="naive"?[5,4]:[]}));
  if(band) sets.push(
    {label:"lo", data:band.lo, borderWidth:0, pointRadius:0, tension:.3},
    {label:"LightGBM 90% range", data:band.hi, borderWidth:0, pointRadius:0, tension:.3,
     fill:"-1", backgroundColor:"#6366f126"});
  Chart.defaults.color = getComputedStyle(document.body).getPropertyValue("--mute");
  Chart.defaults.borderColor = "#8b93a726";
  charts[id] = new Chart($(id), {type:"line", data:{labels, datasets:sets},
    options:{maintainAspectRatio:false, animation:false,
    interaction:{mode:"index",intersect:false}, scales:{x:{grid:{display:false},
    ticks:{maxTicksLimit:12, maxRotation:0}}}, plugins:{legend:{align:"end",
    labels:{usePointStyle:true, filter:i => i.text !== "lo"}},
    tooltip:{filter:i => !["lo","LightGBM 90% range"].includes(i.dataset.label)}}}});
}
function cards(rows){
  const box = $("cards"); box.textContent = "";
  for(const name of ["LightGBM","LEAR","naive"]){
    const r = rows.find(x => x.model === name);
    const card = box.appendChild(document.createElement("div"));
    card.className = "card"; card.style.cssText = "--c:" + colors[name];
    const add = (tag, text, cls) => { const e = card.appendChild(document.createElement(tag));
      e.textContent = text; if(cls) e.className = cls; };
    if(r && rows[0] === r && rows.length > 1) add("span", "lowest error", "badge");
    add("span", name); add("b", r ? r.MAE.toFixed(2) : "–");
    add("span", r ? `MAE, EUR/MWh · ${r.days} day(s) · 90% coverage ${
      Math.round(r.cover90*100)}%` : "no scored forecast in this period");
  }
}
const mean = a => a.reduce((x,y) => x+y, 0) / a.length;
function draw(){
  const inside = d => (!$("from").value || d >= $("from").value) &&
                      (!$("to").value || d <= $("to").value);
  const M = D.modes[mode];
  $("about").textContent = about[mode];
  const keep = D.hours.map((h,i) => [h,i]).filter(([h]) => inside(h.slice(0,10)));
  chart("prices", keep.map(([h]) => h), Object.fromEntries(Object.entries(M.series)
    .map(([k,v]) => [k, keep.map(([,i]) => v[i])])),
    M.band && {lo:keep.map(([,i]) => M.band.lo[i]), hi:keep.map(([,i]) => M.band.hi[i])});
  const scores = M.scores.filter(r => inside(r.delivery_day));
  const models = [...new Set(scores.map(r => r.model))];
  const of = m => scores.filter(r => r.model === m);
  const rows = models.map(m => ({model:m, days:of(m).length,
    "on time":of(m).filter(r => r.on_time).length,
    MAE:+mean(of(m).map(r => r.MAE)).toFixed(2),
    pinball:+mean(of(m).map(r => r.pinball)).toFixed(2),
    cover90:+mean(of(m).map(r => r.cover90)).toFixed(2),
    "variants (days)":[...new Set(of(m).map(r => r.variant))]
      .map(v => v + ": " + of(m).filter(r => r.variant === v).length).join(", ")}))
    .sort((a,b) => a.MAE-b.MAE);
  table("errors", rows); cards(rows);
  const days = [...new Set(scores.map(r => r.delivery_day))].sort();
  chart("mae", days, Object.fromEntries(models.map(m =>
    [m, days.map(d => of(m).find(r => r.delivery_day === d)?.MAE ?? null)])));
  const checks = D.quality.filter(r => inside(r.checked_at.slice(0,10)));
  const seen = {};
  checks.forEach(r => (seen[r.checked_at] ??= {"checked at":r.checked_at})[r.source]=r.status);
  table("matrix", Object.values(seen).reverse());
  table("quality", [...checks].reverse());
  table("runs", D.runs.filter(r => inside(r.run_at.slice(0,10))).reverse());
  validation(D.checks.filter(r => inside(r.day)));
  const found = D.alerts.filter(r => inside(r["delivery day"]));
  table("alert_list", found);
  $("count").textContent = found.length; $("count").hidden = !found.length;
}
function rate(rows){
  const passed = rows.filter(r => r.status === "PASS").length, share = 100 * passed / rows.length;
  return {share, text:share.toFixed(1) + "%", cls:share > 80 ? "ok" : share > 50 ? "warn" : "fail",
    count:passed + " of " + rows.length};
}
const groupBy = (rows, key) => rows.reduce((g, r) => ((g[r[key]] ??= []).push(r), g), {});
function node(parent, tag, text, cls){
  const e = parent.appendChild(document.createElement(tag));
  if(text !== undefined) e.textContent = text;
  if(cls) e.className = cls;
  return e;
}
const tests_about = {
  "completeness": "Values received out of all expected. PASS: at least 95% over the period.",
  "duplicates and time grid": "PASS: no time stamp twice, all on the 15-minute grid.",
  "physical bounds": "PASS: load above 0, wind and solar not negative, no solar at night, "
    + "prices between -500 and 4000.",
  "stuck values": "PASS: no non-zero value repeats for more than 12 hours.",
  "jump against last week": "PASS: daily mean load within 30% of a week earlier.",
  "freshness": "PASS: gas price at most 10 days old, CO2 at most 35 days.",
  "revisions": "PASS: ENTSO-E changed load by at most 5%, wind and solar by at most 20%.",
  "all hours forecast": "PASS: quantiles for every hour of the delivery day.",
  "quantile order": "PASS: no lower quantile above a higher one (tolerance 0.01).",
  "made in time": "PASS: at least 95% of forecasts issued before the 12:00 auction.",
  "final equals journal": "PASS: issued forecast identical to the stored model output.",
  "variant choice": "PASS: no better variant that was in time has been ignored.",
  "training date": "PASS: weekly model trained exactly up to the expected Sunday."
};
const opened = new Set();
function row(t, tag, cells, shown){
  const tr = t.insertRow();
  cells.forEach(([text, cls]) => node(tr, tag, text, cls));
  if(shown !== undefined) tr.hidden = !shown;
  return tr;
}
// each test has its own criterion for the selected period; the pass rate is only shown
function passes(test, rows){
  const share = rows.filter(r => r.status === "PASS").length / rows.length;
  if(test === "completeness")     // mean share of expected values received
    return mean(rows.map(r => parseFloat(r.value))) >= 95;
  if(test === "made in time") return share >= .95;
  return share === 1;
}
function add(t, test, name, about, rows, shown){
  const r = rate(rows), ok = passes(test, rows);
  const tr = row(t, "td", [[name], [about, "about"], [r.text + "  (" + r.count + ")"], [""]],
    shown);
  node(tr.lastChild, "span", ok ? "PASS" : "FAIL", "pill " + (ok ? "ok" : "fail"));
  return tr;
}
const LIGHT = {ok:"#10b981", warn:"#f59e0b", fail:"#ef4444", off:"#9ca3af"};
const NAMES = {ok:"GREEN", warn:"AMBER", fail:"RED", off:"not assessed"};
const BLOCKS = [["data","Data quality"], ["implementation","Implementation"],
  ["performance","Performance"], ["sensitivity","Sensitivity"]];
const CRITICAL = ["completeness", "all hours forecast", "made in time"];
// a block: colour of its pass rate; failed critical tests are named but do not change it
function blockState(rows){
  if(!rows.length) return {cls:"off"};
  const r = rate(rows);
  const failed = Object.entries(groupBy(rows, "test"))
    .filter(([test, own]) => CRITICAL.includes(test) && !passes(test, own)).map(([test]) => test);
  return {cls:r.cls, rate:r, failed};
}
function overview(rows){
  const box = $("overview"); box.textContent = "";
  const states = BLOCKS.map(([id, name]) =>
    ({name, ...blockState(rows.filter(r => r.block === id))}));
  // overall: mean pass rate of the assessed blocks, each with the same weight
  const assessed = states.filter(s => s.rate);
  const score = assessed.length ? mean(assessed.map(s => s.rate.share)) : null;
  const light = score === null ? "off" : score > 80 ? "ok" : score > 50 ? "warn" : "fail";
  const failed = states.flatMap(s => s.failed ?? []);
  const lamp = node(box, "div", undefined, "lamp");
  for(const c of ["fail","warn","ok"])
    node(lamp, "i", undefined, c === light ? "lit" : "").style.cssText = "--l:" + LIGHT[c];
  const over = node(box, "div", undefined, "over");
  node(over, "span", "Overall validation status", "mute");
  node(over, "strong", NAMES[light] + (score === null ? "" : " · " + score.toFixed(1) + "%"))
    .style.cssText = "color:" + LIGHT[light];
  node(over, "span", "Period " + ($("from").value || "-") + " to " + ($("to").value || "-")
    + " · mean pass rate of the assessed groups", "mute");
  if(failed.length)
    node(over, "div", "⚠ critical FAIL: " + failed.join(", ")).style.cssText =
      "color:" + LIGHT.fail + ";font-weight:600;margin-top:4px";
  const cards = node(over, "div", undefined, "blocks");
  for(const s of states){
    const card = node(cards, "div", undefined, "block");
    card.style.cssText = "--c:" + LIGHT[s.cls];
    node(card, "span", s.name);
    node(card, "b", NAMES[s.cls]).style.cssText = "color:" + LIGHT[s.cls];
    node(card, "span", !s.rate ? "not measured yet" : "pass rate " + s.rate.text
      + (s.failed.length ? " · critical FAIL: " + s.failed.join(", ") : ""));
  }
}
// heading of a group: coloured dot, name, pass rate, number of tests
function header(id, rows){
  const head = $("title_" + id), name = BLOCKS.find(b => b[0] === id)[1];
  head.textContent = "";
  const state = blockState(rows);
  node(head, "i", undefined, "dot").style.background = LIGHT[state.cls];
  node(head, "span", name);
  if(state.rate) node(head, "span", state.rate.text + " pass rate · "
    + Object.keys(groupBy(rows, "test")).length + " tests · " + rows.length + " checks",
    "mute").style.fontSize = "13px";
}
function validation(rows){
  overview(rows);
  for(const block of ["data","implementation"]){
    const box = $("sum_" + block);
    box.textContent = "";
    const own_block = rows.filter(r => r.block === block);
    const tests = Object.entries(groupBy(own_block, "test"));
    header(block, own_block);
    if(!tests.length){ box.textContent = "No data for this period."; continue; }
    const t = node(box, "table", undefined, "tests");
    row(t, "th", [["Test"], ["Description"], ["Pass rate"], ["Status"]]);
    for(const [test, all] of tests){
      const key = block + test, head = add(t, test, "", tests_about[test], all);
      const button = node(head.firstChild, "button",
        (opened.has(key) ? "▾ " : "▸ ") + test, "open");
      const children = Object.entries(groupBy(all, "source")).map(([source, own]) => {
        const last = own.filter(r => r.status !== "PASS").sort((a,b) => a.day < b.day ? 1 : -1)[0];
        const tr = add(t, test, source, last ? "Last problem " + last.day + ": " + last.detail
          : "No problems", own, opened.has(key));
        tr.className = "child";
        return tr;
      });
      head.onclick = () => {
        opened.has(key) ? opened.delete(key) : opened.add(key);
        children.forEach(tr => tr.hidden = !opened.has(key));
        button.textContent = (opened.has(key) ? "▾ " : "▸ ") + test;
      };
    }
  }
}
function period(days){
  const all = [...D.hours.map(h => h.slice(0,10)), ...D.quality.map(r => r.checked_at.slice(0,10)),
    ...D.checks.map(r => r.day)]
    .sort();
  if(!all.length) return;
  const last = all[all.length-1], start = new Date(last + "T00:00:00Z");
  start.setUTCDate(start.getUTCDate() - days + 1);
  $("from").value = days ? start.toISOString().slice(0,10) : all[0];
  $("to").value = last;
}
document.querySelectorAll("[data-days]").forEach(b => b.onclick = () => {
  period(+b.dataset.days); draw(); });
document.querySelectorAll("[data-mode]").forEach(b => b.onclick = () => {
  mode = b.dataset.mode;
  document.querySelectorAll("[data-mode]").forEach(x => x.classList.toggle("on", x === b));
  draw(); });
document.querySelectorAll("[data-tab]").forEach(b => b.onclick = () => {
  document.querySelectorAll("[data-tab]").forEach(x => {
    x.classList.toggle("on", x === b); $(x.dataset.tab).hidden = x !== b; });
  $("modes").hidden = b.dataset.tab !== "models";
  draw(); });
$("from").onchange = $("to").onchange = draw;
$("stamp").textContent = "Built " + D.built + " (UTC)";
period(7); draw();
</script></body></html>
"""


def _records(frame: pd.DataFrame) -> list[dict]:
    return json.loads(frame.to_json(orient="records", double_precision=3))


def _read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def build(folder: Path, prices: pd.Series, target: Path,
          checks: pd.DataFrame | None = None) -> None:
    """folder: live/ with journal, quality.csv and runs.csv. target: the HTML file."""
    quality, runs = _read(folder / "quality.csv"), _read(folder / "runs.csv")
    journal = read_journal(folder / "journal")
    live = journal[journal["kind"] == "live"]
    data = {"built": f"{pd.Timestamp.now(tz='UTC'):%Y-%m-%d %H:%M}",
            "quality": [] if quality.empty else _records(quality),
            "runs": [] if runs.empty else _records(runs),
            "alerts": build_alerts(folder, pd.Timestamp.now(tz="UTC")),
            "checks": [] if checks is None or checks.empty else _records(checks),
            "hours": [], "modes": {}}
    index = pd.DatetimeIndex(sorted(live["hour_utc"].unique()), tz="UTC") if len(live) else []
    if len(live):
        data["hours"] = list(index.tz_convert("Europe/Berlin").strftime("%Y-%m-%d %H:%M"))

    for mode, families, on_time_only in (("before", BEFORE, True), ("after", AFTER, False)):
        content = {"series": {}, "scores": []}
        data["modes"][mode] = content
        if live.empty:
            continue
        if on_time_only and (folder / "final.csv").exists():    # as issued at the time
            chosen = read_final(folder / "final.csv")
            chosen = chosen[chosen["on_time"].astype(bool)]
        else:
            chosen = pick(live, families, on_time_only)     # also before the first final.csv
        lines = {"actual": prices.reindex(index)}
        for family in families:
            own = chosen[chosen["model"] == family].set_index("hour_utc")["q50"]
            lines[family] = own.reindex(index)
        if "LightGBM" in families:
            own = chosen[chosen["model"] == "LightGBM"].set_index("hour_utc")
            content["band"] = {
                side: [None if pd.isna(v) else round(float(v), 2) for v in own[q].reindex(index)]
                for side, q in (("lo", "q05"), ("hi", "q95"))
            } if len(own) else None
        content["series"] = {
            name: [None if pd.isna(v) else round(float(v), 2) for v in line]
            for name, line in lines.items()
        }
        if len(chosen):
            scores = daily_scores(chosen, prices)
            if not scores.empty:
                variants = chosen[["delivery_day", "model", "variant"]].drop_duplicates()
                content["scores"] = _records(scores.merge(variants, on=["delivery_day", "model"]))

    target.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, allow_nan=False).replace("<", "\\u003c")
    target.write_text(PAGE.replace("__DATA__", text), encoding="utf-8")
