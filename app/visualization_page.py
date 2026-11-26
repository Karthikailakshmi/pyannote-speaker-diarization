"""HTML page for GET /visualizations/{job_id}.

The page is a thin client: it polls GET /status/{job_id}, then loads the summary from
GET /results/{job_id} and the individual segments from GET /segments/{job_id}.
Plotly.js is inlined from the installed `plotly` package, so it works offline.
"""

from __future__ import annotations

from functools import lru_cache


@lru_cache(maxsize=1)
def _plotly_script_tag() -> str:
    try:
        from plotly.offline import get_plotlyjs
        return f"<script>{get_plotlyjs()}</script>"
    except Exception:  # plotly not installed: fall back to the CDN
        return '<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>'


_PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Speaker diarization · visualization</title>
<style>
:root{--bg:#f3f5f7;--card:#ffffff;--ink:#15202b;--mute:#5a6672;--line:#d9dee4;--accent:#0b6e6e;--def:#eef3f6}
@media(prefers-color-scheme:dark){:root{--bg:#10151a;--card:#181f26;--ink:#e7ecf1;--mute:#98a4b0;--line:#2a343d;--accent:#4cc3c3;--def:#202a33}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.5 "Segoe UI",system-ui,-apple-system,sans-serif}
main{max-width:1180px;margin:0 auto;padding:28px 20px 64px}
h1{font-size:1.5rem;margin:0}
h2{font-size:1.05rem;margin:0 0 6px}
.sub{color:var(--mute);word-break:break-all;margin-top:2px}
.nav{margin-top:12px;display:flex;gap:8px;flex-wrap:wrap}
.nav a{color:var(--accent);border:1px solid var(--accent);border-radius:6px;padding:6px 12px;text-decoration:none}
a:focus-visible{outline:3px solid var(--accent);outline-offset:2px}
.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:1px;background:var(--line);border:1px solid var(--line);margin:20px 0 8px}
.stats div{background:var(--card);padding:12px 14px}
.stats b{display:block;font-size:1.35rem;font-variant-numeric:tabular-nums}
.stats span{color:var(--mute);font-size:.9rem}
.rtf{color:var(--mute);margin:0 0 16px;font-size:.95rem}
section{background:var(--card);border:1px solid var(--line);padding:16px;margin-bottom:16px}
.def{background:var(--def);border-left:4px solid var(--bar,var(--accent));margin:0 0 10px;padding:8px 12px;font-size:.93rem;color:var(--mute)}
.pair{display:grid;grid-template-columns:1fr 1fr;gap:16px}
@media(max-width:820px){.pair{grid-template-columns:1fr}}
.pair section{margin:0}
#state{padding:20px;background:var(--card);border:1px solid var(--line)}
#state.err{border-color:#c0392b}
.hide{display:none}
.tablewrap{max-height:420px;overflow:auto}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
th,td{text-align:left;padding:6px 10px;border-bottom:1px solid var(--line);white-space:nowrap}
th{position:sticky;top:0;background:var(--card);color:var(--mute)}
.note{color:var(--mute);font-size:.9rem;margin:8px 0 0}
.dot{display:inline-block;width:.7em;height:.7em;border-radius:50%;margin-right:6px}
</style></head>
<body><main>
<h1>Speaker timeline</h1>
<div class="sub" id="file">Loading…</div>
<nav class="nav" id="nav"></nav>

<div id="state" role="status">Checking job status…</div>

<div id="content" class="hide">
  <div class="stats" id="stats"></div>
  <p class="rtf" id="rtf"></p>

  <section style="--bar:#0072B2"><h2>Who spoke when (speaker timeline)</h2>
    <p class="def">Each bar is one speaker turn. It starts where that person began talking and its length is how long they talked.
    Use it to see who spoke when, who followed whom, and where the silent gaps are. Drag the slider under the chart to zoom in.</p>
    <div id="timeline"></div></section>
  <div class="pair">
    <section style="--bar:#C2410C"><h2>Speaking duration per speaker</h2>
      <p class="def">Adds up all turns of each speaker. A taller bar means that person talked for longer in total.
      The label shows their total time and their share of all detected speech.</p>
      <div id="duration"></div></section>
    <section style="--bar:#0F766E"><h2>Speaker turn distribution</h2>
      <p class="def">Counts how many times each speaker took a turn, not how long they spoke.
      A big slice means that speaker spoke often, even if each turn was short.</p>
      <div id="turns"></div></section>
  </div>
  <section><h2>Turns</h2>
    <div class="tablewrap"><table><thead><tr><th>Speaker</th><th>Turn</th><th>Start</th><th>End</th><th>Total duration</th></tr></thead><tbody id="rows"></tbody></table></div>
    <p class="note" id="rowsnote"></p></section>
</div>
__PLOTLY__
<script>
const JOB_ID = "__JOB_ID__";
// One colour family per chart so the three charts are easy to tell apart.
const PAL_TIMELINE = ["#0072B2","#D55E00","#009E73","#CC79A7","#E69F00","#56B4E9","#8E6C8A","#6B8E23"];
const PAL_DURATION = ["#C2410C","#B45309","#BE123C","#A21CAF","#9A3412","#CA8A04","#9F1239","#7C2D12"];
const PAL_TURNS    = ["#0F766E","#1D4ED8","#6D28D9","#0E7490","#15803D","#4338CA","#0369A1","#047857"];
const MAX_ROWS = 500;
const $ = id => document.getElementById(id);
const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
// "4.02s" -> 4.02 ; "2.21 min" -> 132.6
const secs = t => { const n = parseFloat(t); return String(t).trim().endsWith("min") ? n * 60 : n; };
const pct = t => parseFloat(t);

function setState(msg, isError){ const s=$("state"); s.textContent=msg; s.className=isError?"err":""; s.classList.remove("hide"); }
async function getJSON(url){
  const r = await fetch(url);
  let body = null; try { body = await r.json(); } catch(e) {}
  if(!r.ok){ throw new Error((body && body.detail && (body.detail.message || body.detail)) || ("Request failed (" + r.status + ")")); }
  return body;
}

async function waitForCompletion(){
  for(;;){
    const st = await getJSON("/status/" + JOB_ID);
    $("file").textContent = st.filename + " · " + JOB_ID;
    if(st.status === "completed") return;
    if(st.status === "failed") throw new Error(st.error || "Processing failed.");
    setState(st.status === "uploaded" ? "This file has not been analysed yet. Start it with POST /analyze/" + JOB_ID + "."
             : "Processing: " + st.status + "…");
    await new Promise(r => setTimeout(r, 1500));
  }
}

const colorMap = (speakers, pal) => { const m={}; speakers.forEach((s,i)=>m[s]=pal[i%pal.length]); return m; };

function render(results, segData){
  const speakers = results.speakers.map(s=>s.speaker);
  const cTimeline = colorMap(speakers, PAL_TIMELINE), cDuration = colorMap(speakers, PAL_DURATION), cTurns = colorMap(speakers, PAL_TURNS);
  const totalSec = secs(results.summary.total_audio_duration);
  const useMin = totalSec >= 60, k = useMin ? 60 : 1, unit = useMin ? "min" : "s";
  const ink = css("--ink"), line = css("--line");
  const base = {paper_bgcolor:"rgba(0,0,0,0)", plot_bgcolor:"rgba(0,0,0,0)", font:{color:ink, family:'"Segoe UI",system-ui,sans-serif'}};
  const cfg = {responsive:true, displaylogo:false};

  // flatten grouped turns for the timeline and table
  const rows = [];
  segData.speakers.forEach(g => g.turns.forEach(t => rows.push({speaker:g.speaker, turn:t.turn, start:t.start, end:t.end, dur:t.total_duration})));
  rows.sort((a,b)=>secs(a.start)-secs(b.start));

  $("nav").innerHTML = "";
  [["Report","/report/"+JOB_ID],["Results (JSON)","/results/"+JOB_ID],["Segments (JSON)","/segments/"+JOB_ID]].forEach(([t,h])=>{
    const a=document.createElement("a"); a.href=h; a.textContent=t; $("nav").appendChild(a); });

  const p = results.performance, s = results.summary;
  const stats = [[s.total_audio_duration,"Total audio duration"],[s.missed_speech_duration,"Missed speech (no speech detected)"],
    [s.speaker_count,"Speakers"],[s.total_turns,"Speaker turns"],[p.full_processing_latency,"Processing time"],[p.real_time_factor,"Real-time factor (RTF)"]];
  $("stats").innerHTML = "";
  stats.forEach(([v,l])=>{ const d=document.createElement("div"); const b=document.createElement("b"); b.textContent=v;
    const sp=document.createElement("span"); sp.textContent=l; d.append(b,sp); $("stats").appendChild(d); });
  $("rtf").textContent = "RTF: " + (p.real_time_factor_message || "not available");

  // 1) Timeline
  const traces = speakers.map(sp => {
    const mine = rows.filter(r=>r.speaker===sp);
    return {type:"bar", orientation:"h", name:sp, y:mine.map(()=>sp), x:mine.map(r=>secs(r.dur)/k), base:mine.map(r=>secs(r.start)/k),
      marker:{color:cTimeline[sp]}, customdata:mine.map(r=>[r.start,r.end,r.dur,r.turn]),
      hovertemplate:"%{y} · turn %{customdata[3]}<br>%{customdata[0]} → %{customdata[1]}<br>Total duration: %{customdata[2]}<extra></extra>"};
  });
  Plotly.newPlot("timeline", traces, {...base, margin:{l:100,r:20,t:10,b:40}, barmode:"overlay", showlegend:false, height:130+speakers.length*56,
    xaxis:{title:"Time ("+unit+")", range:[0,totalSec/k], gridcolor:line, rangeslider:{visible:true, thickness:0.08}},
    yaxis:{autorange:"reversed", gridcolor:line}}, cfg);

  // 2) Speaking duration (warm colours)
  const totals = results.speakers.map(x=>secs(x.speaking_duration)/k);
  Plotly.newPlot("duration", [{type:"bar", x:speakers, y:totals, marker:{color:speakers.map(x=>cDuration[x])},
    text:results.speakers.map(x=>x.speaking_duration+" ("+x.percentage+")"), textposition:"auto",
    hovertemplate:"%{x}<br>%{text}<extra></extra>"}],
    {...base, margin:{l:60,r:10,t:10,b:40}, height:320, yaxis:{title:"Speaking time ("+unit+")", gridcolor:line}}, cfg);

  // 3) Turn distribution (cool colours)
  Plotly.newPlot("turns", [{type:"pie", hole:0.5, labels:speakers, values:results.speakers.map(x=>x.turns),
    marker:{colors:speakers.map(x=>cTurns[x]), line:{color:css("--card"), width:2}}, textinfo:"label+value",
    hovertemplate:"%{label}<br>%{value} turns (%{percent})<extra></extra>"}],
    {...base, margin:{l:10,r:10,t:10,b:10}, height:320, showlegend:false}, cfg);

  // Table (text nodes only: no HTML injection)
  const tb = $("rows"); tb.innerHTML = "";
  rows.slice(0, MAX_ROWS).forEach(r=>{
    const tr = document.createElement("tr");
    [r.speaker, r.turn, r.start, r.end, r.dur].forEach((val,i)=>{
      const td=document.createElement("td");
      if(i===0){ const dot=document.createElement("span"); dot.className="dot"; dot.style.background=cTimeline[r.speaker]; td.appendChild(dot); }
      td.appendChild(document.createTextNode(val)); tr.appendChild(td); });
    tb.appendChild(tr); });
  $("rowsnote").textContent = rows.length > MAX_ROWS ? "Showing the first "+MAX_ROWS+" of "+rows.length+" turns. Download the CSV report for all of them." : "";

  $("state").classList.add("hide"); $("content").classList.remove("hide");
}

(async () => {
  try {
    await waitForCompletion();
    const [results, segs] = await Promise.all([getJSON("/results/"+JOB_ID), getJSON("/segments/"+JOB_ID)]);
    render(results, segs);
  } catch(e){ setState(e.message, true); }
})();
</script></main></body></html>
"""


def render_visualization_page(job_id: str) -> str:
    """`job_id` must already be validated as 32 hex characters."""
    return _PAGE.replace("__PLOTLY__", _plotly_script_tag()).replace("__JOB_ID__", job_id)
