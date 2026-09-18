from __future__ import annotations

import json
from pathlib import Path

import modal


app = modal.App("experiment-one-dashboard")
image = modal.Image.debian_slim(python_version="3.12").pip_install("fastapi")
results = modal.Volume.from_name("experiment-one-results", create_if_missing=True)


HTML = r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <title>Experiment One</title>
  <style>
    :root { color-scheme: dark; --bg:#0b1020; --panel:#151c31; --muted:#97a3bc; --ink:#eef3ff; --accent:#6ee7b7; --warn:#fbbf24; --bad:#fb7185; }
    * { box-sizing:border-box } body { margin:0; font:15px/1.45 ui-sans-serif,system-ui; background:radial-gradient(circle at 15% 0,#17213d,var(--bg) 42%); color:var(--ink) }
    main { max-width:1180px; margin:auto; padding:30px 20px 60px } header { display:flex; justify-content:space-between; gap:20px; align-items:end; margin-bottom:22px }
    h1 { margin:0; font-size:30px } h2 { font-size:16px; margin:0 0 12px } .muted { color:var(--muted) } .status { text-transform:uppercase; letter-spacing:.12em; font-size:12px; font-weight:800; color:var(--accent) }
    .grid { display:grid; grid-template-columns:repeat(4,1fr); gap:14px } .panel { background:rgba(21,28,49,.92); border:1px solid #273252; border-radius:14px; padding:17px; box-shadow:0 14px 35px #0004 }
    .wide { grid-column:span 4 } .half { grid-column:span 2 } .metric { font-size:25px; font-weight:750; margin-top:4px } .label { color:var(--muted); font-size:12px; text-transform:uppercase; letter-spacing:.08em }
    .track { height:16px; background:#28314a; border-radius:99px; overflow:hidden; margin:12px 0 4px } .bar { height:100%; width:0; background:linear-gradient(90deg,#34d399,#60a5fa); transition:width .5s }
    table { width:100%; border-collapse:collapse } th,td { padding:9px 7px; text-align:left; border-bottom:1px solid #293451 } th { color:var(--muted); font-size:12px }
    .bars { display:grid; gap:14px } .barrow { display:grid; grid-template-columns:180px 1fr 58px; gap:12px; align-items:center } .resulttrack { height:12px; background:#28314a; border-radius:99px; overflow:hidden } .resultbar { height:100%; background:linear-gradient(90deg,#60a5fa,#a78bfa); border-radius:99px }
    .error { color:var(--bad); white-space:pre-wrap } .headline { font-size:20px; font-weight:700; color:#bfdbfe } code { color:#c4b5fd }
    @media(max-width:800px){ .grid{grid-template-columns:repeat(2,1fr)} .wide{grid-column:span 2}.half{grid-column:span 2} header{align-items:start;flex-direction:column} }
  </style>
</head>
<body><main>
  <header><div><div class="status" id="phase">CONNECTING</div><h1>REAP Rank-Sweep · Experiment One</h1><div class="muted" id="model">Waiting for run metadata…</div></div><div class="muted" id="updated"></div></header>
  <div class="grid">
    <section class="panel wide"><h2>Overall progress</h2><div class="track"><div class="bar" id="bar"></div></div><div><span id="pct">0%</span> · <span id="tokens">0 / 0 tokens</span></div></section>
    <section class="panel"><div class="label">ETA</div><div class="metric" id="eta">—</div></section>
    <section class="panel"><div class="label">Throughput</div><div class="metric" id="rate">—</div></section>
    <section class="panel"><div class="label">Elapsed</div><div class="metric" id="elapsed">—</div></section>
    <section class="panel"><div class="label">Peak GPU memory</div><div class="metric" id="gpu">—</div></section>
    <section class="panel half"><h2>Collection</h2><table><tr><th>Sequences</th><td id="seqs">—</td></tr><tr><th>Raw chunks</th><td id="chunks">—</td></tr><tr><th>Raw size</th><td id="bytes">—</td></tr><tr><th>Prefix checkpoints</th><td id="checkpoints">—</td></tr></table></section>
    <section class="panel half"><h2>What is being measured</h2><div class="muted">For every selected expert in every MoE layer: gate value, expert-output norm, selection count, REAP score, marginal-product score, and frequency. Analysis compares rankings, r24/r16 keep sets, cutoff concentration, and low-count effects.</div></section>
    <section class="panel wide"><h2>Latest result</h2><div class="headline" id="headline">Results appear here after analysis completes.</div><div class="error" id="error"></div></section>
    <section class="panel wide"><h2>Completed sweep comparison</h2><table><thead><tr><th>Model</th><th>Product τ</th><th>Avg-marginals τ</th><th>≥7 ranks</th><th>≥16 ranks</th><th>r24 Jaccard</th><th>r16 Jaccard</th></tr></thead><tbody><tr><td>OLMoE-1B-7B-0924-Instruct</td><td>0.922</td><td>0.663</td><td>4.00%</td><td>0.49%</td><td>0.922</td><td>0.854</td></tr><tr><td>OLMoE-1B-7B-0924</td><td>0.910</td><td>0.678</td><td>4.98%</td><td>0.78%</td><td>0.898</td><td>0.878</td></tr></tbody></table></section>
    <section class="panel wide"><h2>Experts with meaningful product-rank movement <span class="muted">(0–5% scale)</span></h2><div class="bars"><div class="barrow"><span>Instruct · ≥7 ranks</span><div class="resulttrack"><div class="resultbar" style="width:80%"></div></div><strong>4.00%</strong></div><div class="barrow"><span>Base · ≥7 ranks</span><div class="resulttrack"><div class="resultbar" style="width:99.6%"></div></div><strong>4.98%</strong></div><div class="barrow"><span>Instruct · ≥16 ranks</span><div class="resulttrack"><div class="resultbar" style="width:9.8%"></div></div><strong>0.49%</strong></div><div class="barrow"><span>Base · ≥16 ranks</span><div class="resulttrack"><div class="resultbar" style="width:15.6%"></div></div><strong>0.78%</strong></div></div></section>
    <section class="panel wide"><h2>Calibration-scale convergence</h2><table><thead><tr><th>Model</th><th>Tokens</th><th>Product τ</th><th>≥7 ranks</th><th>≥16 ranks</th></tr></thead><tbody><tr><td>Instruct</td><td>83,968</td><td>0.921</td><td>4.39%</td><td>0.68%</td></tr><tr><td>Instruct</td><td>819,200</td><td>0.921</td><td>4.49%</td><td>0.68%</td></tr><tr><td>Instruct</td><td>2,097,152</td><td>0.925</td><td>4.00%</td><td>0.49%</td></tr><tr><td>Base</td><td>83,968</td><td>0.911</td><td>4.10%</td><td>0.68%</td></tr><tr><td>Base</td><td>819,200</td><td>0.911</td><td>4.69%</td><td>0.78%</td></tr><tr><td>Base</td><td>2,097,152</td><td>0.912</td><td>4.98%</td><td>0.78%</td></tr></tbody></table></section>
    <section class="panel wide"><h2>Output location</h2><code id="output">—</code></section>
  </div>
</main>
<script>
const n=x=>Number(x||0).toLocaleString(); const duration=s=>{if(s==null)return '—';s=Math.max(0,Math.round(s));const h=Math.floor(s/3600),m=Math.floor((s%3600)/60);return h?`${h}h ${m}m`:`${m}m ${s%60}s`};
async function refresh(){try{const r=await fetch('/status',{cache:'no-store'}),d=await r.json();
  phase.textContent=(d.phase||'waiting').replaceAll('_',' '); model.textContent=d.model||'Waiting for run metadata…';
  const p=d.progress_percent||0;bar.style.width=p+'%';pct.textContent=p.toFixed(1)+'%';tokens.textContent=`${n(d.completed_tokens)} / ${n(d.target_tokens)} tokens`;
  eta.textContent=d.phase==='complete'?'Done':duration(d.eta_seconds);rate.textContent=d.tokens_per_second?`${n(d.tokens_per_second.toFixed(0))} tok/s`:'—';elapsed.textContent=duration(d.elapsed_seconds);gpu.textContent=d.max_gpu_gib?`${d.max_gpu_gib.toFixed(1)} GiB`:'—';
  seqs.textContent=`${n(d.completed_sequences)} / ${n(d.target_sequences)}`;chunks.textContent=n(d.chunks_written);bytes.textContent=d.raw_bytes_written?`${(d.raw_bytes_written/1073741824).toFixed(2)} GiB`:'—';checkpoints.textContent=(d.prefix_checkpoints||[]).map(n).join(', ')||'—';
  headline.textContent=d.headline||(d.analysis_summary&&d.analysis_summary.headline)||'Results appear here after analysis completes.';error.textContent=d.error||'';output.textContent=d.output_dir||'—';
  updated.textContent=d.updated_unix?`Updated ${new Date(d.updated_unix*1000).toLocaleString()}`:'';
}catch(e){phase.textContent='DISCONNECTED';error.textContent=String(e)}} refresh();setInterval(refresh,5000);
</script></body></html>"""


@app.function(image=image, volumes={"/results": results})
@modal.asgi_app()
def dashboard():
    from fastapi import FastAPI
    from fastapi.responses import HTMLResponse

    web = FastAPI()

    @web.get("/", response_class=HTMLResponse)
    def root():
        return HTML

    @web.get("/status")
    def read_status():
        results.reload()
        path = Path("/results/status.json")
        if not path.exists():
            return {"phase": "waiting"}
        return json.loads(path.read_text())

    return web
