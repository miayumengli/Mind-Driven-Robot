#!/usr/bin/env python3
# Created: 2026-03-22    Final version: 2026-03-22
# Dates are Mia's local time (US Eastern), from the phase 1 chat history.
"""
eeg_dashboard.py
----------------
Live EEG focus scoring dashboard.
Serves a browser UI that shows real-time focus score as the
headset CSV is processed row-by-row.

Usage:
    python3 eeg_dashboard.py recording.csv
    python3 eeg_dashboard.py recording.csv --model eeg_focus_model.pkl
    python3 eeg_dashboard.py recording.csv --delay 1.0

Then open: http://localhost:5000
"""

import sys
import os
import time
import json
import pickle
import argparse
import threading
import warnings
import numpy as np
import pandas as pd
from flask import Flask, Response, render_template_string, jsonify

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
#  CONFIG
# ─────────────────────────────────────────────
MODEL_PATH   = "eeg_focus_model.pkl"
DEFAULT_DELAY = 1.0   # seconds between rows (set to match headset rate)

SCORE_LABELS = {
    0: "Relaxed",
    1: "Distracted",
    2: "Focused+Noise",
    3: "Focused",
}
DROP_COLS = {"timestamp_ms","signal","blink","label","score",
             "source_file","attention","meditation"}

# ─────────────────────────────────────────────
# Feature engineering (must match training)
# ─────────────────────────────────────────────
def engineer_features(df):
    eps = 1e-10
    if "lo-alpha" in df.columns:
        df["alpha"] = df["lo-alpha"] + df["hi-alpha"]
    if "lo-beta"  in df.columns:
        df["beta"]  = df["lo-beta"]  + df["hi-beta"]
    if "lo-gamma" in df.columns:
        df["gamma"] = df["lo-gamma"] + df["mid-gamma"]
    bands = ["delta","theta","alpha","beta","gamma"]
    df["alpha_beta_ratio"]  = df["alpha"] / (df["beta"]  + eps)
    df["theta_beta_ratio"]  = df["theta"] / (df["beta"]  + eps)
    df["theta_alpha_ratio"] = df["theta"] / (df["alpha"] + eps)
    df["delta_beta_ratio"]  = df["delta"] / (df["beta"]  + eps)
    df["engagement_index"]  = df["beta"]  / (df["alpha"] + df["theta"] + eps)
    df["relaxation_index"]  = df["alpha"] / (df["beta"]  + df["theta"] + eps)
    total = sum(df[b] for b in bands) + eps
    for b in bands:
        df[f"rel_{b}"] = df[b] / total
    for c in ["delta","theta","alpha","beta","gamma","lo-alpha","hi-alpha",
              "lo-beta","hi-beta","lo-gamma","mid-gamma"]:
        if c in df.columns:
            df[f"log_{c}"] = np.log1p(df[c])
    for feat in ["engagement_index","alpha_beta_ratio",
                 "theta_beta_ratio","relaxation_index"]:
        df[f"{feat}_roll_mean"] = df[feat].rolling(3, min_periods=1).mean()
        df[f"{feat}_roll_std"]  = df[feat].rolling(3, min_periods=1).std().fillna(0)
    for col in ["attention","meditation"]:
        if col in df.columns:
            mu  = df[col].mean(); std = df[col].std() + eps
            df[f"{col}_zscore"] = (df[col] - mu) / std
    return df

# ─────────────────────────────────────────────
# Global state shared between streamer & Flask
# ─────────────────────────────────────────────
state = {
    "rows":       [],   # list of {t, score, label, conf, attention, meditation}
    "done":       False,
    "total":      0,
    "current":    0,
}
app = Flask(__name__)

# ─────────────────────────────────────────────
# Background thread: process CSV row by row
# ─────────────────────────────────────────────
def stream_predictions(csv_path, model_path, delay):
    with open(model_path, "rb") as f:
        bundle = pickle.load(f)
    pipeline     = bundle["pipeline"]
    feature_cols = bundle["feature_cols"]

    df_raw = pd.read_csv(csv_path)
    if "signal" in df_raw.columns:
        df_raw = df_raw[df_raw["signal"] <= 0].copy()
    if "blink" in df_raw.columns:
        df_raw = df_raw[df_raw["blink"] <= 2].copy()
    df_raw = df_raw.reset_index(drop=True)
    df     = engineer_features(df_raw.copy())

    for col in feature_cols:
        if col not in df.columns:
            df[col] = 0.0

    X = df[feature_cols].replace([np.inf,-np.inf], np.nan).values.astype(np.float64)
    state["total"] = len(X)

    for i in range(len(X)):
        score = int(pipeline.predict(X[i:i+1])[0])
        probs = pipeline.predict_proba(X[i:i+1])[0]
        conf  = float(probs[score]) * 100

        ts = float(df_raw["timestamp_ms"].iloc[i] / 1000) \
             if "timestamp_ms" in df_raw.columns else float(i)
        att  = int(df_raw["attention"].iloc[i])  \
               if "attention"  in df_raw.columns else 0
        med  = int(df_raw["meditation"].iloc[i]) \
               if "meditation" in df_raw.columns else 0

        state["rows"].append({
            "t":         ts,
            "score":     score,
            "label":     SCORE_LABELS[score],
            "conf":      round(conf, 1),
            "attention": att,
            "meditation":med,
        })
        state["current"] = i + 1
        time.sleep(delay)

    state["done"] = True

# ─────────────────────────────────────────────
# SSE endpoint — pushes new rows to browser
# ─────────────────────────────────────────────
@app.route("/stream")
def stream():
    def event_gen():
        sent = 0
        while True:
            rows = state["rows"]
            while sent < len(rows):
                data = json.dumps(rows[sent])
                yield f"data: {data}\n\n"
                sent += 1
            if state["done"] and sent >= len(rows):
                yield "data: {\"done\": true}\n\n"
                break
            time.sleep(0.2)
    return Response(event_gen(), mimetype="text/event-stream")

@app.route("/status")
def status():
    return jsonify({"total": state["total"], "current": state["current"],
                 "done": state["done"]})

# ─────────────────────────────────────────────
# Main HTML page
# ─────────────────────────────────────────────
HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>EEG Focus Monitor</title>
<link href="https://fonts.googleapis.com/css2?family=Share+Tech+Mono&family=Rajdhani:wght@300;400;600;700&display=swap" rel="stylesheet">
<style>
  :root {
    --bg:       #070b12;
    --panel:    #0d1420;
    --border:   #1a2540;
    --text:     #c8d8f0;
    --dim:      #4a6080;
    --c0:       #3b82f6;  /* relaxed    — blue   */
    --c1:       #ef4444;  /* distracted — red    */
    --c2:       #f59e0b;  /* focused+   — amber  */
    --c3:       #22c55e;  /* focused    — green  */
    --glow0: 0 0 18px #3b82f680;
    --glow1: 0 0 18px #ef444480;
    --glow2: 0 0 18px #f59e0b80;
    --glow3: 0 0 18px #22c55e80;
  }
  *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    background: var(--bg);
    color: var(--text);
    font-family: 'Rajdhani', sans-serif;
    min-height: 100vh;
    padding: 24px;
    background-image:
      radial-gradient(ellipse 80% 50% at 50% -10%, #0d2040 0%, transparent 70%),
      repeating-linear-gradient(0deg, transparent, transparent 39px, #1a254008 40px),
      repeating-linear-gradient(90deg, transparent, transparent 39px, #1a254008 40px);
  }

  /* ── Header ── */
  header {
    display: flex; align-items: center; justify-content: space-between;
    margin-bottom: 28px; padding-bottom: 16px;
    border-bottom: 1px solid var(--border);
  }
  .logo {
    display: flex; align-items: center; gap: 12px;
  }
  .logo-icon {
    width: 38px; height: 38px;
    border: 2px solid var(--c3);
    border-radius: 50%;
    display: grid; place-items: center;
    box-shadow: var(--glow3);
    animation: pulse 3s ease-in-out infinite;
  }
  @keyframes pulse {
    0%,100% { box-shadow: var(--glow3); }
    50%      { box-shadow: 0 0 32px #22c55e; }
  }
  .logo-icon svg { width: 20px; height: 20px; }
  h1 {
    font-size: 1.5rem; font-weight: 700; letter-spacing: 4px;
    text-transform: uppercase; color: #e8f4ff;
  }
  .status-pill {
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.75rem; letter-spacing: 2px;
    padding: 5px 14px; border-radius: 20px;
    border: 1px solid var(--c3); color: var(--c3);
    background: #22c55e12;
    animation: blink 1.4s step-end infinite;
  }
  @keyframes blink { 50% { opacity: 0.4; } }
  .status-pill.done { animation: none; border-color: var(--dim); color: var(--dim); }

  /* ── Score ring ── */
  .top-grid {
    display: grid;
    grid-template-columns: 280px 1fr;
    gap: 20px;
    margin-bottom: 20px;
  }
  .score-card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 28px 20px;
    display: flex; flex-direction: column; align-items: center;
    gap: 16px;
    position: relative; overflow: hidden;
  }
  .score-card::before {
    content: '';
    position: absolute; inset: 0;
    background: radial-gradient(circle at 50% 100%, var(--current-glow, #22c55e20), transparent 70%);
    pointer-events: none;
    transition: background 0.6s;
  }
  .ring-wrap { position: relative; width: 160px; height: 160px; }
  .ring-wrap svg { width: 160px; height: 160px; transform: rotate(-90deg); }
  .ring-bg   { fill: none; stroke: var(--border); stroke-width: 10; }
  .ring-fill {
    fill: none; stroke-width: 10;
    stroke-linecap: round;
    stroke-dasharray: 408;
    stroke-dashoffset: 408;
    transition: stroke-dashoffset 0.8s cubic-bezier(.4,0,.2,1), stroke 0.6s;
  }
  .ring-label {
    position: absolute; inset: 0;
    display: flex; flex-direction: column; align-items: center; justify-content: center;
  }
  .ring-score {
    font-size: 3rem; font-weight: 700; line-height: 1;
    font-family: 'Share Tech Mono', monospace;
    transition: color 0.6s;
  }
  .ring-max { font-size: 0.8rem; color: var(--dim); letter-spacing: 1px; }
  .state-label {
    font-size: 1.2rem; font-weight: 700; letter-spacing: 3px;
    text-transform: uppercase; transition: color 0.6s;
  }
  .conf-bar-wrap { width: 100%; }
  .conf-label {
    display: flex; justify-content: space-between;
    font-size: 0.75rem; color: var(--dim);
    letter-spacing: 1px; margin-bottom: 6px;
  }
  .conf-bar {
    height: 6px; background: var(--border); border-radius: 3px; overflow: hidden;
  }
  .conf-fill {
    height: 100%; border-radius: 3px;
    background: var(--current-color, var(--c3));
    transition: width 0.8s cubic-bezier(.4,0,.2,1), background 0.6s;
  }

  /* ── Line chart ── */
  .chart-card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 20px 24px;
    display: flex; flex-direction: column; gap: 12px;
  }
  .card-title {
    font-size: 0.7rem; letter-spacing: 3px; text-transform: uppercase;
    color: var(--dim); font-weight: 600;
  }
  canvas { width: 100% !important; }

  /* ── Bottom grid ── */
  .bottom-grid {
    display: grid;
    grid-template-columns: 1fr 1fr 1fr;
    gap: 20px;
    margin-bottom: 20px;
  }
  .mini-card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 20px 22px;
  }
  .mini-title {
    font-size: 0.68rem; letter-spacing: 3px; text-transform: uppercase;
    color: var(--dim); margin-bottom: 12px; font-weight: 600;
  }
  .big-num {
    font-family: 'Share Tech Mono', monospace;
    font-size: 2.4rem; font-weight: 400;
    transition: color 0.6s;
  }
  .big-unit { font-size: 0.9rem; color: var(--dim); margin-left: 4px; }

  /* ── Distribution bars ── */
  .dist-rows { display: flex; flex-direction: column; gap: 10px; }
  .dist-row  { display: flex; align-items: center; gap: 10px; }
  .dist-lbl  { font-size: 0.75rem; letter-spacing: 1px; width: 88px; color: var(--dim); }
  .dist-track {
    flex: 1; height: 8px; background: var(--border); border-radius: 4px; overflow: hidden;
  }
  .dist-fill {
    height: 100%; border-radius: 4px;
    transition: width 0.8s cubic-bezier(.4,0,.2,1);
  }
  .dist-pct { font-size: 0.75rem; width: 36px; text-align: right;
              font-family: 'Share Tech Mono', monospace; }

  /* ── Log ── */
  .log-card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 20px 22px;
  }
  .log-scroll {
    height: 160px; overflow-y: auto;
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.78rem;
  }
  .log-scroll::-webkit-scrollbar { width: 4px; }
  .log-scroll::-webkit-scrollbar-thumb { background: var(--border); border-radius: 2px; }
  .log-row {
    display: grid;
    grid-template-columns: 60px 28px 1fr 60px;
    gap: 10px; align-items: center;
    padding: 4px 0;
    border-bottom: 1px solid #1a254030;
    animation: fadeIn 0.3s ease;
  }
  @keyframes fadeIn { from { opacity: 0; transform: translateY(-4px); } }
  .log-t   { color: var(--dim); }
  .log-sc  { font-weight: 700; }
  .log-lbl { }
  .log-cf  { color: var(--dim); text-align: right; }

  /* colors */
  .s0 { color: var(--c0); }
  .s1 { color: var(--c1); }
  .s2 { color: var(--c2); }
  .s3 { color: var(--c3); }
  .df0 { background: var(--c0); }
  .df1 { background: var(--c1); }
  .df2 { background: var(--c2); }
  .df3 { background: var(--c3); }
</style>
</head>
<body>

<header>
  <div class="logo">
    <div class="logo-icon">
      <svg viewBox="0 0 24 24" fill="none" stroke="#22c55e" stroke-width="2">
        <path d="M2 12c1-4 3-6 5-6s3 4 5 4 3-8 5-8 3 4 4 10"/>
      </svg>
    </div>
    <h1>EEG Focus Monitor</h1>
  </div>
  <div class="status-pill" id="statusPill">● LIVE</div>
</header>

<div class="top-grid">

  <!-- Score ring -->
  <div class="score-card" id="scoreCard">
    <div class="card-title">Current State</div>
    <div class="ring-wrap">
      <svg viewBox="0 0 140 140">
        <circle class="ring-bg"   cx="70" cy="70" r="65"/>
        <circle class="ring-fill" cx="70" cy="70" r="65" id="ringFill"/>
      </svg>
      <div class="ring-label">
        <div class="ring-score" id="ringScore">—</div>
        <div class="ring-max">/ 3</div>
      </div>
    </div>
    <div class="state-label" id="stateLabel">Waiting…</div>
    <div class="conf-bar-wrap">
      <div class="conf-label">
        <span>Confidence</span>
        <span id="confPct">—</span>
      </div>
      <div class="conf-bar"><div class="conf-fill" id="confFill" style="width:0%"></div></div>
    </div>
  </div>

  <!-- Line chart -->
  <div class="chart-card">
    <div class="card-title">Focus Score — Timeline</div>
    <canvas id="lineChart" height="180"></canvas>
  </div>

</div>

<div class="bottom-grid">

  <!-- Attention -->
  <div class="mini-card">
    <div class="mini-title">Attention</div>
    <div><span class="big-num s3" id="attVal">—</span><span class="big-unit">/100</span></div>
    <div style="margin-top:12px;">
      <div class="conf-bar"><div class="conf-fill" id="attBar" style="width:0%;background:var(--c3)"></div></div>
    </div>
  </div>

  <!-- Meditation -->
  <div class="mini-card">
    <div class="mini-title">Meditation</div>
    <div><span class="big-num s0" id="medVal">—</span><span class="big-unit">/100</span></div>
    <div style="margin-top:12px;">
      <div class="conf-bar"><div class="conf-fill" id="medBar" style="width:0%;background:var(--c0)"></div></div>
    </div>
  </div>

  <!-- Session average -->
  <div class="mini-card">
    <div class="mini-title">Session Avg Score</div>
    <div><span class="big-num" id="avgVal" style="color:var(--c3)">—</span><span class="big-unit">/3.0</span></div>
    <div style="margin-top:8px;font-size:0.78rem;color:var(--dim)" id="avgLabel">—</div>
  </div>

</div>

<div class="bottom-grid">

  <!-- Distribution -->
  <div class="mini-card">
    <div class="mini-title">Score Distribution</div>
    <div class="dist-rows" id="distRows">
      <div class="dist-row"><span class="dist-lbl s3">Focused</span>    <div class="dist-track"><div class="dist-fill df3" id="d3" style="width:0%"></div></div><span class="dist-pct" id="p3">0%</span></div>
      <div class="dist-row"><span class="dist-lbl s2">Foc+Noise</span> <div class="dist-track"><div class="dist-fill df2" id="d2" style="width:0%"></div></div><span class="dist-pct" id="p2">0%</span></div>
      <div class="dist-row"><span class="dist-lbl s1">Distracted</span> <div class="dist-track"><div class="dist-fill df1" id="d1" style="width:0%"></div></div><span class="dist-pct" id="p1">0%</span></div>
      <div class="dist-row"><span class="dist-lbl s0">Relaxed</span>    <div class="dist-track"><div class="dist-fill df0" id="d0" style="width:0%"></div></div><span class="dist-pct" id="p0">0%</span></div>
    </div>
  </div>

  <!-- Log — spans 2 cols -->
  <div class="log-card" style="grid-column: span 2;">
    <div class="mini-title">Event Log</div>
    <div class="log-scroll" id="logScroll"></div>
  </div>

</div>

<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.min.js"></script>
<script>
const COLORS = ['#3b82f6','#ef4444','#f59e0b','#22c55e'];
const LABELS = ['Relaxed','Distracted','Focused+Noise','Focused'];
const RING_CIRC = 2 * Math.PI * 65;   // 408.4

// ── Line chart ────────────────────────────────
const ctx = document.getElementById('lineChart').getContext('2d');
const chart = new Chart(ctx, {
  type: 'line',
  data: {
    labels: [],
    datasets: [{
      label: 'Focus Score',
      data: [],
      borderColor: '#22c55e',
      borderWidth: 2.5,
      pointRadius: 3,
      pointBackgroundColor: [],
      tension: 0.4,
      fill: {
        target: 'origin',
        above: 'rgba(34,197,94,0.07)',
      },
    }]
  },
  options: {
    responsive: true,
    animation: { duration: 400 },
    scales: {
      y: {
        min: -0.2, max: 3.2,
        ticks: {
          stepSize: 1,
          color: '#4a6080',
          callback: v => ['Relaxed','Distracted','Foc+Noise','Focused'][v] ?? v,
        },
        grid: { color: '#1a254060' },
      },
      x: {
        ticks: { color: '#4a6080', maxTicksLimit: 10 },
        grid: { color: '#1a254030' },
      }
    },
    plugins: {
      legend: { display: false },
      tooltip: {
        callbacks: {
          label: ctx => `Score: ${ctx.parsed.y}  (${LABELS[ctx.parsed.y]})`,
        }
      }
    }
  }
});

// ── State ─────────────────────────────────────
const scores  = [];
const palette = ['#3b82f6','#ef4444','#f59e0b','#22c55e'];
let   counts  = [0,0,0,0];

function colorFor(s) { return palette[s]; }
function glowFor(s)  { return [`0 0 18px ${palette[s]}80`,'0 0 18px #3b82f680','0 0 18px #ef444480','0 0 18px #f59e0b80','0 0 18px #22c55e80'][s]; }

// ── Update UI ─────────────────────────────────
function update(d) {
  if (d.done) {
    document.getElementById('statusPill').textContent = '● DONE';
    document.getElementById('statusPill').classList.add('done');
    return;
  }

  const s   = d.score;
  const col = colorFor(s);

  // Ring
  const pct    = s / 3;
  const offset = RING_CIRC * (1 - pct);
  const ring   = document.getElementById('ringFill');
  ring.style.strokeDashoffset = offset;
  ring.style.stroke           = col;
  document.getElementById('ringScore').textContent  = s;
  document.getElementById('ringScore').style.color  = col;
  document.getElementById('stateLabel').textContent = LABELS[s];
  document.getElementById('stateLabel').style.color = col;
  document.getElementById('scoreCard').style.setProperty('--current-glow', col+'20');
  document.getElementById('confFill').style.width      = d.conf + '%';
  document.getElementById('confFill').style.background = col;
  document.getElementById('confPct').textContent = d.conf.toFixed(1) + '%';

  // Attention / meditation
  document.getElementById('attVal').textContent = d.attention;
  document.getElementById('attBar').style.width = d.attention + '%';
  document.getElementById('medVal').textContent = d.meditation;
  document.getElementById('medBar').style.width = d.meditation + '%';

  // Chart
  scores.push(s);
  const ds = chart.data.datasets[0];
  chart.data.labels.push(d.t.toFixed(1) + 's');
  ds.data.push(s);
  ds.pointBackgroundColor.push(col);
  if (ds.data.length > 60) {
    chart.data.labels.shift();
    ds.data.shift();
    ds.pointBackgroundColor.shift();
  }
  chart.update('none');

  // Distribution
  counts[s]++;
  const total = scores.length;
  for (let i = 0; i < 4; i++) {
    const pct = total ? counts[i] / total * 100 : 0;
    document.getElementById(`d${i}`).style.width = pct + '%';
    document.getElementById(`p${i}`).textContent = pct.toFixed(0) + '%';
  }

  // Session avg
  const avg = scores.reduce((a,b)=>a+b,0) / scores.length;
  document.getElementById('avgVal').textContent = avg.toFixed(2);
  document.getElementById('avgVal').style.color = colorFor(Math.round(avg));
  const avgLbls = ['Low engagement','Mostly distracted','Partial focus','Strong focus'];
  document.getElementById('avgLabel').textContent = avgLbls[Math.min(3, Math.round(avg))];

  // Log
  const log  = document.getElementById('logScroll');
  const row  = document.createElement('div');
  row.className = 'log-row';
  row.innerHTML = `
    <span class="log-t">${d.t.toFixed(1)}s</span>
    <span class="log-sc s${s}">[${s}]</span>
    <span class="log-lbl s${s}">${LABELS[s]}</span>
    <span class="log-cf">${d.conf.toFixed(0)}%</span>`;
  log.prepend(row);
  if (log.children.length > 100) log.lastChild.remove();
}

// ── SSE connection ────────────────────────────
const es = new EventSource('/stream');
es.onmessage = e => {
  const d = JSON.parse(e.data);
  update(d);
  if (d.done) es.close();
};
es.onerror = () => {
  document.getElementById('statusPill').textContent = '● DISCONNECTED';
  document.getElementById('statusPill').classList.add('done');
};
</script>
</body>
</html>"""

@app.route("/")
def index():
    return render_template_string(HTML)

# ─────────────────────────────────────────────
#  Fix import
# ─────────────────────────────────────────────


# ─────────────────────────────────────────────
#  Entry point
# ─────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("input_csv")
    p.add_argument("--model", default=MODEL_PATH)
    p.add_argument("--delay", type=float, default=DEFAULT_DELAY)
    p.add_argument("--port",  type=int,   default=5000)
    return p.parse_args()

if __name__ == "__main__":
    args = parse_args()

    if not os.path.exists(args.input_csv):
        print(f"Error: CSV file not found: {args.input_csv}"); sys.exit(1)
    if not os.path.exists(args.model):
        print(f"Error: Model not found: {args.model}"); sys.exit(1)

    # Start prediction thread
    t = threading.Thread(target=stream_predictions,
                         args=(args.input_csv, args.model, args.delay),
                         daemon=True)
    t.start()

    print(f"\n{'='*52}")
    print(f"  EEG Focus Dashboard")
    print(f"  Open in browser →  http://localhost:{args.port}")
    print(f"  CSV   : {args.input_csv}")
    print(f"  Model : {args.model}")
    print(f"  Delay : {args.delay}s per row")
    print(f"  Press Ctrl+C to stop")
    print(f"{'='*52}\n")

    app.run(host="0.0.0.0", port=args.port, debug=False, threaded=True)
