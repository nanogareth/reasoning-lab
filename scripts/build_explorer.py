"""Generate a self-contained offline interactive HTML explorer from scripts/idea_sims.py.

Usage:
    .venv\\Scripts\\python.exe scripts/build_explorer.py
    .venv\\Scripts\\python.exe scripts/build_explorer.py --out notebooks/ideas_explorer.html
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from idea_sims import run_all_simulations

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "notebooks" / "ideas_explorer.html"

HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light dark">
<title>reasoning-lab — Mechanism & Failure-Mode Explorer</title>
<style>
  :root {
    color-scheme: light dark;

    --bg-light: #f7f8fa;
    --surface-light: #ffffff;
    --surface-alt-light: #eef1f6;
    --border-light: #d5dce6;
    --text-light: #18202c;
    --muted-light: #526075;
    --accent-light: #1d4ed8;
    --accent-soft-light: #dbeafe;
    --teal-light: #0f766e;
    --coral-light: #c2410c;
    --amber-light: #b45309;
    --purple-light: #7e22ce;

    --bg-dark: #0f141d;
    --surface-dark: #161d29;
    --surface-alt-dark: #1e2736;
    --border-dark: #2c384d;
    --text-dark: #e6ecf5;
    --muted-dark: #97a6bc;
    --accent-dark: #60a5fa;
    --accent-soft-dark: #1e3a5f;
    --teal-dark: #2dd4bf;
    --coral-dark: #fb923c;
    --amber-dark: #fbbf24;
    --purple-dark: #c084fc;

    --bg: var(--bg-light);
    --surface: var(--surface-light);
    --surface-alt: var(--surface-alt-light);
    --border: var(--border-light);
    --text: var(--text-light);
    --muted: var(--muted-light);
    --accent: var(--accent-light);
    --accent-soft: var(--accent-soft-light);
    --teal: var(--teal-light);
    --coral: var(--coral-light);
    --amber: var(--amber-light);
    --purple: var(--purple-light);

    @media (prefers-color-scheme: dark) {
      --bg: var(--bg-dark);
      --surface: var(--surface-dark);
      --surface-alt: var(--surface-alt-dark);
      --border: var(--border-dark);
      --text: var(--text-dark);
      --muted: var(--muted-dark);
      --accent: var(--accent-dark);
      --accent-soft: var(--accent-soft-dark);
      --teal: var(--teal-dark);
      --coral: var(--coral-dark);
      --amber: var(--amber-dark);
      --purple: var(--purple-dark);
    }

    @supports (color: light-dark(white, black)) {
      --bg: light-dark(var(--bg-light), var(--bg-dark));
      --surface: light-dark(var(--surface-light), var(--surface-dark));
      --surface-alt: light-dark(var(--surface-alt-light), var(--surface-alt-dark));
      --border: light-dark(var(--border-light), var(--border-dark));
      --text: light-dark(var(--text-light), var(--text-dark));
      --muted: light-dark(var(--muted-light), var(--muted-dark));
      --accent: light-dark(var(--accent-light), var(--accent-dark));
      --accent-soft: light-dark(var(--accent-soft-light), var(--accent-soft-dark));
      --teal: light-dark(var(--teal-light), var(--teal-dark));
      --coral: light-dark(var(--coral-light), var(--coral-dark));
      --amber: light-dark(var(--amber-light), var(--amber-dark));
      --purple: light-dark(var(--purple-light), var(--purple-dark));
    }

    accent-color: var(--accent);
    font-family: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
    line-height: 1.45;
  }

  * { box-sizing: border-box; }
  body {
    margin: 0;
    background: var(--bg);
    color: var(--text);
  }

  .wrap {
    max-width: 1320px;
    margin: 0 auto;
    padding: 20px 24px 48px;
  }

  header {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: flex-end;
    gap: 12px;
    border-bottom: 1px solid var(--border);
    padding-bottom: 14px;
    margin-bottom: 16px;
  }

  h1 {
    margin: 0;
    font-size: 1.45rem;
    letter-spacing: -0.01em;
  }

  .subtitle {
    margin: 4px 0 0;
    color: var(--muted);
    font-size: 0.92rem;
  }

  .stat-strip {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
  }

  .pill {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 6px 11px;
    font-size: 0.82rem;
  }

  .pill strong {
    font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
    color: var(--accent);
  }

  .tabs {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-bottom: 18px;
  }

  .tab-btn {
    background: var(--surface);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 9px 15px;
    font-size: 0.9rem;
    font-weight: 600;
    cursor: pointer;
    transition: background 0.15s ease, border-color 0.15s ease;
  }

  .tab-btn:hover { background: var(--surface-alt); }
  .tab-btn[aria-selected="true"] {
    background: var(--accent-soft);
    border-color: var(--accent);
    color: var(--accent);
  }
  .tab-btn:focus-visible {
    outline: 2px solid var(--accent);
    outline-offset: 2px;
  }

  .panel { display: none; }
  .panel.active { display: block; }

  .grid-2 {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(520px, 1fr));
    gap: 18px;
    margin-bottom: 18px;
  }

  .card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 16px 18px;
  }

  .card h2 {
    margin: 0 0 4px;
    font-size: 1.05rem;
  }

  .card .note {
    margin: 0 0 12px;
    color: var(--muted);
    font-size: 0.86rem;
  }

  .controls {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 14px;
    background: var(--surface-alt);
    border-radius: 8px;
    padding: 10px 12px;
    margin-bottom: 12px;
    font-size: 0.86rem;
  }

  .ctrl {
    display: inline-flex;
    align-items: center;
    gap: 8px;
  }

  .ctrl output, .mono {
    font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
    font-weight: 600;
  }

  select {
    background: var(--surface);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 5px 8px;
    font-size: 0.85rem;
  }

  input[type="range"] {
    width: 150px;
    cursor: pointer;
  }

  @supports not (accent-color: auto) {
    input[type="range"] {
      -webkit-appearance: none;
      appearance: none;
      background: transparent;
    }
    input[type="range"]::-webkit-slider-runnable-track {
      height: 6px;
      background: var(--border);
      border-radius: 3px;
    }
    input[type="range"]::-webkit-slider-thumb {
      -webkit-appearance: none;
      width: 15px;
      height: 15px;
      border-radius: 50%;
      background: var(--accent);
      margin-top: -4.5px;
    }
  }

  canvas {
    width: 100%;
    height: 300px;
    display: block;
  }

  canvas.tall { height: 340px; }
  canvas.short { height: 240px; }

  .legend {
    display: flex;
    flex-wrap: wrap;
    gap: 12px;
    margin-top: 8px;
    font-size: 0.81rem;
    color: var(--muted);
  }

  .leg-item {
    display: inline-flex;
    align-items: center;
    gap: 6px;
  }

  .swatch {
    width: 12px;
    height: 12px;
    border-radius: 3px;
    display: inline-block;
  }

  .kpi-row {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(140px, 1fr));
    gap: 10px;
    margin-top: 10px;
  }

  .kpi {
    background: var(--surface-alt);
    border-radius: 8px;
    padding: 8px 10px;
  }

  .kpi .lbl {
    font-size: 0.76rem;
    color: var(--muted);
  }

  .kpi .val {
    font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
    font-size: 1.02rem;
    font-weight: 700;
  }

  table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.84rem;
    margin-top: 8px;
  }

  th, td {
    text-align: left;
    padding: 6px 8px;
    border-bottom: 1px solid var(--border);
  }

  th { color: var(--muted); font-weight: 600; }

  .kripke-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 14px;
    margin-top: 8px;
  }

  .trace-table th, .trace-table td {
    text-align: center;
    font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
    padding: 4px 6px;
  }

  .cell-T { background: rgba(15, 118, 110, 0.22); color: var(--teal); font-weight: 700; }
  .cell-F { background: rgba(194, 65, 12, 0.22); color: var(--coral); font-weight: 700; }
  .cell-U { background: rgba(180, 83, 9, 0.24); color: var(--amber); font-weight: 700; }
  .row-active { outline: 2px solid var(--accent); }

  @media (max-width: 720px) {
    .grid-2 { grid-template-columns: 1fr; }
    .kripke-grid { grid-template-columns: 1fr; }
  }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>reasoning-lab — Mechanism &amp; Failure-Mode Explorer</h1>
      <p class="subtitle">Exact NumPy simulations computed by <code>scripts/idea_sims.py</code> — offline interactive inspection before locking <code>docs/THESIS.md</code>.</p>
    </div>
    <div class="stat-strip" id="top-stats"></div>
  </header>

  <nav class="tabs" role="tablist" aria-label="Simulation Modules">
    <button class="tab-btn" role="tab" aria-selected="true" aria-controls="tab-1" id="btn-1">1. Memory &amp; Binding</button>
    <button class="tab-btn" role="tab" aria-selected="false" aria-controls="tab-2" id="btn-2">2. Negation &amp; Subversion</button>
    <button class="tab-btn" role="tab" aria-selected="false" aria-controls="tab-3" id="btn-3">3. Task Structure</button>
    <button class="tab-btn" role="tab" aria-selected="false" aria-controls="tab-4" id="btn-4">4. Capacity &amp; Floors</button>
  </nav>

  <!-- TAB 1 -->
  <section class="panel active" id="tab-1" role="tabpanel" aria-labelledby="btn-1">
    <div class="grid-2">
      <div class="card">
        <h2>1A. Superposition Binding Capacity vs Load (L / d_h)</h2>
        <p class="note">Top-1 filler retrieval over 20 vocab atoms. Additive superposition collapses immediately at L &ge; 2; HRR tracks the Hiratani–Sompolinsky crosstalk bound; TPR wins at the same d_h only because its state matrix holds d_h&sup2; scalars.</p>
        <div class="controls">
          <label class="ctrl">Head dim d_h:
            <input type="range" id="s-dh" min="0" max="4" step="1" value="2">
            <output id="o-dh">64</output>
          </label>
          <span class="ctrl">Matched TPR dim: <output id="o-tpr-sq">8</output></span>
        </div>
        <canvas id="c-binding"></canvas>
        <div class="legend" id="leg-binding"></div>
      </div>

      <div class="card">
        <h2>1B. Selective Belief Revision (Overwrite vs Ghost vs Collateral)</h2>
        <p class="note">Updating role_1 from v_old to v_new alongside 6 background roles (d=64). PRISM tanh gating flips the sign of v_new without erasing v_old; global decay erases background roles; the Delta Rule cleanly overwrites role_1 at &beta; = 1.</p>
        <div class="controls">
          <label class="ctrl">Update rule:
            <select id="sel-rev-mode">
              <option value="delta_rule">Delta rule: S + &beta; k(v_new &minus; k&top;S)</option>
              <option value="prism_tanh">PRISM tanh gate: S + g &middot; k v_new&top;</option>
              <option value="global_decay">Global decay: (1&minus;&lambda;)S + k v_new&top;</option>
            </select>
          </label>
          <label class="ctrl"><span id="lbl-rev-param">&beta;</span>:
            <input type="range" id="s-rev" min="0" max="20" step="1" value="10">
            <output id="o-rev">1.00</output>
          </label>
        </div>
        <canvas id="c-revision"></canvas>
        <div class="legend" id="leg-revision"></div>
        <div class="kpi-row" id="kpi-revision"></div>
      </div>
    </div>

    <div class="card">
      <h2>1C. Single-Query Retrieval Spectrum Across 20 Vocab Atoms (d = 64, L = 8)</h2>
      <p class="note">Dot-product similarity between unbound memory and all 20 vocab prototypes. Atom 0 is the true target; atoms 1–7 are fillers bound to other roles; atoms 8–19 are unbound.</p>
      <div class="controls">
        <label class="ctrl">Memory mechanism:
          <select id="sel-profile">
            <option value="scores_hrr">HRR circular convolution (state = 64)</option>
            <option value="scores_tpr">TPR outer product (state = 4,096)</option>
            <option value="scores_add">Plain additive residual (state = 64)</option>
          </select>
        </label>
      </div>
      <canvas id="c-profile" class="short"></canvas>
      <div class="legend" id="leg-profile"></div>
    </div>
  </section>

  <!-- TAB 2 -->
  <section class="panel" id="tab-2" role="tabpanel" aria-labelledby="btn-2">
    <div class="grid-2">
      <div class="card">
        <h2>2A. Subtractive Attention (DiffTransformer / SAFER vs Untied Heads)</h2>
        <p class="note">Common-mode distractor cancellation via w = &alpha; &minus; &lambda;&beta;. Numerically, SAFER W_O(&Sigma;&alpha;v &minus; &Sigma;&beta;Sv) equals two untied heads with W_O2 = &minus;W_O S to machine precision.</p>
        <div class="controls">
          <label class="ctrl">Subtraction strength &lambda;:
            <input type="range" id="s-lam" min="0" max="24" step="1" value="16">
            <output id="o-lam">0.80</output>
          </label>
        </div>
        <canvas id="c-subattn"></canvas>
        <div class="legend" id="leg-subattn"></div>
        <div class="kpi-row" id="kpi-subattn"></div>
      </div>

      <div class="card">
        <h2>2B. PRISM tanh Gate Gradient Starvation at Initialization</h2>
        <p class="note">Relative gradient norm ||&part;L/&part;U|| reaching attention outputs at step 0 (d_slot = 32). With zero bias and standard &sigma;_g = 0.02 init, tanh(H W_g) sits near 0 and attenuates gradients by ~10&times;, unlike sigmoid (0.5) or standard residual (1.0).</p>
        <div class="controls">
          <label class="ctrl">Sweep axis:
            <select id="sel-gate-axis">
              <option value="scale">Init std &sigma;_g (at bias b = 0)</option>
              <option value="bias">Gate bias b_g (at &sigma;_g = 0.02)</option>
            </select>
          </label>
        </div>
        <canvas id="c-gategrad"></canvas>
        <div class="legend" id="leg-gategrad"></div>
        <div class="kpi-row" id="kpi-gategrad"></div>
      </div>
    </div>
  </section>

  <!-- TAB 3 -->
  <section class="panel" id="tab-3" role="tabpanel" aria-labelledby="btn-3">
    <div class="card" style="margin-bottom:18px;">
      <h2>3A. Exact 5-Atom Boolean Walsh–Hadamard Spectrum (32 Characters &chi;_S)</h2>
      <p class="note">Exact Fourier decomposition over all 32 valuations of (p, q, r, s, t). Notice how implication has a large DC bias (f&#x0302;(&empty;) = +0.5), negating a formula flips every coefficient sign, and 5-atom parity concentrates 100% energy on one degree-5 character.</p>
      <div class="controls">
        <label class="ctrl">Formula:
          <select id="sel-formula"></select>
        </label>
      </div>
      <canvas id="c-walsh" class="tall"></canvas>
      <div class="kpi-row" id="kpi-walsh"></div>
    </div>

    <div class="grid-2">
      <div class="card">
        <h2>3B. Krohn–Rhodes / Barrington Complexity Ladder (R0..S5)</h2>
        <p class="note">Programmatically computed group orders and commutator derived series. Solvable groups (R0..F20) admit constant-depth TC&sup0; shortcuts; non-solvable A5/S5 stall at [G,G] = A5 and require &Omega;(log k) parallel depth or O(k) serial steps.</p>
        <div class="controls">
          <label class="ctrl">Chain length k highlight:
            <input type="range" id="s-klen" min="0" max="5" step="1" value="3">
            <output id="o-klen">16</output>
          </label>
        </div>
        <canvas id="c-kr"></canvas>
        <div class="legend" id="leg-kr"></div>
        <table id="tbl-kr"></table>
      </div>

      <div class="card">
        <h2>3C. Kripke 3-Valued Fixed Points vs Classical Synchronous Oscillation</h2>
        <p class="note">Strong Kleene iteration from all-&perp; is monotone and always converges in &le; n steps. Select "Mutual negation" to see a 2-fixed-point consistent system oscillate forever under classical updates, refuting oscillation-as-paradox.</p>
        <div class="controls">
          <label class="ctrl">System:
            <select id="sel-kripke"></select>
          </label>
          <label class="ctrl">Step t:
            <input type="range" id="s-kstep" min="0" max="8" step="1" value="4">
            <output id="o-kstep">4</output>
          </label>
        </div>
        <div id="kripke-meta" class="note"></div>
        <div class="kripke-grid" id="kripke-tables"></div>
      </div>
    </div>
  </section>

  <!-- TAB 4 -->
  <section class="panel" id="tab-4" role="tabpanel" aria-labelledby="btn-4">
    <div class="grid-2">
      <div class="card">
        <h2>4A. Random-Init Metric Floor Trap (Untrained vs Trained)</h2>
        <p class="note">Independent untrained MLPs evaluated on 5-atom Boolean inputs score high raw cross-seed Walsh cosine even without DC. Subtracting mismatched formula pairs drives the untrained floor to ~0.00 while preserving learned signal.</p>
        <canvas id="c-floors" class="tall"></canvas>
        <div class="legend" id="leg-floors"></div>
      </div>

      <div class="card">
        <h2>4B. Fixed-Budget Slot Fragmentation (d_total = 128)</h2>
        <p class="note">Slicing d_total = 128 into k hard slots shrinks per-slot dimension to 128/k and creates k&sup2; attention maps per layer. Compare single-slot collision vs oracle-balanced routing and inspect Option A's routing/gate parameter share.</p>
        <div class="controls">
          <label class="ctrl">Slot count k:
            <input type="range" id="s-kslots" min="0" max="4" step="1" value="2">
            <output id="o-kslots">4 (d_s = 32)</output>
          </label>
        </div>
        <canvas id="c-frag"></canvas>
        <div class="legend" id="leg-frag"></div>
        <div class="kpi-row" id="kpi-frag"></div>
      </div>
    </div>
  </section>
</div>

<script>
const DATA = __SIM_DATA_JSON__;

function cssVar(name) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

function colors() {
  return {
    bg: cssVar('--surface'),
    grid: cssVar('--border'),
    text: cssVar('--text'),
    muted: cssVar('--muted'),
    blue: cssVar('--accent'),
    teal: cssVar('--teal'),
    coral: cssVar('--coral'),
    amber: cssVar('--amber'),
    purple: cssVar('--purple'),
  };
}

function prepCanvas(id) {
  const cv = document.getElementById(id);
  const dpr = Math.max(1, window.devicePixelRatio || 1);
  const rect = cv.getBoundingClientRect();
  const w = Math.max(320, rect.width || 560);
  const h = Math.max(200, rect.height || 300);
  cv.width = Math.round(w * dpr);
  cv.height = Math.round(h * dpr);
  const ctx = cv.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  return { ctx, w, h };
}

function drawAxes(ctx, pad, w, h, xTicks, yMin, yMax, yTicks, xLabel, yLabel) {
  const c = colors();
  const pw = w - pad.l - pad.r;
  const ph = h - pad.t - pad.b;

  ctx.strokeStyle = c.grid;
  ctx.lineWidth = 1;
  ctx.font = '11px ui-monospace, Consolas, monospace';
  ctx.fillStyle = c.muted;

  for (const yt of yTicks) {
    const y = pad.t + ph * (1 - (yt - yMin) / (yMax - yMin));
    ctx.beginPath();
    ctx.moveTo(pad.l, y);
    ctx.lineTo(pad.l + pw, y);
    ctx.stroke();
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    ctx.fillText(typeof yt === 'number' ? yt.toFixed(Math.abs(yt) < 10 && yt % 1 !== 0 ? 2 : 0) : yt, pad.l - 7, y);
  }

  ctx.strokeStyle = c.muted;
  ctx.beginPath();
  ctx.moveTo(pad.l, pad.t);
  ctx.lineTo(pad.l, pad.t + ph);
  ctx.lineTo(pad.l + pw, pad.t + ph);
  ctx.stroke();

  if (xTicks && xTicks.length) {
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    xTicks.forEach((tk, idx) => {
      const x = xTicks.length === 1 ? pad.l + pw / 2 : pad.l + (pw * idx) / (xTicks.length - 1);
      ctx.fillText(String(tk), x, pad.t + ph + 6);
    });
  }

  if (xLabel) {
    ctx.textAlign = 'center';
    ctx.textBaseline = 'bottom';
    ctx.fillText(xLabel, pad.l + pw / 2, h - 2);
  }
  if (yLabel) {
    ctx.save();
    ctx.translate(13, pad.t + ph / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    ctx.fillText(yLabel, 0, 0);
    ctx.restore();
  }
  return { pw, ph };
}

function drawLineSeries(ctx, pad, pw, ph, ys, yMin, yMax, color, dashed = false, marker = true) {
  ctx.save();
  ctx.strokeStyle = color;
  ctx.fillStyle = color;
  ctx.lineWidth = 2.2;
  if (dashed) ctx.setLineDash([6, 4]);
  ctx.beginPath();
  ys.forEach((v, i) => {
    const x = ys.length === 1 ? pad.l + pw / 2 : pad.l + (pw * i) / (ys.length - 1);
    const y = pad.t + ph * (1 - (v - yMin) / (yMax - yMin));
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  });
  ctx.stroke();
  ctx.setLineDash([]);
  if (marker) {
    ys.forEach((v, i) => {
      const x = ys.length === 1 ? pad.l + pw / 2 : pad.l + (pw * i) / (ys.length - 1);
      const y = pad.t + ph * (1 - (v - yMin) / (yMax - yMin));
      ctx.beginPath();
      ctx.arc(x, y, 3.2, 0, Math.PI * 2);
      ctx.fill();
    });
  }
  ctx.restore();
}

function setLegend(id, items) {
  document.getElementById(id).innerHTML = items.map(
    it => `<span class="leg-item"><span class="swatch" style="background:${it.color}"></span>${it.label}</span>`
  ).join('');
}

// --- Top stat strip ---
function renderTopStats() {
  const b64 = DATA.binding_capacity.curves['64'];
  const iL8 = DATA.binding_capacity.L_list.indexOf(8);
  const err = DATA.subtractive_attention.safer_vs_2head_max_err.toExponential(2);
  const uDelta = DATA.random_init_floors.untrained_matched_minus_mismatched[2];
  const tDelta = DATA.random_init_floors.trained_matched_minus_mismatched[2];
  document.getElementById('top-stats').innerHTML = `
    <div class="pill">HRR (d=64, L=8): <strong>${(b64.hrr[iL8] * 100).toFixed(1)}%</strong></div>
    <div class="pill">SAFER &equiv; 2-head err: <strong>${err}</strong></div>
    <div class="pill">Walsh floor (untrained &rarr; trained): <strong>${uDelta.toFixed(3)} &rarr; +${tDelta.toFixed(3)}</strong></div>
  `;
}

// --- 1A. Binding capacity ---
function renderBinding() {
  const bc = DATA.binding_capacity;
  const idx = Number(document.getElementById('s-dh').value);
  const d = bc.d_list[idx];
  const cur = bc.curves[String(d)];
  document.getElementById('o-dh').textContent = String(d);
  document.getElementById('o-tpr-sq').textContent = `${cur.d_tpr_matched} (${cur.d_tpr_matched ** 2} scalars)`;

  const { ctx, w, h } = prepCanvas('c-binding');
  const pad = { l: 48, r: 16, t: 14, b: 40 };
  const { pw, ph } = drawAxes(ctx, pad, w, h, bc.L_list, 0, 1.05, [0, 0.25, 0.5, 0.75, 1.0], 'Superposed role-filler pairs (L)', 'Top-1 accuracy');
  const c = colors();

  drawLineSeries(ctx, pad, pw, ph, cur.tpr_same_d, 0, 1.05, c.purple, false);
  drawLineSeries(ctx, pad, pw, ph, cur.hrr, 0, 1.05, c.blue, false);
  drawLineSeries(ctx, pad, pw, ph, cur.hiratani_theory, 0, 1.05, c.teal, true, false);
  drawLineSeries(ctx, pad, pw, ph, cur.tpr_matched_state, 0, 1.05, c.amber, false);
  drawLineSeries(ctx, pad, pw, ph, cur.additive, 0, 1.05, c.coral, false);

  setLegend('leg-binding', [
    { color: c.purple, label: `TPR same d_h=${d} (state ${d * d})` },
    { color: c.blue, label: `HRR (state ${d})` },
    { color: c.teal, label: 'Hiratani–Sompolinsky theory (dashed)' },
    { color: c.amber, label: `TPR matched state (d=${cur.d_tpr_matched})` },
    { color: c.coral, label: 'Additive unbound' },
  ]);
}

// --- 1B. Belief revision ---
function renderRevision() {
  const rev = DATA.belief_revision;
  const mode = document.getElementById('sel-rev-mode').value;
  const slider = document.getElementById('s-rev');
  const grid = mode === 'prism_tanh' ? rev.g_grid : (mode === 'global_decay' ? rev.lam_grid : rev.beta_grid);
  const sym = mode === 'prism_tanh' ? 'g' : (mode === 'global_decay' ? 'λ' : 'β');
  document.getElementById('lbl-rev-param').textContent = sym;
  const pIdx = Math.min(grid.length - 1, Number(slider.value));
  const pVal = grid[pIdx];
  document.getElementById('o-rev').textContent = pVal.toFixed(2);

  const series = rev[mode];
  const { ctx, w, h } = prepCanvas('c-revision');
  const pad = { l: 48, r: 16, t: 14, b: 40 };
  const xTicks = [grid[0], grid[5], grid[10], grid[15], grid[20]].map(v => v.toFixed(1));
  const { pw, ph } = drawAxes(ctx, pad, w, h, xTicks, -1.0, 1.05, [-1.0, -0.5, 0.0, 0.5, 1.0], `Parameter ${sym}`, 'Cosine similarity');
  const c = colors();

  // Zero line
  const y0 = pad.t + ph * (1 - (0 - (-1.0)) / 2.05);
  ctx.strokeStyle = c.muted;
  ctx.setLineDash([3, 3]);
  ctx.beginPath(); ctx.moveTo(pad.l, y0); ctx.lineTo(pad.l + pw, y0); ctx.stroke();
  ctx.setLineDash([]);

  // Vertical cursor at selected parameter
  const xCur = pad.l + (pw * pIdx) / (grid.length - 1);
  ctx.strokeStyle = c.blue;
  ctx.lineWidth = 1.5;
  ctx.beginPath(); ctx.moveTo(xCur, pad.t); ctx.lineTo(xCur, pad.t + ph); ctx.stroke();

  drawLineSeries(ctx, pad, pw, ph, series.cos_new, -1.0, 1.05, c.teal, false, false);
  drawLineSeries(ctx, pad, pw, ph, series.cos_old, -1.0, 1.05, c.coral, false, false);
  drawLineSeries(ctx, pad, pw, ph, series.cos_bg, -1.0, 1.05, c.blue, true, false);

  setLegend('leg-revision', [
    { color: c.teal, label: 'cos(q, v_new) — target belief' },
    { color: c.coral, label: 'cos(q, v_old) — defeated belief ghost' },
    { color: c.blue, label: 'Background roles preserved (dashed)' },
  ]);

  const cn = series.cos_new[pIdx], co = series.cos_old[pIdx], cb = series.cos_bg[pIdx];
  document.getElementById('kpi-revision').innerHTML = `
    <div class="kpi"><div class="lbl">New belief cos(q, v_new)</div><div class="val" style="color:${c.teal}">${cn.toFixed(3)}</div></div>
    <div class="kpi"><div class="lbl">Old ghost cos(q, v_old)</div><div class="val" style="color:${c.coral}">${co.toFixed(3)}</div></div>
    <div class="kpi"><div class="lbl">Background roles preserved</div><div class="val" style="color:${c.blue}">${cb.toFixed(3)}</div></div>
  `;
}

// --- 1C. Retrieval profile ---
function renderProfile() {
  const prof = DATA.binding_capacity.sample_profiles;
  const key = document.getElementById('sel-profile').value;
  const scores = prof[key];
  const { ctx, w, h } = prepCanvas('c-profile');
  const pad = { l: 48, r: 16, t: 14, b: 36 };
  const minV = Math.min(-0.6, ...scores) - 0.1;
  const maxV = Math.max(1.1, ...scores) + 0.1;
  const ticks = [minV, 0, maxV / 2, maxV].map(v => Number(v.toFixed(2)));
  const { pw, ph } = drawAxes(ctx, pad, w, h, scores.map((_, i) => i), minV, maxV, ticks, 'Vocab atom index (0 = target, 1..7 = other bound roles, 8..19 = unbound)', 'Dot score');
  const c = colors();
  const y0 = pad.t + ph * (1 - (0 - minV) / (maxV - minV));
  const bw = (pw / scores.length) * 0.72;

  scores.forEach((v, i) => {
    const cx = pad.l + (pw * (i + 0.5)) / scores.length;
    const yv = pad.t + ph * (1 - (v - minV) / (maxV - minV));
    ctx.fillStyle = i === 0 ? c.teal : (i < prof.L ? c.amber : c.muted);
    ctx.fillRect(cx - bw / 2, Math.min(y0, yv), bw, Math.abs(yv - y0));
  });

  setLegend('leg-profile', [
    { color: c.teal, label: 'Target filler (atom 0)' },
    { color: c.amber, label: 'Fillers bound to other roles (1–7)' },
    { color: c.muted, label: 'Unbound vocab atoms (8–19)' },
  ]);
}

// --- 2A. Subtractive attention ---
function renderSubAttn() {
  const sa = DATA.subtractive_attention;
  const idx = Number(document.getElementById('s-lam').value);
  const lam = sa.lam_grid[idx];
  document.getElementById('o-lam').textContent = lam.toFixed(2);

  const wEff = sa.diff_weights_by_lam[idx];
  const { ctx, w, h } = prepCanvas('c-subattn');
  const pad = { l: 48, r: 16, t: 16, b: 44 };
  const shortLabels = ['Tgt', 'Neg', 'D1', 'D2', 'D3', 'D4', 'D5', 'D6', 'D7', 'D8'];
  const { pw, ph } = drawAxes(ctx, pad, w, h, shortLabels, -0.35, 0.45, [-0.3, -0.15, 0, 0.15, 0.3, 0.45], 'Token position', 'Effective weight');
  const c = colors();
  const y0 = pad.t + ph * (1 - (0 - (-0.35)) / 0.8);
  const step = pw / wEff.length;
  const bw = step * 0.32;

  sa.alpha.forEach((a, i) => {
    const cx = pad.l + step * (i + 0.5);
    // alpha bar (left)
    const ya = pad.t + ph * (1 - (a - (-0.35)) / 0.8);
    ctx.fillStyle = c.muted;
    ctx.fillRect(cx - bw - 1, Math.min(y0, ya), bw, Math.abs(ya - y0));
    // alpha - lam * beta bar (right)
    const ye = pad.t + ph * (1 - (wEff[i] - (-0.35)) / 0.8);
    ctx.fillStyle = i === 0 ? c.teal : (i === 1 ? c.coral : c.blue);
    ctx.fillRect(cx + 1, Math.min(y0, ye), bw, Math.abs(ye - y0));
  });

  const stdDist = sa.distractor_mass_l1[0];
  const curDist = sa.distractor_mass_l1[idx];
  setLegend('leg-subattn', [
    { color: c.muted, label: 'Standard softmax α (left bar)' },
    { color: c.teal, label: 'Target (α − λβ)' },
    { color: c.coral, label: 'Mismatch / Neg (α − λβ)' },
    { color: c.blue, label: 'Distractors (α − λβ)' },
  ]);
  document.getElementById('kpi-subattn').innerHTML = `
    <div class="kpi"><div class="lbl">Target weight</div><div class="val" style="color:${c.teal}">${sa.target_weight[idx].toFixed(3)}</div></div>
    <div class="kpi"><div class="lbl">Mismatch weight</div><div class="val" style="color:${c.coral}">${sa.mismatch_weight[idx].toFixed(3)}</div></div>
    <div class="kpi"><div class="lbl">Distractor L1 (vs std ${stdDist.toFixed(2)})</div><div class="val" style="color:${c.blue}">${curDist.toFixed(3)}</div></div>
    <div class="kpi"><div class="lbl">SAFER &minus; 2-head max err</div><div class="val">${sa.safer_vs_2head_max_err.toExponential(1)}</div></div>
  `;
}

// --- 2B. Gate gradients ---
function renderGateGrad() {
  const gg = DATA.gate_gradients;
  const axis = document.getElementById('sel-gate-axis').value;
  const { ctx, w, h } = prepCanvas('c-gategrad');
  const pad = { l: 48, r: 16, t: 14, b: 40 };
  const c = colors();

  if (axis === 'scale') {
    const xs = gg.init_scales.map(s => String(s));
    const { pw, ph } = drawAxes(ctx, pad, w, h, xs, 0, 1.08, [0, 0.25, 0.5, 0.75, 1.0], 'Gate weight init std σ_g (bias b = 0)', '||∂L/∂U|| / ||∂L/∂Out||');
    drawLineSeries(ctx, pad, pw, ph, xs.map(() => 1.0), 0, 1.08, c.muted, true, false);
    drawLineSeries(ctx, pad, pw, ph, gg.sigmoid_ratio_vs_scale, 0, 1.08, c.teal, false);
    drawLineSeries(ctx, pad, pw, ph, gg.tanh_ratio_vs_scale, 0, 1.08, c.coral, false);
  } else {
    const xs = gg.bias_grid.map(b => b.toFixed(1));
    const { pw, ph } = drawAxes(ctx, pad, w, h, xs.filter((_, i) => i % 2 === 0), 0, 1.08, [0, 0.25, 0.5, 0.75, 1.0], 'Gate bias b_g (at σ_g = 0.02)', '||∂L/∂U|| / ||∂L/∂Out||');
    drawLineSeries(ctx, pad, pw, ph, gg.bias_grid.map(() => 1.0), 0, 1.08, c.muted, true, false);
    drawLineSeries(ctx, pad, pw, ph, gg.sigmoid_ratio_vs_bias, 0, 1.08, c.teal, false);
    drawLineSeries(ctx, pad, pw, ph, gg.tanh_ratio_vs_bias, 0, 1.08, c.coral, false);
  }

  const i002 = gg.init_scales.indexOf(0.02);
  setLegend('leg-gategrad', [
    { color: c.muted, label: 'Standard residual (1.00, dashed)' },
    { color: c.teal, label: 'Sigmoid gate' },
    { color: c.coral, label: 'PRISM tanh gate' },
  ]);
  document.getElementById('kpi-gategrad').innerHTML = `
    <div class="kpi"><div class="lbl">tanh grad @ σ=0.02, b=0</div><div class="val" style="color:${c.coral}">${(gg.tanh_ratio_vs_scale[i002] * 100).toFixed(1)}%</div></div>
    <div class="kpi"><div class="lbl">sigmoid grad @ σ=0.02, b=0</div><div class="val" style="color:${c.teal}">${(gg.sigmoid_ratio_vs_scale[i002] * 100).toFixed(1)}%</div></div>
    <div class="kpi"><div class="lbl">Linear layer sign split (+/-)</div><div class="val">${(gg.linear_pos_frac * 100).toFixed(1)}% / ${(gg.linear_neg_frac * 100).toFixed(1)}%</div></div>
  `;
}

// --- 3A. Walsh-Hadamard ---
function initFormulaSelect() {
  const sel = document.getElementById('sel-formula');
  DATA.walsh_spectra.formulas.forEach((f, i) => {
    const opt = document.createElement('option');
    opt.value = String(i);
    opt.textContent = f.title;
    sel.appendChild(opt);
  });
  sel.value = '2'; // p -> q default
}

function renderWalsh() {
  const ws = DATA.walsh_spectra;
  const f = ws.formulas[Number(document.getElementById('sel-formula').value)];
  const { ctx, w, h } = prepCanvas('c-walsh');
  const pad = { l: 48, r: 16, t: 16, b: 48 };
  const { pw, ph } = drawAxes(ctx, pad, w, h, ws.subset_labels, -1.05, 1.05, [-1.0, -0.5, 0.0, 0.5, 1.0], 'Walsh character subset S (grouped by degree |S|)', 'Coefficient f̂(S)');
  const c = colors();
  const degColors = [c.muted, c.blue, c.teal, c.amber, c.purple, c.coral];

  const y0 = pad.t + ph * 0.5;
  const bw = (pw / 32) * 0.72;
  f.coeffs.forEach((val, i) => {
    const cx = pad.l + (pw * (i + 0.5)) / 32;
    const yv = pad.t + ph * (1 - (val + 1.05) / 2.1);
    ctx.fillStyle = degColors[ws.subset_degrees[i]];
    ctx.fillRect(cx - bw / 2, Math.min(y0, yv), bw, Math.abs(yv - y0));
  });

  document.getElementById('kpi-walsh').innerHTML = `
    <div class="kpi"><div class="lbl">True fraction</div><div class="val">${(f.true_frac * 100).toFixed(1)}%</div></div>
    <div class="kpi"><div class="lbl">DC bias f̂(∅)</div><div class="val">${f.dc_coeff >= 0 ? '+' : ''}${f.dc_coeff.toFixed(3)}</div></div>
    <div class="kpi"><div class="lbl">Degree centroid (no DC)</div><div class="val">${f.degree_centroid.toFixed(2)}</div></div>
    <div class="kpi"><div class="lbl">Spectral entropy</div><div class="val">${f.spectral_entropy_bits.toFixed(2)} bits</div></div>
    <div class="kpi"><div class="lbl">Non-zero characters</div><div class="val">${f.nonzero_chars} / 32</div></div>
  `;
}

// --- 3B. Krohn-Rhodes ---
function renderKrohnRhodes() {
  const kr = DATA.krohn_rhodes;
  const kIdx = Number(document.getElementById('s-klen').value);
  const kVal = kr.k_values[kIdx];
  document.getElementById('o-klen').textContent = String(kVal);

  const { ctx, w, h } = prepCanvas('c-kr');
  const pad = { l: 48, r: 16, t: 14, b: 40 };
  const { pw, ph } = drawAxes(ctx, pad, w, h, kr.k_values, 0, 66, [0, 8, 16, 32, 64], 'Word length k', 'Depth / Steps');
  const c = colors();

  const xCur = pad.l + (pw * kIdx) / (kr.k_values.length - 1);
  ctx.strokeStyle = c.blue;
  ctx.lineWidth = 1.5;
  ctx.beginPath(); ctx.moveTo(xCur, pad.t); ctx.lineTo(xCur, pad.t + ph); ctx.stroke();

  drawLineSeries(ctx, pad, pw, ph, kr.k_values, 0, 66, c.muted, true); // O(k) sequential
  drawLineSeries(ctx, pad, pw, ph, kr.ladder[5].parallel_depths, 0, 66, c.coral, false); // S5 / A5 log k
  drawLineSeries(ctx, pad, pw, ph, kr.ladder[3].parallel_depths, 0, 66, c.teal, false);  // F20 TC0
  drawLineSeries(ctx, pad, pw, ph, kr.ladder[0].parallel_depths, 0, 66, c.blue, false);  // R0 AC0

  setLegend('leg-kr', [
    { color: c.muted, label: 'Sequential O(k) steps (dashed)' },
    { color: c.coral, label: 'A5 / S5 parallel depth Ω(log k)' },
    { color: c.teal, label: 'F20 solvable TC⁰ depth' },
    { color: c.blue, label: 'R0 aperiodic AC⁰ depth' },
  ]);

  const tbl = document.getElementById('tbl-kr');
  tbl.innerHTML = `
    <thead><tr><th>Group</th><th>Order</th><th>Derived series</th><th>Class</th><th>Parallel @ k=${kVal}</th></tr></thead>
    <tbody>
      ${kr.ladder.map(g => `
        <tr>
          <td><strong>${g.name}</strong></td>
          <td class="mono">${g.order}</td>
          <td class="mono">[${g.derived_series.join(' &rarr; ')}]</td>
          <td>${g.circuit_class}</td>
          <td class="mono">${g.parallel_depths[kIdx]}</td>
        </tr>`).join('')}
    </tbody>
  `;
}

// --- 3C. Kripke ---
function initKripkeSelect() {
  const sel = document.getElementById('sel-kripke');
  DATA.kripke.systems.forEach((s, i) => {
    const opt = document.createElement('option');
    opt.value = String(i);
    opt.textContent = s.title;
    sel.appendChild(opt);
  });
  sel.value = '1'; // Mutual negation counterexample default
}

function cellClass(sym) {
  return sym === 'T' ? 'cell-T' : (sym === 'F' ? 'cell-F' : 'cell-U');
}

function renderKripke() {
  const sys = DATA.kripke.systems[Number(document.getElementById('sel-kripke').value)];
  const step = Number(document.getElementById('s-kstep').value);
  document.getElementById('o-kstep').textContent = String(step);

  const fps = sys.classical_fixed_points.length
    ? sys.classical_fixed_points.map(fp => `(${fp.join(',')})`).join(', ')
    : 'none';

  document.getElementById('kripke-meta').innerHTML =
    `<strong>Equations:</strong> <code>${sys.equations.join(' ; ')}</code> &nbsp;|&nbsp; ` +
    `<strong>Classical FPs (${sys.classical_fp_count}):</strong> <code>${fps}</code> &nbsp;|&nbsp; ` +
    `<strong>Regime:</strong> ${sys.expected_regime}`;

  function buildTrace(title, trace) {
    return `<div>
      <div style="font-weight:600;font-size:0.84rem;margin-bottom:4px;">${title}</div>
      <table class="trace-table">
        <thead><tr><th>t</th>${sys.vars.map(v => `<th>${v}</th>`).join('')}</tr></thead>
        <tbody>
          ${trace.map((row, t) => `
            <tr class="${t === step ? 'row-active' : ''}">
              <td>${t}</td>
              ${row.map(s => `<td class="${cellClass(s)}">${s}</td>`).join('')}
            </tr>`).join('')}
        </tbody>
      </table>
    </div>`;
  }

  document.getElementById('kripke-tables').innerHTML =
    buildTrace('Classical sync (from all-F)', sys.trace_classical) +
    buildTrace('Kripke Kleene (from all-⊥)', sys.trace_kripke);
}

// --- 4A. Random-init floors ---
function renderFloors() {
  const fl = DATA.random_init_floors;
  const { ctx, w, h } = prepCanvas('c-floors');
  const pad = { l: 48, r: 16, t: 16, b: 40 };
  const { pw, ph } = drawAxes(ctx, pad, w, h, fl.d_list, -0.08, 1.05, [0.0, 0.25, 0.5, 0.75, 1.0], 'Hidden width d', 'Cross-seed Walsh cosine');
  const c = colors();

  drawLineSeries(ctx, pad, pw, ph, fl.untrained_raw_all, -0.08, 1.05, c.coral, true);
  drawLineSeries(ctx, pad, pw, ph, fl.untrained_raw_nodc, -0.08, 1.05, c.amber, true);
  drawLineSeries(ctx, pad, pw, ph, fl.trained_matched_minus_mismatched, -0.08, 1.05, c.teal, false);
  drawLineSeries(ctx, pad, pw, ph, fl.untrained_matched_minus_mismatched, -0.08, 1.05, c.blue, false);

  setLegend('leg-floors', [
    { color: c.coral, label: 'Untrained raw Walsh cosine (with DC) — FALSE ALARM' },
    { color: c.amber, label: 'Untrained raw cosine (no DC) — STILL HIGH' },
    { color: c.teal, label: 'Trained matched − mismatched (calibrated signal)' },
    { color: c.blue, label: 'Untrained matched − mismatched (flat ~0.00 floor)' },
  ]);
}

// --- 4B. Slot fragmentation ---
function renderFrag() {
  const sf = DATA.slot_fragmentation;
  const kIdx = Number(document.getElementById('s-kslots').value);
  const k = sf.k_list[kIdx];
  const entry = sf.by_k[String(k)];
  const full = sf.by_k['1'];
  document.getElementById('o-kslots').textContent = `${k} (d_s = ${entry.d_s})`;

  const { ctx, w, h } = prepCanvas('c-frag');
  const pad = { l: 48, r: 16, t: 14, b: 40 };
  const { pw, ph } = drawAxes(ctx, pad, w, h, sf.L_list, 0, 1.05, [0, 0.25, 0.5, 0.75, 1.0], 'Total bound pairs L (at fixed d_total = 128)', 'Top-1 accuracy');
  const c = colors();

  drawLineSeries(ctx, pad, pw, ph, full.acc_single_slot, 0, 1.05, c.blue, true);
  drawLineSeries(ctx, pad, pw, ph, entry.acc_oracle_split, 0, 1.05, c.teal, false);
  drawLineSeries(ctx, pad, pw, ph, entry.acc_single_slot, 0, 1.05, c.coral, false);

  setLegend('leg-frag', [
    { color: c.blue, label: 'Full stream k=1, d_s=128 (dashed)' },
    { color: c.teal, label: `Oracle-routed k=${k} slots (ceil(L/${k}) per slot)` },
    { color: c.coral, label: `Single-slot collision (all L in d_s=${entry.d_s})` },
  ]);

  document.getElementById('kpi-frag').innerHTML = `
    <div class="kpi"><div class="lbl">Attention maps / layer (k&sup2;)</div><div class="val" style="color:${c.coral}">${entry.attention_maps_per_layer}</div></div>
    <div class="kpi"><div class="lbl">Option A routing + gate share</div><div class="val" style="color:${c.amber}">${(entry.optA_routing_share * 100).toFixed(1)}%</div></div>
    <div class="kpi"><div class="lbl">Option A FFN params (vs GPT-2)</div><div class="val">${entry.optA_ffn_params.toLocaleString()} / ${(8 * sf.d_total * sf.d_total).toLocaleString()}</div></div>
  `;
}

function renderActiveTab() {
  const active = document.querySelector('.panel.active').id;
  if (active === 'tab-1') { renderBinding(); renderRevision(); renderProfile(); }
  else if (active === 'tab-2') { renderSubAttn(); renderGateGrad(); }
  else if (active === 'tab-3') { renderWalsh(); renderKrohnRhodes(); renderKripke(); }
  else if (active === 'tab-4') { renderFloors(); renderFrag(); }
}

// Tab switching + keyboard navigation
const tabBtns = Array.from(document.querySelectorAll('.tab-btn'));
tabBtns.forEach((btn, idx) => {
  btn.addEventListener('click', () => {
    tabBtns.forEach(b => b.setAttribute('aria-selected', 'false'));
    document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
    btn.setAttribute('aria-selected', 'true');
    document.getElementById(btn.getAttribute('aria-controls')).classList.add('active');
    renderActiveTab();
  });
  btn.addEventListener('keydown', (e) => {
    if (e.key === 'ArrowRight') tabBtns[(idx + 1) % tabBtns.length].click();
    if (e.key === 'ArrowLeft') tabBtns[(idx - 1 + tabBtns.length) % tabBtns.length].click();
  });
});

// Wire controls
document.getElementById('s-dh').addEventListener('input', renderBinding);
document.getElementById('sel-rev-mode').addEventListener('change', () => {
  const mode = document.getElementById('sel-rev-mode').value;
  document.getElementById('s-rev').value = mode === 'delta_rule' ? '10' : (mode === 'prism_tanh' ? '0' : '10');
  renderRevision();
});
document.getElementById('s-rev').addEventListener('input', renderRevision);
document.getElementById('sel-profile').addEventListener('change', renderProfile);
document.getElementById('s-lam').addEventListener('input', renderSubAttn);
document.getElementById('sel-gate-axis').addEventListener('change', renderGateGrad);
document.getElementById('sel-formula').addEventListener('change', renderWalsh);
document.getElementById('s-klen').addEventListener('input', renderKrohnRhodes);
document.getElementById('sel-kripke').addEventListener('change', renderKripke);
document.getElementById('s-kstep').addEventListener('input', renderKripke);
document.getElementById('s-kslots').addEventListener('input', renderFrag);

window.addEventListener('resize', renderActiveTab);
window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', renderActiveTab);

// Initial render
initFormulaSelect();
initKripkeSelect();
renderTopStats();
renderActiveTab();
</script>
</body>
</html>
"""


def build_explorer(out_path: Path = DEFAULT_OUT, seed: int = 0) -> Path:
    data = run_all_simulations(seed=seed)
    payload = json.dumps(data, separators=(",", ":"))
    html = HTML_TEMPLATE.replace("__SIM_DATA_JSON__", payload)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    return out_path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output HTML path")
    ap.add_argument("--seed", type=int, default=0, help="RNG seed for simulations")
    args = ap.parse_args(argv)
    out = build_explorer(args.out, seed=args.seed)
    print(f"Wrote {out} ({out.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
