/* One Becomes Many — every chart reads window.MOELAB (docs/data.js, exported from the training logs).
   Narrative sentences live in findings.js (window.MOELAB_TEXT) and are filled with numbers computed here. */
(function () {
'use strict';
// The data files (data.js, findings.js, learn.js, phase2.js) are loaded after first paint by editorial.js, which then calls
// window.MOELAB_START; only the hero animation needs nothing from them, so it starts immediately.
let D, T, RUNS = {}, FR = {}, ANA = {};
function bindData() {
  D = window.MOELAB || { runs: {}, frames: {}, ana: {}, bench: {} };
  T = window.MOELAB_TEXT || {};
  RUNS = D.runs; FR = D.frames; ANA = D.ana;
}
window.MOELAB_APP = true;
const $ = s => document.querySelector(s);
const SVGNS = 'http://www.w3.org/2000/svg';
const css = v => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const reduce = window.matchMedia && matchMedia('(prefers-reduced-motion: reduce)').matches;

const SLOTS = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#6250d6', '#e34948'];
const COLOR = {
  'dense': '#57606a', 'dense-cont': '#57606a', 'dense-full': '#9aa3ab', 'dense-wide': '#008300', 'bal-dense': '#57606a',
  'up-copy': '#eb6834', 'up-copy-switch': '#c2410c', 'up-slice': '#1baf7a', 'up-slice-noscale': '#7fd8b5',
  'up-partition': '#eda100', 'up-drop': '#e87ba4', 'up-shared': '#6250d6', 'moe-scratch': '#e34948',
  'stageA': '#2a78d6', 'stageA-cont': '#2a78d6', 'grow-clone': '#e34948', 'grow-clone-prob': '#1baf7a',
  'grow-drop': '#e87ba4', 'grow-drop-prob': '#6250d6', 'grow-noise': '#eda100', 'grow-clone-nobal': '#8f1d1c',
  'grow-clone-prob-nobal': '#0e6b4a', 'grow-clone-k32': '#eb6834',
  'bal-none': '#e34948', 'bal-none-sigmoid': '#f19c9b', 'bal-aux': '#2a78d6', 'bal-aux-1e-3': '#7fb2ec', 'bal-aux-1e-1': '#16457f',
  'bal-aux-seq': '#eda100', 'bal-aux-g4': '#eb6834', 'bal-bias': '#f0a6c4', 'bal-bias-seq': '#e87ba4', 'bal-bias-fast': '#9c1f5a',
  'bal-bias-softmax': '#6250d6', 'bal-cf1': '#c2410c', 'bal-cf125': '#eb6834', 'bal-zloss': '#1baf7a', 'bal-bf16-router': '#008300',
  'bal-init-big': '#0e6b4a',
};
const LABEL = {
  'dense': 'dense', 'dense-cont': 'dense, continued', 'dense-full': 'dense, no restart', 'dense-wide': 'dense 8× wide',
  'up-copy': 'copy · top-1', 'up-copy-switch': 'copy · Switch gate', 'up-slice': 'slice · exact', 'up-slice-noscale': 'slice, no scale factor',
  'up-partition': 'random partition', 'up-drop': 'drop-upcycling', 'up-shared': 'shared + routed', 'moe-scratch': 'MoE from scratch',
  'bal-none': 'none (softmax)', 'bal-none-sigmoid': 'none (sigmoid)', 'bal-aux': 'aux α=0.01', 'bal-aux-1e-3': 'aux α=0.001',
  'bal-aux-1e-1': 'aux α=0.1', 'bal-aux-seq': 'aux, per sequence', 'bal-aux-g4': 'aux, per 4 seqs', 'bal-bias': 'bias u=1e-3',
  'bal-bias-seq': 'bias + seq loss', 'bal-bias-fast': 'bias u=1e-2', 'bal-bias-softmax': 'bias, softmax', 'bal-cf1': 'capacity 1.0',
  'bal-cf125': 'capacity 1.25', 'bal-zloss': 'z-loss', 'bal-bf16-router': 'bf16 router', 'bal-init-big': 'router init ×10',
};
const col = n => COLOR[n] || '#8b86a0';
const lab = n => LABEL[n] || n;
const f4 = v => v == null || isNaN(v) ? '—' : (+v).toFixed(4);
const f2 = v => v == null || isNaN(v) ? '—' : (+v).toFixed(2);
const sgn = (v, d = 4) => v == null || isNaN(v) ? '—' : (v >= 0 ? '+' : '−') + Math.abs(v).toFixed(d);
const Mt = t => (t / 1e6).toFixed(t % 1e6 ? 1 : 0) + 'M';
const mean = a => a.reduce((s, v) => s + v, 0) / Math.max(1, a.length);
const has = n => !!RUNS[n];

function shade(hex, k, n) {
  const v = parseInt(hex.slice(1), 16), r = v >> 16, g = (v >> 8) & 255, b = v & 255, t = 0.62 * k / Math.max(1, n - 1);
  return `rgb(${Math.round(r + (255 - r) * t)},${Math.round(g + (255 - g) * t)},${Math.round(b + (255 - b) * t)})`;
}
function el(tag, attrs, parent) {
  const e = document.createElementNS(SVGNS, tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  if (parent) parent.appendChild(e);
  return e;
}
function fill(id, html) { const e = document.getElementById(id); if (e && html != null) e.innerHTML = html; }

/* ------------------------------------------------------------------ theme + brand */
(function () {
  const b = $('#theme'), root = document.documentElement;
  b.addEventListener('click', () => {
    const dark = root.getAttribute('data-theme') ? root.getAttribute('data-theme') === 'dark' : matchMedia('(prefers-color-scheme: dark)').matches;
    root.setAttribute('data-theme', dark ? 'light' : 'dark');
    redrawAll();
  });
  const m = $('#brandmark');
  for (let i = 0; i < 8; i++) { const s = document.createElement('span'); s.style.background = shade(SLOTS[i % 4], i >> 2, 2); m.appendChild(s); }
})();

/* ------------------------------------------------------------------ scales + ticks */
function nice(lo, hi, n = 5) {
  const span = hi - lo || 1, step0 = span / n, p = Math.pow(10, Math.floor(Math.log10(step0)));
  const step = [1, 2, 2.5, 5, 10].map(m => m * p).find(s => span / s <= n + 0.5) || 10 * p;
  const out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(+v.toFixed(10));
  return out;
}
function logTicks(lo, hi) {
  const out = [];
  for (let e = Math.floor(Math.log10(lo)); e <= Math.ceil(Math.log10(hi)); e++)
    for (const m of [1, 2, 5]) { const v = m * Math.pow(10, e); if (v >= lo * 0.999 && v <= hi * 1.001) out.push(v); }
  return out;
}

/* ------------------------------------------------------------------ line chart */
const CHARTS = [];
function lineChart(host, series, o = {}) {
  host = typeof host === 'string' ? $(host) : host;
  if (!host) return null;
  const st = { series, o, hidden: new Set(o.hidden || []) };
  const W = o.w || 640, H = o.h || 300, m = Object.assign({ l: 50, r: 14, t: 12, b: 34 }, o.m || {});
  function draw(progress = 1) {
    host.innerHTML = '';
    const vis = st.series.filter(s => !st.hidden.has(s.name) && s.x.length);
    const all = st.series.filter(s => s.x.length);
    const xs = all.flatMap(s => s.x), ys = (vis.length ? vis : all).flatMap(s => s.y).filter(v => v != null && isFinite(v));
    let x0 = o.xmin ?? Math.min(...xs), x1 = o.xmax ?? Math.max(...xs);
    let y0 = o.ymin ?? Math.min(...ys), y1 = o.ymax ?? Math.max(...ys);
    if (o.ypad !== 0 && o.ymin == null) {
      if (o.ylog && y0 > 0) { y0 /= 1.15; y1 *= 1.15; }   // pad a log axis multiplicatively: an additive pad can push y0 below 0 and log() is NaN
      else { const p = (y1 - y0) * 0.06 || 0.1; y0 -= p; y1 += p; }
    }
    if (o.yclip) { y1 = Math.min(y1, y0 + o.yclip); }
    const lx = o.xlog, ly = o.ylog;
    const X = v => m.l + (W - m.l - m.r) * (lx ? (Math.log(v) - Math.log(x0)) / (Math.log(x1) - Math.log(x0)) : (v - x0) / (x1 - x0 || 1));
    const Y = v => H - m.b - (H - m.t - m.b) * (ly ? (Math.log(v) - Math.log(y0)) / (Math.log(y1) - Math.log(y0)) : (v - y0) / (y1 - y0 || 1));
    const svg = el('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': o.aria || 'chart' }, host);
    (o.bands || []).forEach(([a, b, t]) => {
      el('rect', { x: X(Math.max(a, x0)), y: m.t, width: Math.max(0, X(Math.min(b, x1)) - X(Math.max(a, x0))), height: H - m.t - m.b, fill: css('--rule-2') }, svg);
      if (t) { const tx = el('text', { x: X(Math.max(a, x0)) + 4, y: m.t + 12 }, svg); tx.textContent = t; }
    });
    const yt = ly ? logTicks(y0, y1) : nice(y0, y1, o.yn || 5);
    yt.forEach(v => { el('line', { x1: m.l, x2: W - m.r, y1: Y(v), y2: Y(v), class: 'gl' }, svg); const t = el('text', { x: m.l - 6, y: Y(v) + 3.5, 'text-anchor': 'end' }, svg); t.textContent = (o.yfmt || (v => +v.toPrecision(4)))(v); });
    const xt = lx ? logTicks(x0, x1) : nice(x0, x1, o.xn || 6);
    xt.forEach(v => { const t = el('text', { x: X(v), y: H - m.b + 16, 'text-anchor': 'middle' }, svg); t.textContent = (o.xfmt || Mt)(v); });
    el('line', { x1: m.l, x2: W - m.r, y1: H - m.b, y2: H - m.b, class: 'ax' }, svg);
    if (o.xlabel) { const t = el('text', { x: (m.l + W - m.r) / 2, y: H - 3, 'text-anchor': 'middle' }, svg); t.textContent = o.xlabel; }
    if (o.ylabel) { const t = el('text', { x: 12, y: (m.t + H - m.b) / 2, 'text-anchor': 'middle', transform: `rotate(-90 12 ${(m.t + H - m.b) / 2})` }, svg); t.textContent = o.ylabel; }
    (o.hlines || []).forEach(h => {
      if (h.y < y0 || h.y > y1) return;
      el('line', { x1: m.l, x2: W - m.r, y1: Y(h.y), y2: Y(h.y), stroke: h.color || css('--ink-2'), 'stroke-dasharray': '3 4', 'stroke-width': 1 }, svg);
      if (h.label) { const t = el('text', { x: W - m.r - 4, y: Y(h.y) - 5, 'text-anchor': 'end' }, svg); t.textContent = h.label; }
    });
    const clip = el('clipPath', { id: 'c' + Math.random().toString(36).slice(2) }, el('defs', {}, svg));
    el('rect', { x: m.l, y: m.t - 2, width: W - m.l - m.r, height: H - m.t - m.b + 4 }, clip);
    const g = el('g', { 'clip-path': `url(#${clip.id})` }, svg);
    const paths = [];
    st.series.forEach(s => {
      if (!s.x.length) return;
      let d = '', pen = false;
      s.x.forEach((x, i) => {
        const y = s.y[i];
        if (y == null || !isFinite(y) || (lx && x <= 0) || (ly && y <= 0)) { pen = false; return; }
        d += (pen ? 'L' : 'M') + X(x).toFixed(1) + ',' + Y(Math.max(Math.min(y, y1 * 10), ly ? y0 / 10 : -1e9)).toFixed(1); pen = true;
      });
      const p = el('path', { d, class: 'ln' + (st.hidden.has(s.name) ? ' dim' : ''), stroke: s.color, 'stroke-width': s.width || 1.8 }, g);
      if (s.dash) p.setAttribute('stroke-dasharray', s.dash);
      if (s.dots) s.x.forEach((x, i) => { if (s.y[i] != null && !st.hidden.has(s.name)) el('circle', { cx: X(x), cy: Y(s.y[i]), r: 2.6, fill: s.color }, g); });
      paths.push(p);
    });
    if (progress < 1 && !reduce) {
      paths.forEach(p => { const L = p.getTotalLength(); p.style.strokeDasharray = L; p.style.strokeDashoffset = L; p.getBoundingClientRect();
        p.style.transition = 'stroke-dashoffset 2.6s cubic-bezier(.3,.1,.2,1)'; p.style.strokeDashoffset = 0; });
    }
    // hover
    const tip = document.createElement('div'); tip.className = 'tip'; host.appendChild(tip);
    const cur = el('line', { y1: m.t, y2: H - m.b, stroke: css('--muted'), 'stroke-width': 1, opacity: 0, class: 'tipcur' }, svg);
    const move = ev => {
      const r = svg.getBoundingClientRect(), px = (ev.clientX - r.left) * W / r.width;
      const xv = lx ? Math.exp(Math.log(x0) + (px - m.l) / (W - m.l - m.r) * (Math.log(x1) - Math.log(x0))) : x0 + (px - m.l) / (W - m.l - m.r) * (x1 - x0);
      const rows = [];
      let xs_ = null;
      st.series.forEach(s => {
        if (st.hidden.has(s.name) || !s.x.length || s.notip) return;
        let bi = 0, bd = Infinity;
        s.x.forEach((x, i) => { const dd = Math.abs((lx ? Math.log(x) : x) - (lx ? Math.log(xv) : xv)); if (dd < bd && s.y[i] != null) { bd = dd; bi = i; } });
        if (s.x[bi] < x0 || s.x[bi] > x1) return;
        xs_ = xs_ ?? s.x[bi];
        rows.push(`<i style="background:${s.color}"></i>${s.label || s.name}: <b>${(o.tfmt || f4)(s.y[bi])}</b>`);
      });
      if (!rows.length) { tip.classList.remove('on'); return; }
      cur.setAttribute('x1', X(xv)); cur.setAttribute('x2', X(xv)); cur.setAttribute('opacity', .5);
      tip.innerHTML = `<div style="opacity:.7">${(o.xfmtTip || o.xfmt || Mt)(xs_ ?? xv)}</div>` + rows.slice(0, 12).join('<br>');
      tip.style.left = Math.min(Math.max(70, (ev.clientX - r.left)), r.width - 70) + 'px'; tip.style.top = (ev.clientY - r.top) + 'px'; tip.classList.add('on');
      tip.classList.toggle('below', ev.clientY - r.top < tip.offsetHeight + 20);   /* near the top edge the tooltip opens downwards instead of being cut off */
    };
    /* pointer events, so a tap on a phone shows the values as the mouse does on a desktop */
    svg.addEventListener('pointermove', move); svg.addEventListener('pointerdown', move);
    /* a finger lifting is not "leaving": on touch the tooltip stays until the next tap elsewhere */
    svg.addEventListener('pointerleave', ev => { if (ev.pointerType === 'touch') return; tip.classList.remove('on'); cur.setAttribute('opacity', 0); });
    if (!window.__tipDismiss) {
      window.__tipDismiss = true;
      document.addEventListener('pointerdown', ev => document.querySelectorAll('.tip.on').forEach(t => {
        const h = t.parentElement; if (h && !h.querySelector('svg').contains(ev.target)) { t.classList.remove('on'); const c = h.querySelector('.tipcur'); if (c) c.setAttribute('opacity', 0); }
      }));
    }
  }
  st.draw = draw;
  st.toggle = name => { st.hidden.has(name) ? st.hidden.delete(name) : st.hidden.add(name); draw(); };
  draw();
  CHARTS.push(st);
  return st;
}
function legend(host, chart, items) {
  host = $(host); if (!host || !chart) return;
  host.innerHTML = '';
  items.forEach(s => {
    const b = document.createElement('button');
    b.setAttribute('aria-pressed', !chart.hidden.has(s.name));
    b.innerHTML = `<i style="background:${s.color}"></i>${s.label || s.name}`;
    b.addEventListener('click', ev => {
      if (ev.altKey || ev.shiftKey) { items.forEach(o => chart.hidden.add(o.name)); chart.hidden.delete(s.name); }
      else chart.toggle(s.name);
      [...host.children].forEach((c, i) => c.setAttribute('aria-pressed', !chart.hidden.has(items[i].name)));
      chart.draw();
    });
    host.appendChild(b);
  });
}

/* ------------------------------------------------------------------ horizontal bars + scatter */
function barsH(host, items, o = {}) {
  host = $(host); if (!host || !items.length) return;
  host.innerHTML = '';
  const W = o.w || 560, rh = o.rh || 26, m = { l: o.l || 150, r: 70, t: 6, b: 22 }, H = m.t + m.b + rh * items.length;
  const vs = items.map(i => i.v), lo = Math.min(0, ...vs), hi = Math.max(0, ...vs);
  const X = v => m.l + (W - m.l - m.r) * (v - lo) / (hi - lo || 1);
  const svg = el('svg', { viewBox: `0 0 ${W} ${H}` }, host);
  nice(lo, hi, 4).forEach(v => { el('line', { x1: X(v), x2: X(v), y1: m.t, y2: H - m.b, class: 'gl' }, svg); const t = el('text', { x: X(v), y: H - 6, 'text-anchor': 'middle' }, svg); t.textContent = (o.fmt || (x => +x.toPrecision(3)))(v); });
  items.forEach((it, i) => {
    const y = m.t + i * rh;
    const t = el('text', { x: m.l - 8, y: y + rh / 2 + 4, 'text-anchor': 'end' }, svg); t.textContent = it.label; t.style.fill = css('--ink-2');
    const r = el('rect', { x: Math.min(X(0), X(it.v)), y: y + 5, height: rh - 10, width: 0, rx: 3, fill: it.color }, svg);
    requestAnimationFrame(() => { r.style.transition = reduce ? '' : `width .9s ${i * 0.05}s cubic-bezier(.3,.1,.2,1)`; r.setAttribute('width', Math.abs(X(it.v) - X(0))); });
    const v = el('text', { x: Math.max(X(0), X(it.v)) + 6, y: y + rh / 2 + 4 }, svg); v.textContent = (o.vfmt || sgn)(it.v); v.style.fill = css('--ink');
  });
  el('line', { x1: X(0), x2: X(0), y1: m.t, y2: H - m.b, stroke: css('--ink-2'), 'stroke-width': 1 }, svg);
}
function scatter(host, pts, o = {}) {
  host = $(host); if (!host || !pts.length) return;
  host.innerHTML = '';
  const W = 560, H = 330, m = { l: 52, r: 18, t: 12, b: 38 };
  const xs = pts.map(p => p.x), ys = pts.map(p => p.y);
  const x0 = Math.min(...xs) / 1.6, x1 = Math.max(...xs) * 1.6, yp = (Math.max(...ys) - Math.min(...ys)) * 0.12 || .05;
  const y0 = Math.min(...ys) - yp, y1 = Math.max(...ys) + yp;
  const X = v => m.l + (W - m.l - m.r) * (Math.log(v) - Math.log(x0)) / (Math.log(x1) - Math.log(x0));
  const Y = v => H - m.b - (H - m.t - m.b) * (v - y0) / (y1 - y0);
  const svg = el('svg', { viewBox: `0 0 ${W} ${H}` }, host);
  logTicks(x0, x1).forEach(v => { el('line', { x1: X(v), x2: X(v), y1: m.t, y2: H - m.b, class: 'gl' }, svg); const t = el('text', { x: X(v), y: H - m.b + 15, 'text-anchor': 'middle' }, svg); t.textContent = v; });
  nice(y0, y1, 5).forEach(v => { el('line', { x1: m.l, x2: W - m.r, y1: Y(v), y2: Y(v), class: 'gl' }, svg); const t = el('text', { x: m.l - 6, y: Y(v) + 3.5, 'text-anchor': 'end' }, svg); t.textContent = v.toFixed(2); });
  const xl = el('text', { x: (W + m.l) / 2, y: H - 4, 'text-anchor': 'middle' }, svg); xl.textContent = o.xlabel || '';
  const yl = el('text', { x: 12, y: H / 2, 'text-anchor': 'middle', transform: `rotate(-90 12 ${H / 2})` }, svg); yl.textContent = o.ylabel || '';
  pts.forEach((p, i) => {
    const c = el('circle', { cx: X(p.x), cy: Y(p.y), r: 0, fill: p.color, stroke: css('--panel'), 'stroke-width': 1.5 }, svg);
    setTimeout(() => { c.style.transition = 'r .5s'; c.setAttribute('r', 7); }, reduce ? 0 : 80 * i);
    /* a label that would run past the right edge goes to the left of its dot (8.6 units per character leaves room for the larger phone labels) */
    const flip = X(p.x) + 10 + p.label.length * 8.6 > W - 2;
    const t = el('text', flip ? { x: X(p.x) - 10, y: Y(p.y) + 4, 'text-anchor': 'end' } : { x: X(p.x) + 10, y: Y(p.y) + 4 }, svg); t.textContent = p.label; t.style.fill = css('--ink-2');
    const tt = el('title', {}, c); tt.textContent = `${p.label}: MaxVio ${f2(p.x)}, val ${f4(p.y)}`;
  });
}

/* ------------------------------------------------------------------ helpers over runs */
function valSeries(n, withSeam = true) {
  const r = RUNS[n]; if (!r) return { name: n, x: [], y: [] };
  let x = r.evals.tokens.slice(), y = r.evals.val.slice();
  if (withSeam && r.seam && r.seam.val && r.seam.val.length) { x.unshift(r.t0); y.unshift(r.seam.val[0]); }
  return { name: n, label: lab(n), color: col(n), x, y };
}
function curveSeries(n, key, ema = 0) {
  const r = RUNS[n]; if (!r) return { name: n, x: [], y: [] };
  let y = r.curve[key].slice();
  if (ema) { let mm = null; y = y.map(v => v == null ? null : (mm = mm == null ? v : ema * mm + (1 - ema) * v)); }
  return { name: n, label: lab(n), color: col(n), x: r.curve.tokens.slice(), y };
}
const tail = (n, key, frac = 0.1) => { const v = RUNS[n].curve[key].filter(x => x != null); return mean(v.slice(-Math.max(1, Math.floor(v.length * frac)))); };

let SEAM, CONV, best, dense50;
function bindDerived() {
  SEAM = ['dense-cont', 'up-copy', 'up-copy-switch', 'up-slice', 'up-slice-noscale', 'up-partition', 'up-drop', 'up-shared'].filter(has);
  CONV = SEAM.filter(n => n !== 'dense-cont');
  best = CONV.length ? CONV.reduce((a, b) => RUNS[a].final_val < RUNS[b].final_val ? a : b) : null;
  dense50 = has('dense') ? RUNS.dense.final_val : null;
}
const ctx = {};          // numbers handed to findings.js templates

/* ------------------------------------------------------------------ KPIs */
function kpis() {
  const k = [];
  if (best && has('dense-cont')) k.push([f4(RUNS[best].final_val), 'val', `${lab(best)} at 100M tokens, against <b>${f4(RUNS['dense-cont'].final_val)}</b> for the dense model trained on the same tokens (${sgn(RUNS[best].final_val - RUNS['dense-cont'].final_val, 3)})`]);
  if (has('up-slice') && dense50) k.push([sgn(RUNS['up-slice'].seam.val[0] - dense50, 4), '', 'loss jump when the dense model became 64 experts by slicing: the conversion is exact']);
  if (has('up-drop') && has('dense-cont')) { const c = RUNS['up-drop'].counts; k.push([(c.total / 1e6).toFixed(0), 'M', `parameters stored, <b>${(c.active / 1e6).toFixed(1)}M</b> used per token: the dense model's compute, 3.4× its weights`]); }
  if (has('bal-none') && has('bal-bias-seq')) k.push([Math.round(tail('bal-none', 'dead')), 'dead', `experts of 768 with no balancing, against <b>${Math.round(tail('bal-bias-seq', 'dead'))}</b> with the bias method (end of training)`]);
  fill('kpis', k.map(([v, u, l]) => `<div class="kpi"><div class="v">${v}<small>${u}</small></div><div class="l">${l}</div></div>`).join(''));
}

/* ------------------------------------------------------------------ hero animation */
function hero() {
  const cv = $('#hero'); if (!cv) return;
  const g = cv.getContext('2d'), W = cv.width, H = cv.height;
  let method = 'slice', t0 = performance.now();
  const rnd = (s => () => (s = (s * 16807) % 2147483647) / 2147483647)(7);
  const parts = {};                        // per method, which slices each of the 64 experts holds
  function build() {
    const P = (k) => { const a = [0, 1, 2, 3, 4, 5, 6, 7]; for (let i = 7; i > 0; i--) { const j = Math.floor(rnd() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; } return a.slice(0, k); };
    parts.copy = Array.from({ length: 8 }, () => [0, 1, 2, 3, 4, 5, 6, 7]);
    parts.slice = Array.from({ length: 64 }, (_, e) => [e % 8]);
    parts.partition = Array.from({ length: 64 }, () => P(1));
    parts.drop = Array.from({ length: 64 }, (_, e) => [e % 8]);
    parts.shared = Array.from({ length: 60 }, () => P(1).map(v => 4 + (v % 4)));
  }
  build();
  const CAP = {
    copy: 'copy · 8 experts, each the whole dense network; every token uses 1 → exactly the dense function',
    slice: 'slice · the 1,024 neurons cut into 8 slices of 128, each cloned 8 times; a token uses one clone of each slice → exact',
    partition: 'partition · every expert a random 128 of the 1,024 neurons; right only on average',
    drop: 'drop-upcycling · slices again, but half of every expert\'s neurons redrawn (hatched): different from the start',
    shared: 'shared · half the neurons always on (left), the other half cut into 60 routed experts; a token uses 4 of them',
  };
  const tokens = [];
  const ease = x => x < 0 ? 0 : x > 1 ? 1 : x * x * (3 - 2 * x);
  function layout() {
    const n = method === 'copy' ? 8 : method === 'shared' ? 60 : 64;
    const cols = method === 'copy' ? 4 : method === 'shared' ? 10 : 8, rows = Math.ceil(n / cols);
    const gx = method === 'shared' ? 300 : 120, gw = W - gx - 40, gy = 230, gh = H - gy - 40;
    const cw = gw / cols, ch = gh / rows;
    return Array.from({ length: n }, (_, e) => ({ x: gx + (e % cols) * cw + 4, y: gy + Math.floor(e / cols) * ch + 4, w: cw - 8, h: ch - 8 }));
  }
  function frame(now) {
    const ink = css('--ink'), muted = css('--muted'), panel = css('--panel'), rule = css('--rule');
    const t = ((now - t0) / 1000) % 11;
    g.clearRect(0, 0, W, H);
    g.fillStyle = panel; g.fillRect(0, 0, W, H);
    // the dense layer
    const dx = 120, dw = W - 160, dy = 60, dh = 60;
    const fs = Math.round(Math.max(30, 11.5 / ((cv.clientWidth || W) / W)));   /* keep canvas labels near 11px on a phone */
    g.font = `500 ${fs}px "IBM Plex Sans", system-ui, sans-serif`; g.fillStyle = muted; g.fillText('dense FFN: 1,024 neurons = 8 slices of 128', dx, dy - 14);
    const split = ease((t - 0.8) / 1.2);
    for (let s = 0; s < 8; s++) {
      const x = dx + s * dw / 8 + split * (s - 3.5) * 6;
      g.fillStyle = SLOTS[s]; g.globalAlpha = 0.95; g.fillRect(x + 1, dy, dw / 8 - 2, dh); g.globalAlpha = 1;
    }
    const L = layout(), P = parts[method], grow = ease((t - 2) / 1.8);
    g.fillStyle = muted; g.font = `500 ${fs}px "IBM Plex Sans", system-ui, sans-serif`;
    g.fillText(method === 'copy' ? '8 experts × 1,024' : method === 'shared' ? 'shared 512   +   60 routed experts × 128' : '64 experts × 128', method === 'shared' ? 300 : 120, 214);
    if (method === 'shared') {     // the shared expert
      const a = grow; g.globalAlpha = a;
      for (let s = 0; s < 4; s++) { g.fillStyle = SLOTS[s]; g.fillRect(40 + s * 58, 236, 54, H - 290); }
      g.fillStyle = muted; g.fillText('shared', 40, H - 22); g.globalAlpha = 1;
    }
    // experts, flying out of the dense layer
    const route = ease((t - 4) / 0.6), lit = new Map();
    tokens.forEach(k => k.pick.forEach(e => lit.set(e, Math.max(lit.get(e) || 0, k.glow))));
    L.forEach((b, e) => {
      const src = P[e][0], sx = dx + src * dw / 8, sy = dy;
      const x = sx + (b.x - sx) * grow, y = sy + (b.y - sy) * grow, w = dw / 8 + (b.w - dw / 8) * grow, h = dh + (b.h - dh) * grow;
      g.globalAlpha = 0.18 + 0.82 * Math.min(1, grow * 2);
      if (P[e].length > 1) { P[e].forEach((s, i) => { g.fillStyle = SLOTS[s]; g.fillRect(x + i * w / P[e].length, y, w / P[e].length + .5, h); }); }
      else {
        const clone = method === 'slice' || method === 'drop' ? Math.floor(e / 8) : 0;
        g.fillStyle = shade(SLOTS[P[e][0]], clone, 8); g.fillRect(x, y, w, h);
      }
      if (method === 'drop' && grow > 0.9) {            // hatched redrawn half
        g.save(); g.beginPath(); g.rect(x + w / 2, y, w / 2, h); g.clip(); g.strokeStyle = panel; g.lineWidth = 2;
        for (let q = -h; q < w; q += 7) { g.beginPath(); g.moveTo(x + w / 2 + q, y + h); g.lineTo(x + w / 2 + q + h, y); g.stroke(); }
        g.restore();
      }
      const l = lit.get(e) || 0;
      if (l > 0) { g.globalAlpha = l; g.strokeStyle = ink; g.lineWidth = 3; g.strokeRect(x - 2, y - 2, w + 4, h + 4); }
      g.globalAlpha = 1;
    });
    // tokens
    if (t > 4.2 && t < 10.4 && Math.random() < 0.09 && tokens.length < 3) {
      const k = method === 'copy' ? 1 : method === 'shared' ? 4 : 8, n = L.length, pick = new Set();
      if (method === 'slice' || method === 'drop') for (let s = 0; s < 8; s++) pick.add(s + 8 * Math.floor(Math.random() * 8));
      while (pick.size < k) pick.add(Math.floor(Math.random() * n));
      tokens.push({ born: now, pick: [...pick], glow: 0 });
    }
    for (let i = tokens.length - 1; i >= 0; i--) {
      const k = tokens[i], a = (now - k.born) / 1500;
      if (a > 1.5 || t < 4) { tokens.splice(i, 1); continue; }
      k.glow = a < 0.6 ? 0 : Math.max(0, 1 - (a - 0.6) / 0.9);
      k.pick.forEach(e => {
        const b = L[e]; const p = ease(a / 0.6);
        const x = 40 + (b.x + b.w / 2 - 40) * p, y = 150 + (b.y + b.h / 2 - 150) * p;
        g.beginPath(); g.arc(x, y, 7, 0, 7); g.fillStyle = css('--accent'); g.globalAlpha = a < 0.6 ? 1 : k.glow; g.fill(); g.globalAlpha = 1;
      });
    }
    if (route > 0) { g.beginPath(); g.arc(40, 150, 10, 0, 7); g.fillStyle = css('--accent'); g.fill(); g.fillStyle = muted; g.fillText('token', 6, 130); }
    $('#hero-step').textContent = t < 0.8 ? 'dense' : t < 2 ? 'split into slices' : t < 4 ? (method === 'copy' ? 'copy' : 'build experts') : 'route: a token picks its experts';
    if (!reduce) requestAnimationFrame(frame);
  }
  $('#hero-cap').textContent = CAP[method];
  document.querySelectorAll('#hero-method button').forEach(b => b.addEventListener('click', () => {
    method = b.dataset.m; t0 = performance.now(); tokens.length = 0;
    document.querySelectorAll('#hero-method button').forEach(x => x.setAttribute('aria-pressed', x === b));
    $('#hero-cap').textContent = CAP[method];
    if (reduce) frame(t0 + 6000);
  }));
  if (reduce) frame(t0 + 6000); else requestAnimationFrame(frame);
}

/* ------------------------------------------------------------------ 01 seam */
function seam() {
  if (!SEAM.length) return;
  fill('seam-lede', T.seam && T.seam(ctx, RUNS));
  // method cards
  const cards = [['up-copy', 'copy', '8 full copies, top-1'], ['up-slice', 'slice', '8 clones × 8 slices, top-8, exact'], ['up-partition', 'partition', 'random 128 of 1,024 neurons'],
    ['up-drop', 'drop', 'slice, half the neurons redrawn'], ['up-shared', 'shared', 'shared 512 + 60 routed, top-4'], ['up-copy-switch', 'Switch gate', 'copy, un-normalised top-1'],
    ['up-slice-noscale', 'no scale factor', 'slice without the ×8'], ['moe-scratch', 'from scratch', 'same MoE, random start']].filter(c => has(c[0]));
  fill('methods', cards.map(([n, t, d]) => `<button class="method" data-n="${n}" aria-pressed="false"><span class="t"><span class="sw" style="background:${col(n)}"></span>${t}</span><span class="d">${d}</span>
    <span class="v">${f4(RUNS[n].final_val)} <span class="${RUNS[n].final_val < (ctx.contVal || 0) ? 'neg' : 'pos'}">${has('dense-cont') ? sgn(RUNS[n].final_val - RUNS['dense-cont'].final_val, 3) : ''}</span></span></button>`).join(''));
  const extra = ['moe-scratch', 'dense-wide', 'dense-full'].filter(has);
  const ser = [Object.assign(valSeries('dense', false), { width: 2.6, label: 'dense (0 → 50M)' }), ...SEAM.map(n => valSeries(n)), ...extra.map(n => Object.assign(valSeries(n), { dash: '5 4' }))];
  let zoom = true;
  const lo = Math.min(...SEAM.concat(extra).map(n => Math.min(...RUNS[n].evals.val)));
  const ch = lineChart('#clock-chart', ser, { w: 1080, h: 380, ylabel: 'validation loss', xmin: 50e6, xmax: 100e6, ymin: lo - 0.03, ymax: lo + 0.62, bands: [[85e6, 100e6, 'LR decay']], hlines: [{ y: dense50, label: 'dense at 50M' }] });
  legend('#clock-legend', ch, ser);
  document.querySelectorAll('#clock-range button').forEach(b => b.addEventListener('click', () => {
    zoom = b.dataset.r === 'zoom';
    document.querySelectorAll('#clock-range button').forEach(x => x.setAttribute('aria-pressed', x === b));
    Object.assign(ch.o, zoom ? { xmin: 50e6, ymin: lo - 0.03, ymax: lo + 0.62 } : { xmin: 0, ymin: null, ymax: 7.5 });
    ch.draw(0);
  }));
  $('#clock-play').addEventListener('click', () => ch.draw(0));
  document.querySelectorAll('#methods .method').forEach(b => b.addEventListener('click', () => {
    const n = b.dataset.n, on = b.getAttribute('aria-pressed') === 'true';
    document.querySelectorAll('#methods .method').forEach(x => x.setAttribute('aria-pressed', 'false'));
    ch.hidden.clear();
    if (!on) { ser.forEach(s => { if (![n, 'dense', 'dense-cont'].includes(s.name)) ch.hidden.add(s.name); }); b.setAttribute('aria-pressed', 'true'); }
    legend('#clock-legend', ch, ser); ch.draw(0);
  }));
  // seam zoom
  const sz = SEAM.filter(n => n !== 'dense-cont').map(n => { const s = RUNS[n].seam; return { name: n, label: lab(n), color: col(n), x: s.step.map(v => Math.max(v, 0.5)), y: s.val, dots: true }; });
  lineChart('#seam-chart', sz, { w: 560, h: 300, xlog: true, xfmt: v => v < 1 ? '0' : String(v), xfmtTip: v => (v < 1 ? 0 : v) + ' steps', xlabel: 'steps after the conversion', hlines: [{ y: dense50, label: 'dense' }], yclip: 2.2 });
  barsH('#jump-chart', CONV.map(n => ({ label: lab(n), v: RUNS[n].seam.val[0] - dense50, color: col(n) })), { l: 160 });
  const rg = ['up-copy', 'up-copy-switch', 'up-slice', 'up-drop'].filter(has).map(n => curveSeries(n, 'rgnorm', 0.95));
  lineChart('#rg-chart', rg, { w: 560, h: 280, ylog: true, tfmt: v => (+v).toExponential(2), yfmt: v => v.toExponential(0) });
  const fs = ['up-copy', 'up-slice', 'up-drop', 'up-copy-switch', 'up-slice-noscale'].filter(has).map(n => {
    const e = RUNS[n].evals; return { name: n, label: lab(n), color: col(n), x: e.tokens, y: e.family_sim.map(f => f ? mean(f.filter(v => v != null)) : null), dots: true };
  });
  lineChart('#fam-chart', fs, { w: 560, h: 280, ymin: 0, ymax: 1.02 });
  // table
  const rows = SEAM.concat(extra).map(n => { const r = RUNS[n], s = r.seam && r.seam.val.length ? r.seam.val[0] : null;
    return `<tr><td><span class="sw" style="background:${col(n)}"></span>${lab(n)}</td><td>${s == null ? '—' : f4(s)}</td><td>${s == null ? '—' : sgn(s - dense50)}</td>
    <td><b>${f4(r.final_val)}</b></td><td class="${r.final_val - ctx.contVal < 0 ? 'neg' : 'pos'}">${n === 'dense-cont' ? '—' : sgn(r.final_val - ctx.contVal)}</td>
    <td>${(r.counts.total / 1e6).toFixed(1)}M</td><td>${(r.counts.active / 1e6).toFixed(1)}M</td><td>${Math.round(r.tok_per_s).toLocaleString()}</td><td>$${r.cost_usd.toFixed(2)}</td></tr>`; }).join('');
  fill('seam-table', `<table><thead><tr><th>arm</th><th>val at the seam</th><th>jump</th><th>val @ 100M</th><th>vs dense-cont</th><th>total</th><th>active</th><th>tok/s</th><th>cost</th></tr></thead><tbody>${rows}</tbody></table>`);
}

/* ------------------------------------------------------------------ heatmap player */
const CMAP = ['#14121a', '#3b3550', '#f4f2f8', '#f0a6c4', '#e87ba4', '#9c1f5a'].map(h => [parseInt(h.slice(1, 3), 16), parseInt(h.slice(3, 5), 16), parseInt(h.slice(5, 7), 16)]);
function cmap(v) {           // v = log2(share) in [-6, 4]; dead handled by caller
  const x = Math.min(1, Math.max(0, (v + 6) / 10)) * (CMAP.length - 1), i = Math.min(CMAP.length - 2, Math.floor(x)), f = x - i;
  return CMAP[i].map((c, j) => Math.round(c + (CMAP[i + 1][j] - c) * f));
}
function player(opts) {
  const { names, segHost, scrub, playBtn, draw } = opts;
  const avail = names.filter(n => FR[n]);
  if (!avail.length) return;
  let cur = avail[0], i = 0, timer = null;
  fill(segHost.slice(1), avail.map((n, j) => `<button data-n="${n}" aria-pressed="${j === 0}">${lab(n)}</button>`).join(''));
  const sc = $(scrub);
  function show() { sc.max = FR[cur].tokens.length - 1; sc.value = i; draw(cur, i); }
  function stop() { clearInterval(timer); timer = null; $(playBtn).dataset.on = 0; }
  $(playBtn).addEventListener('click', () => {
    if (timer) return stop();
    $(playBtn).dataset.on = 1;
    if (i >= FR[cur].tokens.length - 1) i = 0;
    timer = setInterval(() => { i++; show(); if (i >= FR[cur].tokens.length - 1) stop(); }, reduce ? 0 : 140);
  });
  sc.addEventListener('input', () => { stop(); i = +sc.value; show(); });
  document.querySelectorAll(segHost + ' button').forEach(b => b.addEventListener('click', () => {
    cur = b.dataset.n; i = Math.min(i, FR[cur].tokens.length - 1);
    document.querySelectorAll(segHost + ' button').forEach(x => x.setAttribute('aria-pressed', x === b)); show();
  }));
  i = 0; show();
  const io = new IntersectionObserver(es => es.forEach(e => { if (e.isIntersecting && !timer && i === 0 && !reduce) $(playBtn).click(); }), { threshold: 0.5 });
  io.observe($(scrub));
  return { redraw: show };
}

/* ------------------------------------------------------------------ 02 balance */
function balance() {
  const B = Object.keys(RUNS).filter(n => n.startsWith('bal-') && n !== 'bal-dense');
  if (!B.length) return;
  fill('bal-lede', T.balance && T.balance(ctx, RUNS));
  const cv = $('#heat'), g = cv.getContext('2d');
  player({ names: ['bal-none', 'bal-none-sigmoid', 'bal-aux', 'bal-aux-1e-3', 'bal-bias', 'bal-bias-seq', 'bal-bias-fast', 'bal-cf1'], segHost: '#heat-run', scrub: '#heat-scrub', playBtn: '#heat-play',
    draw(n, i) {
      const S = FR[n].share[i], L = S.length, E = S[0].length, cw = cv.width / E, chh = cv.height / L;
      const img = g.createImageData(cv.width, cv.height);
      for (let l = 0; l < L; l++) for (let e = 0; e < E; e++) {
        const v = S[l][e], c = v <= 0 ? [5, 4, 10] : cmap(Math.log2(v));
        for (let y = Math.floor(l * chh) + 1; y < Math.floor((l + 1) * chh); y++) for (let x = Math.floor(e * cw) + 1; x < Math.floor((e + 1) * cw); x++) {
          const p = (y * cv.width + x) * 4; img.data[p] = c[0]; img.data[p + 1] = c[1]; img.data[p + 2] = c[2]; img.data[p + 3] = 255; }
      }
      g.putImageData(img, 0, 0);
      const F = FR[n];
      fill('heat-meta', `<span>${lab(n)}</span><span>tokens <b>${Mt(F.tokens[i])}</b></span><span>loss <b>${f2(F.loss[i])}</b></span><span>MaxVio <b>${f2(F.maxvio[i])}</b></span><span>dead <b>${F.dead[i]}</b> / ${L * E}</span>`);
    } });
  const pts = ['bal-none', 'bal-aux-1e-3', 'bal-aux', 'bal-aux-1e-1', 'bal-bias', 'bal-bias-seq', 'bal-bias-fast', 'bal-bias-softmax', 'bal-zloss', 'bal-bf16-router', 'bal-init-big'].filter(has)
    .map(n => ({ x: Math.max(0.02, tail(n, 'maxvio')), y: RUNS[n].final_val, label: lab(n), color: col(n) }));
  scatter('#trade-chart', pts, { xlabel: 'MaxVio (log)', ylabel: 'validation loss at 30M' });
  const ds = ['bal-none', 'bal-none-sigmoid', 'bal-aux', 'bal-bias', 'bal-bias-seq', 'bal-bias-fast'].filter(has).map(n => curveSeries(n, 'dead', 0.8));
  const dc = lineChart('#dead-chart', ds, { w: 560, h: 280, ymin: 0, tfmt: v => Math.round(v) });
  legend('#dead-legend', dc, ds);
  const sc = ANA.scope || null;
  if (sc) lineChart('#scope-chart', Object.keys(sc).map((n, i) => ({ name: n, label: lab(n), color: col(n), x: sc[n].map((_, j) => j + 1), y: sc[n], dots: true })),
    { w: 560, h: 280, xfmt: v => 'L' + v, xfmtTip: v => 'layer ' + v, ymin: null });
  const cap = ['bal-aux', 'bal-cf125', 'bal-cf1'].filter(has).map(n => curveSeries(n, 'dropped', 0.9));
  lineChart('#cap-chart', cap, { w: 560, h: 280, ymin: 0, yfmt: v => (v * 100).toFixed(0) + '%', tfmt: v => (v * 100).toFixed(1) + '%' });
  const rows = B.concat(has('bal-dense') ? ['bal-dense'] : []).sort((a, b) => RUNS[a].final_val - RUNS[b].final_val).map(n => {
    const r = RUNS[n], moe = n !== 'bal-dense';
    return `<tr><td><span class="sw" style="background:${col(n)}"></span>${n === 'bal-dense' ? 'dense (reference)' : lab(n)}</td><td><b>${f4(r.final_val)}</b></td><td>${moe ? f2(tail(n, 'maxvio')) : '—'}</td><td>${moe ? Math.round(tail(n, 'dead')) : '—'}</td>
    <td>${moe ? f2(tail(n, 'entropy')) : '—'}</td><td>${moe ? (tail(n, 'dropped') * 100).toFixed(1) + '%' : '—'}</td><td>${moe ? f2(tail(n, 'z')) : '—'}</td></tr>`; }).join('');
  fill('bal-table', `<table><thead><tr><th>run (30M tokens)</th><th>val</th><th>MaxVio</th><th>dead</th><th>router entropy</th><th>dropped</th><th>z</th></tr></thead><tbody>${rows}</tbody></table>`);
}

/* ------------------------------------------------------------------ 03 grow */
function grow() {
  const G = Object.keys(RUNS).filter(n => n.startsWith('grow-'));
  if (!G.length) return;
  fill('grow-lede', T.grow && T.grow(ctx, RUNS));
  const host = $('#fam-bars');
  player({ names: ['grow-clone', 'grow-clone-prob', 'grow-drop', 'grow-clone-nobal', 'grow-clone-prob-nobal', 'grow-clone-k32'], segHost: '#fam-run', scrub: '#fam-scrub', playBtn: '#fam-play',
    draw(n, i) {
      const S = FR[n].share[i], E = S[0].length, m = S[0].map((_, e) => mean(S.map(r => r[e])));
      const W = 1080, H = 250, mb = 26, max = Math.max(4, ...m);
      host.innerHTML = '';
      const svg = el('svg', { viewBox: `0 0 ${W} ${H}` }, host), bw = (W - 20) / E;
      m.forEach((v, e) => { const h = (H - mb - 10) * Math.min(v, max) / max;
        el('rect', { x: 10 + e * bw + 1, y: H - mb - h, width: bw - 2, height: Math.max(h, v === 0 ? 0 : 1), rx: 2, fill: shade(SLOTS[Math.floor(e / 4) % 8], e % 4, 4), opacity: Math.floor(e / 4) >= 8 ? 0.75 : 1 }, svg);
        if (v === 0) { const t = el('text', { x: 10 + e * bw + bw / 2, y: H - mb - 4, 'text-anchor': 'middle' }, svg); t.textContent = '×'; t.style.fill = css('--bad'); } });
      const y1 = H - mb - (H - mb - 10) / max; el('line', { x1: 10, x2: W - 10, y1, y2: y1, stroke: css('--ink-2'), 'stroke-dasharray': '3 4' }, svg);
      for (let f = 0; f < 16; f++) { const t = el('text', { x: 10 + (f * 4 + 2) * bw, y: H - 8, 'text-anchor': 'middle' }, svg); t.textContent = 'F' + f; }
      const F = FR[n];
      fill('fam-meta', `<span>${lab(n)}</span><span>tokens <b>${Mt(F.tokens[i])}</b></span><span>loss <b>${f2(F.loss[i])}</b></span><span>dead <b>${F.dead[i]}</b> / 768</span><span>MaxVio <b>${f2(F.maxvio[i])}</b></span>`);
    } });
  const ser = ['stageA-cont'].concat(G).filter(has).map(n => valSeries(n)).concat(['up-slice', 'up-drop'].filter(has).map(n => Object.assign(valSeries(n), { dash: '5 4', label: lab(n) + ' (direct)' })));
  if (has('stageA')) ser.unshift(Object.assign(valSeries('stageA'), { width: 2.6, label: 'stage A (16 experts)' }));
  const lo = Math.min(...ser.map(s => Math.min(...s.y.filter(v => v != null))));
  const gc = lineChart('#grow-chart', ser, { w: 560, h: 320, xmin: 50e6, xmax: 100e6, ymin: lo - 0.02, ymax: lo + 0.5 });
  legend('#grow-legend', gc, ser);
  lineChart('#grow-div', G.filter(has).map(n => { const e = RUNS[n].evals; return { name: n, label: n, color: col(n), x: e.tokens, y: e.family_sim.map(f => f ? mean(f.filter(v => v != null)) : null), dots: true }; }),
    { w: 560, h: 320, ymin: 0, ymax: 1.02 });
  const ref = has('stageA-cont') ? RUNS['stageA-cont'].final_val : null, sa = has('stageA') ? RUNS.stageA.final_val : null;
  const rows = ['stageA-cont'].concat(G).filter(has).map(n => { const r = RUNS[n], s = r.seam.val[0];
    return `<tr><td><span class="sw" style="background:${col(n)}"></span>${n}</td><td>${f4(s)}</td><td>${sgn(s - sa)}</td><td><b>${f4(r.final_val)}</b></td><td class="${r.final_val - ref < 0 ? 'neg' : 'pos'}">${n === 'stageA-cont' ? '—' : sgn(r.final_val - ref)}</td><td>${Math.round(mean(r.curve.dead.slice(-20)))}</td></tr>`; }).join('');
  fill('grow-table', `<table><thead><tr><th>run (75M → 100M)</th><th>val at growth</th><th>jump</th><th>val @ 100M</th><th>vs stage A continued</th><th>dead at end</th></tr></thead><tbody>${rows}</tbody></table>`);
}

/* ------------------------------------------------------------------ 04 inside */
function inside() {
  const key = Object.keys(ANA).find(k => k === 'model_' + (best || 'up-drop')) || Object.keys(ANA).find(k => k.startsWith('model_up'));
  if (!key) return;
  const A = ANA[key], scr = ANA['model_moe-scratch'];
  fill('inside-lede', T.inside && T.inside(ctx, ANA, A));
  // token explorer
  const toks = A.example_text || [], cv = $('#tokgrid'), g = cv.getContext('2d');
  const fam = A.family || [];
  fill('tokens', toks.map((t, i) => `<span data-i="${i}">${t.replace(/&/g, '&amp;').replace(/</g, '&lt;')}</span>`).join(''));
  function showTok(i) {
    const L = A.L, E = A.E, cw = cv.width / E, ch = cv.height / L;
    g.fillStyle = css('--heat-lo'); g.fillRect(0, 0, cv.width, cv.height);
    for (let l = 0; l < L; l++) for (let e = 0; e < E; e++) { g.fillStyle = 'rgba(255,255,255,0.05)'; g.fillRect(e * cw + 1, l * ch + 1, cw - 2, ch - 2); }
    for (let l = 0; l < L; l++) A.example_idx[l][i].forEach((e, j) => {
      const w = A.example_w[l][i][j], f = fam[l] ? fam[l][e] : -1;
      g.globalAlpha = 0.35 + 0.65 * Math.min(1, w * (A.k || 8) / 8 * 1.2);
      g.fillStyle = f >= 0 ? shade(SLOTS[f % 8], Math.floor(e / 8), 8) : css('--accent'); g.fillRect(e * cw + 1, l * ch + 1, cw - 2, ch - 2); g.globalAlpha = 1;
    });
    fill('tok-title', `“${toks[i].replace(/</g, '&lt;')}” → its ${A.k} experts in each layer`);
    document.querySelectorAll('#tokens span').forEach(s => s.classList.toggle('on', +s.dataset.i === i));
  }
  document.querySelectorAll('#tokens span').forEach(s => { s.addEventListener('mouseenter', () => showTok(+s.dataset.i)); s.addEventListener('click', () => showTok(+s.dataset.i)); });
  if (toks.length) showTok(Math.min(5, toks.length - 1));
  const L = A.L, layers = Array.from({ length: L }, (_, i) => i + 1);
  const mi = [{ name: 'class', label: 'token class', color: '#e87ba4', x: layers, y: A.mi_class, dots: true }, { name: 'topic', label: 'document topic', color: '#2a78d6', x: layers, y: A.mi_topic, dots: true },
    { name: 'shuf', label: 'token class, shuffled', color: '#8b86a0', x: layers, y: A.mi_class_shuffled, dash: '3 4' }];
  if (scr) mi.push({ name: 'sclass', label: 'token class (MoE from scratch)', color: '#e34948', x: layers, y: scr.mi_class, dash: '5 3' });
  lineChart('#mi-chart', mi, { w: 560, h: 280, xfmt: v => 'L' + v, xfmtTip: v => 'layer ' + v, ymin: 0, ymax: null });
  const p = A.prune, px = p.fracs.map(f => f * 100);
  lineChart('#prune-chart', [['frequency', '#2a78d6'], ['reap', '#e87ba4'], ['random', '#8b86a0']].map(([c, cc]) => ({ name: c, label: c, color: cc, x: px.map(v => Math.max(v, 0.0001)), y: p[c].map(v => v - A.base_loss), dots: true })),
    { w: 560, h: 280, xfmt: v => v.toFixed(0) + '%', xfmtTip: v => v.toFixed(1) + '% removed', xmin: 0, tfmt: v => sgn(v, 3) });
  const W = ANA['wins_' + key.slice(6)];
  if (W) barsH('#wins-chart', Object.entries(W.by_class).map(([k, v]) => ({ label: k, v: v[0], color: v[0] < 0 ? '#e87ba4' : '#8b86a0' })), { l: 120, vfmt: v => sgn(v, 3) });
  const S = ANA.settle;
  if (S) lineChart('#settle-chart', Object.entries(S).map(([n, d]) => { const t = d.tokens, t0 = t[0], t1 = t[t.length - 1]; return { name: n, label: n, color: col(n), x: t.map(v => Math.max(0.3, 100 * (v - t0) / Math.max(1, t1 - t0))), y: d.settled, dots: true }; }),
    { w: 560, h: 280, xlog: true, xmin: 0.3, xmax: 100, xfmt: v => v + '%', xfmtTip: v => v.toFixed(1) + '% of the run', ymin: -0.05, ymax: 1.02, hlines: [{ y: 0.6, label: 'OLMoE: 60% after 1%' }] });
}

/* ------------------------------------------------------------------ 05 place */
function place() {
  const key = Object.keys(ANA).find(k => k.startsWith('ep_'));
  if (!key) return;
  const P = ANA[key], cv = $('#ep'), g = cv.getContext('2d'), W = cv.width, H = cv.height;
  fill('place-lede', T.place && T.place(ctx, P));
  let mode = 'contiguous';
  const dots = [];
  const gx = i => 60 + i * (W - 120) / 8, gw = (W - 120) / 8 - 16, gy = 70, gh = 170;
  function tick() {
    const d = P[mode], layer = 6, load = d.gpu_load[layer], mx = Math.max(...load), mean_ = mean(load);
    g.clearRect(0, 0, W, H);
    for (let i = 0; i < 8; i++) {
      g.fillStyle = css('--rule-2'); g.fillRect(gx(i), gy, gw, gh);
      g.fillStyle = css('--muted'); g.font = '500 24px "IBM Plex Sans", system-ui, sans-serif'; g.fillText('GPU ' + i, gx(i) + 8, gy - 12);
      for (let e = 0; e < 8; e++) { g.fillStyle = shade(SLOTS[i], e, 8); g.fillRect(gx(i) + 8 + (e % 4) * (gw - 16) / 4, gy + 14 + Math.floor(e / 4) * 36, (gw - 16) / 4 - 4, 30); }
      const bh = 120 * load[i] / mx;
      g.fillStyle = load[i] > mean_ * 1.15 ? css('--bad') : css('--accent'); g.fillRect(gx(i) + 10, H - 30 - bh, gw - 20, bh);
      g.fillStyle = css('--ink-2'); g.fillText((load[i] / mean_).toFixed(2) + '×', gx(i) + 10, H - 36 - bh);
    }
    g.strokeStyle = css('--ink-2'); g.setLineDash([4, 5]); g.beginPath(); const ym = H - 30 - 120 * mean_ / mx; g.moveTo(40, ym); g.lineTo(W - 40, ym); g.stroke(); g.setLineDash([]);
    if (!reduce && dots.length < 60 && Math.random() < 0.6) {
      const home = Math.floor(Math.random() * 8), exp = Math.floor(Math.random() * 64);
      const tgt = mode === 'contiguous' ? Math.floor(exp / 8) : (P.place_balanced ? P.place_balanced[layer][exp] : Math.floor(Math.random() * 8));
      dots.push({ home, tgt, t: 0 });
    }
    for (let i = dots.length - 1; i >= 0; i--) {
      const q = dots[i]; q.t += 0.018; if (q.t > 2) { dots.splice(i, 1); continue; }
      const a = q.t < 1 ? q.t : 2 - q.t, x0 = gx(q.home) + gw / 2, x1 = gx(q.tgt) + gw / 2;
      const x = x0 + (x1 - x0) * a, y = gy + gh - 20 - Math.sin(Math.PI * a) * 60;
      g.beginPath(); g.arc(x, y, 5, 0, 7); g.fillStyle = q.home === q.tgt ? css('--good') : SLOTS[q.tgt]; g.fill();
    }
    fill('ep-meta', `<span>${mode === 'contiguous' ? 'experts 0–7 on GPU 0, 8–15 on GPU 1, …' : 'experts placed heaviest-first on the lightest GPU'}</span><span>tokens per GPU, layer 7: MaxVio <b>${f2((mx - mean_) / mean_)}</b></span><span>mean over layers <b>${f2(mean(d.maxvio))}</b></span><span>stay home <b>${(100 * mean(d.stay_home)).toFixed(1)}%</b></span>`);
    if (!reduce) requestAnimationFrame(tick);
  }
  document.querySelectorAll('#ep-place button').forEach(b => b.addEventListener('click', () => { mode = b.dataset.p; document.querySelectorAll('#ep-place button').forEach(x => x.setAttribute('aria-pressed', x === b)); if (reduce) tick(); }));
  tick();
}

/* ------------------------------------------------------------------ 06 claims + cost */
function claims() {
  if (T.claims) {
    const rows = T.claims(ctx, RUNS, ANA).map(([sec, claim, got, s]) => `<tr><td class="mono">${sec}</td><td style="white-space:normal; text-align:left; max-width:340px">${claim}</td><td style="white-space:normal; text-align:left">${got}</td><td><span class="pill ${s}">${{ ok: 'holds', warn: 'depends', no: 'did not hold' }[s]}</span></td></tr>`).join('');
    fill('claims-table', `<table><thead><tr><th>source</th><th style="text-align:left">the literature says</th><th style="text-align:left">what I measured</th><th></th></tr></thead><tbody>${rows}</tbody></table>`);
  }
  const b = Object.values(D.bench)[0];
  if (b) {
    fill('bench-sub', `${b.gpu}, torch ${b.torch}, batch 32 × 1,024. Bars: tokens per second (training step).`);
    barsH('#bench-chart', Object.entries(b.configs).filter(([, v]) => !v.oom).map(([k, v]) => ({ label: k.replace('moe ', ''), v: v.tok_per_s, color: k.startsWith('dense') ? '#57606a' : '#e87ba4' })),
      { l: 230, vfmt: v => Math.round(v / 1000) + 'k', fmt: v => Math.round(v / 1000) + 'k' });
  }
  const all = Object.entries(RUNS).sort((a, b) => b[1].cost_usd - a[1].cost_usd);
  const tot = all.reduce((s, [, r]) => s + r.cost_usd, 0), hrs = all.reduce((s, [, r]) => s + r.wall_s, 0) / 3600;
  fill('cost', `<div class="kpi" style="padding:0 0 10px"><div class="v">$${tot.toFixed(2)}<small>for ${all.length} runs</small></div><div class="l">${hrs.toFixed(1)} GPU-hours. The most expensive: ${all.slice(0, 3).map(([n, r]) => `${n} ($${r.cost_usd.toFixed(2)})`).join(', ')}.</div></div>`);
}

/* ------------------------------------------------------------------ 07 technique guide (docs/learn.js) */
function guide() {
  const L = window.MOELAB_LEARN; const host = $('#guide-list'); if (!L || !host) return;
  const C = { ink: 'var(--ink-2)', rule: 'var(--rule)', acc: 'var(--accent)', vio: 'var(--violet)', mut: 'var(--muted)', good: 'var(--good)', pan: 'var(--panel)' };
  const an = (attr, vals, dur, delay = 0) => reduce ? '' : `<animate attributeName="${attr}" values="${vals}" dur="${dur}s" begin="${delay}s" repeatCount="indefinite"/>`;
  const dot = (path, dur, delay, col = C.acc, r = 3.2) => reduce ? '' : `<circle r="${r}" fill="${col}"><animateMotion path="${path}" dur="${dur}s" begin="-${delay}s" repeatCount="indefinite"/></circle>`;
  const tx = (x, y, s, a = 'middle', e = '') => `<text x="${x}" y="${y}" text-anchor="${a}" ${e}>${s}</text>`;
  const rc = (x, y, w, h, o = {}) => `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${o.r == null ? 3 : o.r}" fill="${o.f || 'none'}" stroke="${o.s || C.rule}" stroke-width="${o.sw || 1}" ${o.d ? `stroke-dasharray="${o.d}"` : ''} ${o.op != null ? `opacity="${o.op}"` : ''}>${o.a || ''}</rect>`;
  const ln = (d, o = {}) => `<path d="${d}" fill="none" stroke="${o.s || C.rule}" stroke-width="${o.sw || 1}" ${o.d ? `stroke-dasharray="${o.d}"` : ''} ${o.op != null ? `opacity="${o.op}"` : ''}>${o.a || ''}</path>`;
  const svg = (label, inner) => `<svg viewBox="0 0 320 160" role="img" aria-label="${label}">${inner}</svg>`;
  const bars = (vals, o = {}) => { // vertical bars, grow from `from`
    const n = vals.length, w = o.w || 34, gap = 14, x0 = o.x0 != null ? o.x0 : (320 - (n * w + (n - 1) * gap)) / 2, base = o.base || 128, H = o.H || 90, mx = o.max || Math.max(...vals);
    return vals.map((v, i) => { const h = v / mx * H, f = o.from ? o.from[i] / mx * H : 0, x = x0 + i * (w + gap);
      return rc(x, base - h, w, h, { f: o.col || C.acc, s: 'none', r: 2, op: o.op || .85, a: reduce ? '' : `<animate attributeName="height" values="${f};${h};${h};${f}" dur="${o.dur || 5}s" repeatCount="indefinite"/><animate attributeName="y" values="${base - f};${base - h};${base - h};${base - f}" dur="${o.dur || 5}s" repeatCount="indefinite"/>` }) + (o.lab ? tx(x + w / 2, base + 13, o.lab[i]) : ''); }).join('') + ln(`M${x0 - 8} ${base}H${x0 + n * (w + gap) - gap + 8}`);
  };
  const tokY = [34, 80, 126];
  const V = {
    moe() {
      const picks = [[0, 1], [1, 4], [3, 5]], ey = i => 14 + i * 24;
      let s = rc(118, 62, 44, 36, { s: C.vio, f: C.pan }) + tx(140, 84, 'router');
      for (let i = 0; i < 6; i++) { const on = picks.some(p => p.includes(i)); s += rc(244, ey(i), 56, 18, { s: on ? C.acc : C.rule, f: on ? 'color-mix(in srgb,var(--accent) 14%,transparent)' : 'none' }) + tx(272, ey(i) + 12.5, 'E' + i); }
      picks.forEach((p, t) => { s += rc(14, tokY[t] - 9, 34, 18, { f: C.pan, s: C.ink }) + tx(31, tokY[t] + 3.5, 'tok ' + (t + 1)) + ln(`M48 ${tokY[t]}L118 80`);
        p.forEach((e, j) => { const d = `M48 ${tokY[t]}L118 80L244 ${ey(e) + 9}`; s += ln(`M162 80L244 ${ey(e) + 9}`, { s: C.acc, op: .45 }) + dot(d, 3.2, t * .9 + j * .15); }); });
      return svg('Three tokens pass through a router, and each is sent to two of six experts', s);
    },
    score() {
      const a = [.64, .24, .09, .03], b = [.88, .73, .5, .27];
      return svg('Softmax scores sum to one; sigmoid scores are independent', bars(a, { x0: 20, w: 20, max: 1, H: 90, col: C.vio, lab: ['0','1','2','3'], dur: 5 }) + bars(b, { x0: 190, w: 20, max: 1, H: 90, col: C.acc, lab: ['0','1','2','3'], dur: 5 }) + tx(80, 20, 'softmax (sum = 1)', 'middle') + tx(250, 20, 'sigmoid (independent)', 'middle'));
    },
    bias() {
      const to = [25, 25, 25, 25], from = [40, 30, 20, 10];
      return svg('Expert loads move toward the mean as the bias is updated after each step', bars(to, { from, max: 40, H: 92, lab: ['E0','E1','E2','E3'], dur: 6 }) + ln('M50 70H270', { d: '4 3', s: C.ink }) + tx(272, 73, 'mean', 'start') + tx(160, 157, 'load per expert, step by step', 'middle', 'opacity=".8"'));
    },
    quantile() {
      return svg('A quantile balancer equalises expert loads from 4,1,1 toward 2,2,2 tokens', bars([2, 2, 2], { from: [4, 1, 1], max: 4.5, H: 92, w: 42, lab: ['E0','E1','E2'], dur: 6 }) + ln('M72 87H250', { d: '4 3', s: C.ink }) + tx(252, 90, 'target', 'start') + tx(160, 157, 'tokens per expert: 4,1,1 → 2,2,2 (example)', 'middle'));
    },
    slice() {
      let s = '';
      for (let i = 0; i < 4; i++) s += rc(20, 20 + i * 32, 56, 26, { f: ['#2a78d6','#eb6834','#1baf7a','#eda100'][i], s: 'none', op: .8 }) + rc(244, 20 + i * 32, 56, 26, { s: C.ink, f: C.pan }) + ln(`M76 ${33 + i * 32}H244`, { s: C.rule, d: '3 3' }) + tx(272, 37 + i * 32, 'expert');
      for (let i = 0; i < 4; i++) s += reduce ? rc(246, 22 + i * 32, 52, 22, { f: ['#2a78d6','#eb6834','#1baf7a','#eda100'][i], s: 'none', op: .8 }) : `<rect x="20" y="${20 + i * 32}" width="56" height="26" rx="3" fill="${['#2a78d6','#eb6834','#1baf7a','#eda100'][i]}" opacity=".8"><animateTransform attributeName="transform" type="translate" values="0 0;226 0;226 0;0 0" keyTimes="0;.4;.8;1" dur="6s" begin="${i * .3}s" repeatCount="indefinite"/></rect>`;
      return svg('A dense FFN is cut into slices and each slice becomes one expert', s + tx(48, 154, 'dense FFN', 'middle') + tx(272, 154, 'experts', 'middle'));
    },
    window() {
      const bs = ['A', 'B', 'A', 'B', 'A', 'B', 'A', 'B']; let s = '';
      bs.forEach((b, i) => s += rc(16 + i * 36, 60, 30, 36, { f: b === 'A' ? 'color-mix(in srgb,var(--violet) 35%,transparent)' : 'color-mix(in srgb,var(--accent) 35%,transparent)', s: 'none' }) + tx(31 + i * 36, 82, b));
      s += reduce ? rc(16, 52, 138, 52, { s: C.ink, sw: 1.5 }) : `<rect x="16" y="52" width="138" height="52" rx="4" fill="none" stroke="${C.ink}" stroke-width="1.5"><animate attributeName="x" values="16;16;144;144;16" dur="7s" repeatCount="indefinite"/></rect>`;
      return svg('A window slides over micro-batches; load fractions are counted over the whole window', s + tx(160, 30, 'micro-batches of two domains (A = code, B = prose)', 'middle') + tx(160, 130, 'f counted over the last W steps; P from the current batch', 'middle'));
    },
    group() {
      let s = rc(14, 66, 40, 28, { f: C.pan, s: C.ink }) + tx(34, 83, 'token');
      const sc = ['.9', '.1', '.2', '.1', '.8', '.7', '.6', '.1'];
      for (let g = 0; g < 2; g++) {
        s += `<g>${rc(86 + g * 116, 20, 110, 120, { s: C.mut, d: '3 3', r: 6 })}${tx(141 + g * 116, 15, 'group ' + g, 'middle')}`;
        for (let i = 0; i < 4; i++) { const k = g * 4 + i, x = 94 + g * 116 + (i % 2) * 50, y = 34 + Math.floor(i / 2) * 50; s += rc(x, y, 44, 40, { f: C.pan, s: C.ink }) + tx(x + 22, y + 24, sc[k]); }
        s += (g === 0 ? an('opacity', '1;1;.22;.22;1', 7) : '') + '</g>';
      }
      // rings: expert 0 (picked unrestricted), expert 6 (picked after masking)
      s += rc(92, 32, 48, 44, { s: C.acc, sw: 2, d: '4 3', r: 5, op: reduce ? 0 : 1, a: an('opacity', '1;1;0;0;1', 7) });
      s += rc(208, 82, 48, 44, { s: C.acc, sw: 2, r: 5, op: reduce ? 1 : 0, a: an('opacity', '0;0;1;1;0', 7) });
      return svg('A token keeps only the best group of experts; the best expert in the masked group is no longer eligible', s);
    },
    hash() {
      const rows = [[5, '5, 6'], [6, '6, 7'], [7, '7, 0']]; let s = rc(10, 36, 120, 88, { f: C.pan, s: C.ink }) + tx(70, 28, 'table[token id]') ;
      rows.forEach((r, i) => { const y = 44 + i * 26; s += rc(14, y, 112, 22, { f: 'color-mix(in srgb,var(--accent) 22%,transparent)', s: 'none', op: reduce && i ? 0 : 1, a: an('opacity', i === 0 ? '1;0;0;1' : i === 1 ? '0;1;0;0' : '0;0;1;0', 6) }) + tx(30, y + 15, 'id ' + r[0], 'start') + tx(110, y + 15, '→ ' + r[1], 'end'); });
      for (let e = 0; e < 8; e++) { s += rc(150 + e * 20, 108, 16, 16, { f: C.pan, s: C.ink }) + tx(158 + e * 20, 135, 'E' + e, 'middle', 'style="font-size:9px"'); }
      [[5, 6], [6, 7], [7, 0]].forEach((p, i) => p.forEach(e => s += ln(`M126 ${55 + i * 26}C 170 ${55 + i * 26} ${158 + e * 20} 80 ${158 + e * 20} 108`, { s: C.acc, op: reduce && i ? 0 : .5, a: an('opacity', i === 0 ? '.8;0;0;.8' : i === 1 ? '0;.8;0;0' : '0;0;.8;0', 6) })));
      return svg('A fixed lookup table maps each token id to its experts', s + tx(240, 60, 'same id,', 'middle') + tx(240, 74, 'same experts', 'middle'));
    },
    ec() {
      const picks = [[0, 1, 2, 3], [4, 3, 2, 5], [5, 4, 1, 2]], cnt = [1, 2, 3, 2, 2, 2]; let s = '';
      for (let t = 0; t < 6; t++) s += rc(24 + t * 46, 112, 34, 18, { f: C.pan, s: C.ink }) + tx(41 + t * 46, 124, 'tok ' + t) + tx(41 + t * 46, 148, '×' + cnt[t], 'middle', 'style="font-weight:600"');
      picks.forEach((p, e) => { const ex = 70 + e * 90; s += rc(ex - 24, 12, 48, 20, { f: C.pan, s: C.vio }) + tx(ex, 26, 'expert ' + e); p.forEach((t, j) => s += ln(`M${ex} 32L${41 + t * 46} 112`, { s: C.vio, op: .45 }) + dot(`M${ex} 32L${41 + t * 46} 112`, 3, e * .5 + j * .2, C.vio, 2.6)); });
      return svg('Each expert picks its own top tokens, so every expert gets four tokens and tokens receive one to three experts', s);
    },
    sinkhorn() {
      const A = [[.88, .12], [.82, .18], [.62, .38]], B = [[.66, .34], [.54, .46], [.30, .70]]; let s = tx(110, 22, 'expert 0', 'middle') + tx(190, 22, 'expert 1', 'middle');
      for (let r = 0; r < 3; r++) { s += tx(40, 62 + r * 34, 'tok ' + r, 'start');
        for (let c = 0; c < 2; c++) s += rc(80 + c * 80, 40 + r * 34, 60, 28, { f: C.acc, s: 'none', r: 3, op: B[r][c], a: an('opacity', `${A[r][c]};${B[r][c]};${B[r][c]};${A[r][c]}`, 7) }) + `<text x="${110 + c * 80}" y="${59 + r * 34}" text-anchor="middle" style="fill:var(--ink);font-weight:600">${B[r][c].toFixed(2)}</text>`; }
      return svg('Sinkhorn rescales a score matrix until every expert column gets the same total', s + tx(160, 154, 'column sums → 1.5 and 1.5', 'middle'));
    },
    relu() {
      const v = [1.2, -.4, .3, -2, .8], x0 = 40; let s = ln('M30 100H290', { s: C.ink });
      v.forEach((y, i) => { const x = x0 + i * 50, h = y * 28, r = Math.max(y, 0) * 28;
        s += rc(x, y > 0 ? 100 - h : 100, 30, Math.abs(h), { f: y > 0 ? C.acc : C.mut, s: 'none', r: 2, op: .8, a: y > 0 ? '' : an('opacity', '.8;.8;0;0;.8', 6) }) + tx(x + 15, 44, 'E' + i); });
      return svg('ReLU keeps positive logits and zeroes the negative ones, so only some experts are active', s + tx(160, 16, 'logits → ReLU gates: 3 of 5 active', 'middle'));
    },
    mod() {
      const ys = [30, 62, 94, 126], keep = [true, false, true, false]; let s = rc(120, 20, 80, 128, { f: C.pan, s: C.vio, r: 5 }) + tx(160, 84, 'block') + tx(160, 97, 'attn + FFN');
      ys.forEach((y, i) => { s += rc(10, y - 9, 34, 18, { f: C.pan, s: C.ink }) + tx(27, y + 3.5, 'tok ' + i) + ln(keep[i] ? `M44 ${y}H120M200 ${y}H300` : `M44 ${y}C 90 ${y - 24} 230 ${y - 24} 300 ${y}`, { s: keep[i] ? C.acc : C.mut, d: keep[i] ? '' : '4 3', op: .6 }) + dot(keep[i] ? `M44 ${y}H300` : `M44 ${y}C 90 ${y - 24} 230 ${y - 24} 300 ${y}`, 3.4, i * .6, keep[i] ? C.acc : C.mut); });
      return svg('Mixture-of-Depths: two tokens go through the block, the other two skip it on the residual path', s);
    },
    freeze() {
      const pts = []; for (let i = 0; i <= 20; i++) { const t = i / 20; pts.push([30 + t * 150, 120 - 90 * Math.exp(-3.2 * t)]); }
      const d = 'M' + pts.map(p => p.join(' ')).join('L') + 'L290 120';
      return svg('Routing churn falls as training proceeds and is zero after the router is frozen (illustrative)', ln('M30 120H300', { s: C.ink }) + ln('M30 24V120', { s: C.ink }) + ln(d, { s: C.acc, sw: 2, a: reduce ? '' : '' }) + ln('M180 26V120', { d: '4 3', s: C.vio }) + tx(182, 24, 'router frozen', 'start', `style="fill:var(--violet)"`) + tx(30, 138, 'training tokens →', 'start') + tx(34, 20, 'routing churn (illustrative)', 'start') + (reduce ? '' : `<circle r="3.5" fill="${C.acc}"><animateMotion path="${d}" dur="5s" repeatCount="indefinite"/></circle>`));
    },
    prune() {
      const S = [[.8, .4, .5, .3], [3.6, .12, .2, 1.8]], keep = [[0, 2], [0, 3]]; let s = tx(160, 22, 'score = |weight| × input norm; keep the best half of each row', 'middle');
      S.forEach((r, i) => r.forEach((v, j) => { const k = keep[i].includes(j); s += rc(40 + j * 60, 40 + i * 44, 52, 36, { f: k ? C.acc : C.mut, s: 'none', op: k ? .75 : .18, a: k ? '' : an('opacity', '.8;.8;.12;.12;.8', 6) }) + `<text x="${66 + j * 60}" y="${63 + i * 44}" text-anchor="middle" style="fill:var(--ink);font-weight:600">${v}</text>`; }));
      return svg('Masking inside an expert: low-scoring weights in each row are zeroed', s + tx(160, 148, 'pruned entries fade; the rest stay', 'middle'));
    },
    gran() {
      const rows = [[8, 1], [16, 2], [32, 4], [64, 8]]; let s = '';
      rows.forEach(([E, k], r) => { const y = 24 + r * 30, w = 240 / E; for (let i = 0; i < E; i++) { const on = i < k; s += rc(40 + i * w, y, w - 1, 20, { f: on ? C.acc : 'none', s: C.ink, sw: .6, r: 1, op: on ? .85 : 1, a: on ? '' : '' }); } s += tx(34, y + 14, E + '×', 'end') + tx(290, y + 14, 'top-' + k, 'start'); });
      return svg('The same total width cut into 8, 16, 32 or 64 experts; the active share stays one eighth', s + tx(160, 150, 'total and active width fixed', 'middle'));
    },
    shared() {
      const a = 28.6, b = 50, W = 240; let s = rc(40, 60, W, 30, { s: C.ink, f: C.pan }) + (reduce ? rc(40, 60, W * a / 100, 30, { f: C.vio, s: 'none', op: .8 }) : `<rect x="40" y="60" height="30" rx="3" fill="${C.vio}" opacity=".8"><animate attributeName="width" values="${W * a / 100};${W * b / 100};${W * b / 100};${W * a / 100}" dur="6s" repeatCount="indefinite"/></rect>`);
      return svg('The shared expert carries 29 percent of the output at routed scale 2.5 and 50 percent at scale 1', s + tx(40, 52, 'shared', 'start') + tx(280, 52, 'routed', 'end') + tx(160, 112, 'share = 1 / (1 + f):  f = 2.5 → 29%,  f = 1 → 50%', 'middle') + tx(160, 130, 'f = routed scale', 'middle'));
    },
    layers() {
      const rows = [['all MoE', [1,1,1,1,1,1,1,1,1,1,1,1]], ['dense first 1', [0,1,1,1,1,1,1,1,1,1,1,1]], ['dense first 3', [0,0,0,1,1,1,1,1,1,1,1,1]], ['alternate', [0,1,0,1,0,1,0,1,0,1,0,1]]]; let s = '';
      rows.forEach(([n, r], i) => { const y = 24 + i * 28; s += tx(100, y + 14, n, 'end'); r.forEach((m, j) => s += (m ? rc(108 + j * 16, y, 13, 20, { f: C.acc, s: 'none', r: 2, op: .8 }) : rc(108 + j * 16, y + 5, 13, 10, { f: 'none', s: C.ink, sw: 1, d: '2 2', r: 2 }))); });
      return svg('Four layer layouts: short dashed-outline layers are dense feed-forward, tall filled layers are mixture-of-experts', s + dot('M108 134H300', 4, 0, C.ink, 2.6) + tx(160, 154, 'layers 0 … 11 (short outline = dense, tall filled = MoE)', 'middle'));
    },
    softcap() {
      const c = 30, pts = []; for (let x = 0; x <= 100; x += 4) pts.push([30 + x * 2.4, 130 - c * Math.tanh(x / c) * 3.1]);
      const d = 'M' + pts.map(p => p.map(v => v.toFixed(1)).join(' ')).join('L');
      return svg('A soft cap squashes large logits toward 30 while leaving small ones almost unchanged', ln('M30 130H280', { s: C.ink }) + ln('M30 130L252 24', { d: '3 3', s: C.mut }) + ln(d, { s: C.acc, sw: 2 }) + ln('M30 37H280', { d: '2 3', s: C.vio }) + tx(282, 40, 'cap 30', 'start', 'style="fill:var(--violet)"') + tx(160, 150, 'logit in → logit out', 'middle') + (reduce ? '' : `<circle r="3.5" fill="${C.acc}"><animateMotion path="${d}" dur="5s" repeatCount="indefinite"/></circle>`));
    },
    muon() {
      return svg('An elongated update shape becomes a circle: all directions get the same step size', `<ellipse cx="160" cy="78" rx="${reduce ? 52 : 100}" ry="${reduce ? 52 : 10}" fill="color-mix(in srgb,var(--accent) 20%,transparent)" stroke="${C.acc}" stroke-width="1.5">${an('rx', '100;52;52;100', 6)}${an('ry', '10;52;52;10', 6)}</ellipse>` + ln('M60 78H260', { s: C.rule }) + ln('M160 20V136', { s: C.rule }) + tx(160, 154, 'singular values 3.2 and 0.03 → about 1 and 1', 'middle'));
    },
    metrics() {
      return svg('Expert loads 40, 30, 20, 10 have a mean of 25 and a MaxVio of 0.6', bars([40, 30, 20, 10], { max: 50, H: 92, lab: ['E0','E1','E2','E3'], dur: 6 }) + ln('M50 82H270', { d: '4 3', s: C.ink }) + tx(272, 85, 'mean 25', 'start') + tx(160, 157, 'MaxVio = (max − mean) / mean = 0.6', 'middle'));
    },
    a2a() {
      const gx = [40, 120, 200, 280]; let s = '';
      gx.forEach((x, i) => s += rc(x - 28, 112, 56, 28, { f: C.pan, s: C.ink }) + tx(x, 130, 'GPU ' + i) + rc(x - 28, 112, 56, 28, { s: 'none' }));
      gx.forEach((x, i) => gx.forEach((y, j) => { if (i !== j) { const d = `M${x} 112C ${x} 50 ${y} 50 ${y} 112`; s += ln(d, { s: C.rule, op: .9 }) + dot(d, 3.6, (i * 4 + j) * .25 % 3, i % 2 ? C.acc : C.vio, 2.6); } }));
      return svg('All-to-all: each of four GPUs sends tokens to the GPUs that hold their chosen experts', s + tx(160, 24, 'dispatch, then the experts compute, then combine', 'middle'));
    },
    serve() {
      const w = [.30, .20, .12, .10, .08, .07, .05, .04]; let s = '';
      w.forEach((v, i) => s += rc(30 + i * 32, 118 - v * 260, 24, v * 260, { f: i < 4 ? C.acc : C.mut, s: 'none', op: i < 4 ? .85 : .3, r: 2, a: i < 4 ? '' : an('opacity', '.3;.3;.08;.08;.3', 6) }) + tx(42 + i * 32, 132, 'E' + i));
      return svg('Serving fewer experts: the top four are kept and their weights are divided by a chosen total (illustrative weights)', s + ln('M24 118H290', { s: C.ink }) + tx(160, 18, 'keep top 4 of 8; the rest are dropped', 'middle') + tx(160, 152, 'illustrative router weights, not measured', 'middle'));
    },
    backend() {
      const n = [8, 2, 1, 1, 1, 1, 1, 1], m = 8; let s = '';
      n.forEach((v, i) => { const x = 24 + i * 34; s += rc(x, 22, 28, m * 11, { s: C.mut, d: '2 2', r: 2, op: .8 }) + rc(x, 22 + (m - v) * 11, 28, v * 11, { f: C.acc, s: 'none', r: 2, op: .85 }) + tx(x + 14, 132, 'E' + i); });
      return svg('Padding every expert to the busiest one wastes most of the multiply when load is uneven (illustrative counts)', s + tx(160, 150, 'dashed = padded slots; solid = real tokens', 'middle'));
    },
    fp8() {
      let s = ln('M20 100H300', { s: C.ink }); for (let i = 0; i < 12; i++) s += ln(`M${28 + i * 24} 94V106`, { s: C.mut });
      const xs = [40, 85, 150, 220, 262], tg = [28, 76, 148, 220, 268];
      xs.forEach((x, i) => s += reduce ? `<circle cx="${tg[i]}" cy="100" r="3.6" fill="${C.acc}"/>` : `<circle cy="100" r="3.6" fill="${C.acc}"><animate attributeName="cx" values="${x};${tg[i]};${tg[i]};${x}" dur="6s" repeatCount="indefinite"/></circle>`);
      return svg('Values snap to the nearest level of a coarse 8-bit grid; a per-block scale chooses where the grid sits', s + tx(160, 70, 'value ÷ scale → nearest level → × scale', 'middle') + tx(160, 140, 'coarse grid: precision is set by the mantissa bits', 'middle'));
    },
    public() {
      const names = ['OLMoE', 'Qwen3-30B-A3B', 'others']; let s = '';
      names.forEach((n, i) => s += rc(20, 24 + i * 40, 90, 30, { f: C.pan, s: C.ink }) + tx(65, 43 + i * 40, n) + ln(`M110 ${39 + i * 40}H160`, { s: C.vio }) + dot(`M110 ${39 + i * 40}H160`, 2.4, i * .6, C.vio));
      s += rc(160, 24, 56, 110, { f: C.pan, s: C.vio }) + tx(188, 76, 'gate') + tx(188, 90, 'hook') + ln('M216 80H250', { s: C.vio });
      return svg('A hook on each model\'s router records which experts every token picks; only statistics are published', s + bars([14, 9, 6, 3], { x0: 240, w: 9, max: 14, H: 60, base: 110, dur: 5 }) + tx(277, 128, 'statistics', 'middle'));
    },
  };
  const chip = t => { const m = { primer: ['primer', ''], queued: ['Not run yet', ''], implemented: ['Implemented, not run yet' + (t.pr ? ' · ' + t.pr : ''), 'warn'], review: ['in review' + (t.pr ? ' · ' + t.pr : ''), 'warn'], results: ['results' + (t.pr ? ' · ' + t.pr : ''), 'ok'] }[t.status] || [t.status, '']; return `<span class="pill ${m[1]}">${m[0]}</span>`; };
  const md = s => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/\$/g, '').replace(/\*\*(.+?)\*\*/g, '<b>$1</b>').replace(/\*([^*]+)\*/g, '<i>$1</i>').replace(/`([^`]+)`/g, '<code>$1</code>');
  const REPO = 'https://github.com/sourav-dhar/moe-lab/blob/main/docs/learn/';
  const item = t => `<article class="guide-item" id="guide-${t.id}" data-g="${t.group}">
    <div class="guide-txt">
      <div class="guide-meta">${chip(t)}${t.issues.map(i => `<a class="mono" href="https://github.com/sourav-dhar/moe-lab/issues/${i}">#${i}</a>`).join(' ')}</div>
      <h3>${t.title}</h3>
      <p>${md(t.idea)}</p>
      ${t.verdict ? `<p class="guide-verdict"><b>Result:</b> ${md(t.verdict)}</p>` : ''}
      <div class="guide-formula mono">${md(t.formula).replace(/_\{([^}]*)\}/g, '<sub>$1</sub>')}</div>
      <a class="guide-more" href="${REPO}${t.id}.md">Read the full page: worked example, failure modes, how we test it ↗</a>
    </div>
    <figure class="guide-viz">${(V[t.viz] || V.moe)()}<figcaption>${reduce ? 'Static diagram (reduced motion).' : 'Animated schematic.'}</figcaption></figure>
  </article>`;
  host.innerHTML = L.items.map(item).join('');
  const tabs = $('#guide-tabs'); let cur = L.groups[0];
  tabs.innerHTML = L.groups.map(g => `<button data-g="${g}" aria-pressed="${g === cur}">${g}</button>`).join('');
  const show = () => { host.querySelectorAll('.guide-item').forEach(a => a.hidden = a.dataset.g !== cur); tabs.querySelectorAll('button').forEach(b => b.setAttribute('aria-pressed', b.dataset.g === cur)); };
  tabs.addEventListener('click', e => { const b = e.target.closest('button'); if (b) { cur = b.dataset.g; show(); } });
  show();
  if ('IntersectionObserver' in window && !reduce) {
    const io = new IntersectionObserver(es => es.forEach(e => { const s = e.target.querySelector('svg'); if (s && s.pauseAnimations) e.isIntersecting ? s.unpauseAnimations() : s.pauseAnimations(); }), { rootMargin: '80px' });
    host.querySelectorAll('.guide-item').forEach(a => io.observe(a));
  }
}

/* ------------------------------------------------------------------ 08 Part II: phase-2 studies (docs/phase2.js, built by tools/export_phase2.py) */
function phase2() {
  const P = window.MOELAB_P2, host = $('#p2-body'); if (!P || !host) return;
  const TR = P.train, EPD = P.ep, ST = P.studies, TH = P.rule.threshold;
  const S0 = 'var(--p2-a)', S1 = 'var(--p2-b)';
  const esc = s => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;');
  const chip = v => `<span class="p2-chip ${String(v).split(' ')[0]}">${v}</span>`;
  const panel = (id, title, sub, cap) => `<div class="panel"><h4>${title}</h4><div class="sub">${sub}</div><div class="p2-leg" id="${id}-lg"></div><div class="chart p2-chart" id="${id}"></div><p class="p2-cap">${cap || ''}</p></div>`;
  const svgOf = (h, W, H, label) => { h.innerHTML = ''; return el('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': label }, h); };
  const txt = (svg, x, y, s, o = {}) => { const t = el('text', Object.assign({ x, y }, o), svg); t.textContent = s; return t; };
  /* every chart value is also available as text: a collapsed table after the chart */
  const dataTable = (h, caption, head, rows) => {
    const old = document.getElementById(h.id + '-dt'); if (old) old.remove();
    const d = document.createElement('details'); d.className = 'p2-dt'; d.id = h.id + '-dt';
    d.innerHTML = `<summary>Values as a table</summary><table><caption>${esc(caption)}</caption><thead><tr>${head.map(x => `<th scope="col">${esc(x)}</th>`).join('')}</tr></thead><tbody>${rows.map(r => `<tr>${r.map((x, i) => i ? `<td>${esc(x)}</td>` : `<th scope="row">${esc(x)}</th>`).join('')}</tr>`).join('')}</tbody></table>`;
    h.insertAdjacentElement('afterend', d);
  };
  const mark = (svg, shape, x, y, cls, r, title) => {   // circle = seed 0, diamond = seed 1 (shape carries the seed as well as colour)
    const m = shape === 1 ? el('path', { d: `M${x} ${y - r - 1}L${x + r + 1} ${y}L${x} ${y + r + 1}L${x - r - 1} ${y}Z`, class: cls }, svg) : el('circle', { cx: x, cy: y, r, class: cls }, svg);
    if (title) { const t = el('title', {}, m); t.textContent = title; } return m;
  };

  /* --- Δ val per arm, both seeds, with the ±0.09 band */
  function dvalChart(h) {
    const groups = [['gb', 'Global-batch (#8), vs W=1', ['w8', 'w64']], ['group', 'Group-limited (#9), vs unlimited', ['m4', 'm2', 'm1']], ['hash', 'Hash routing (#10), vs learned', ['hash']],
      ['gran', 'Granularity (#17), vs 64 × 128', ['e8', 'e16', 'e32', 'e128', 'e256']], ['shared', 'Shared expert (#18)', ['rs1', 'rs2p5']], ['densefirst', 'Dense-first (#19)', ['df1', 'df3', 'dfalt']]];
    const rows = []; groups.forEach(([k, t, arms]) => { rows.push({ head: t }); arms.forEach(a => rows.push({ k, a, label: TR[k].arms[a].label, d: TR[k].arms[a].dval, v: TR[k].arms[a].loss_verdict })); });
    const W = 700, rh = 24, m = { l: 190, r: 20, t: 8, b: 48 }, H = m.t + m.b + rh * rows.length, lo = -0.2, hi = 0.5;
    const X = v => m.l + (W - m.l - m.r) * (v - lo) / (hi - lo);
    const svg = svgOf(h, W, H, 'Change in validation loss against the baseline for every phase-2 arm, two seeds each, with the plus and minus 0.09 band');
    el('rect', { x: X(-TH), y: m.t, width: X(TH) - X(-TH), height: H - m.t - m.b, class: 'p2-band' }, svg);
    txt(svg, X(0), H - m.b - 5, '|Δval| ≤ 0.09: not counted', { 'text-anchor': 'middle', class: 'p2-bandtxt' });
    [-0.2, -0.1, 0, 0.1, 0.2, 0.3, 0.4, 0.5].forEach(v => { el('line', { x1: X(v), x2: X(v), y1: m.t, y2: H - m.b, class: 'gl' }, svg); txt(svg, X(v), H - m.b + 15, (v > 0 ? '+' : v < 0 ? '−' : '') + Math.abs(v).toFixed(1), { 'text-anchor': 'middle' }); });
    txt(svg, m.l, H - 20, 'Δ validation loss vs the baseline of the same seed (right = worse)', { 'text-anchor': 'start' });
    el('line', { x1: X(0), x2: X(0), y1: m.t, y2: H - m.b, class: 'p2-zero' }, svg);
    rows.forEach((r, i) => {
      const y = m.t + i * rh + rh / 2;
      if (r.head) { txt(svg, 4, y + 4, r.head, { class: 'p2-head' }); return; }
      txt(svg, m.l - 8, y + 4, r.label, { 'text-anchor': 'end' });
      if (r.d.length > 1) el('line', { x1: X(r.d[0]), x2: X(r.d[1]), y1: y, y2: y, class: 'p2-link' }, svg);
      r.d.forEach((d, s) => mark(svg, s, X(d), y, 's' + s, 5, `${r.label}, seed ${s}: Δval ${sgn(d, 3)}`));
      if (r.d.length > 1) txt(svg, W - m.r + 2, y + 4, r.v === 'inconclusive' ? '' : r.v, { 'text-anchor': 'end', class: 'p2-v ' + r.v });
    });
    dataTable(h, 'Δ validation loss against the baseline of the same seed', ['arm', 'Δval seed 0', 'Δval seed 1', 'verdict'],
      rows.filter(r => !r.head).map(r => [r.label, sgn(r.d[0], 3), r.d[1] == null ? 'n/a' : sgn(r.d[1], 3), r.v]));
    const lg = el('g', {}, svg), lx = W - 170; mark(lg, 0, lx, H - 24, 's0', 5); txt(lg, lx + 10, H - 20, 'seed 0'); mark(lg, 1, lx + 70, H - 24, 's1', 5); txt(lg, lx + 80, H - 20, 'seed 1');
  }

  /* --- categorical chart: kind 'bars' (grouped), 'stack', 'line' */
  function catChart(id, o) {
    const h = $('#' + id); if (!h) return;
    const W = o.w || 640, H = o.h || 280, m = Object.assign({ l: 52, r: 12, t: 24, b: o.twoLine ? 52 : 38 }, o.m || {});
    const svg = svgOf(h, W, H, o.aria);
    const n = o.cats.length;
    const tops = o.kind === 'stack' ? o.cats.map((_, i) => o.series.reduce((s, x) => s + (x.vals[i] || 0), 0)) : o.series.flatMap(s => s.vals).filter(v => v != null);
    let y0 = o.ymin != null ? o.ymin : Math.min(0, ...tops), y1 = o.ymax != null ? o.ymax : Math.max(...tops) * 1.08;
    const Y = v => H - m.b - (H - m.t - m.b) * (v - y0) / (y1 - y0 || 1), bw = (W - m.l - m.r) / n;
    nice(y0, y1, o.yn || 5).forEach(v => { el('line', { x1: m.l, x2: W - m.r, y1: Y(v), y2: Y(v), class: 'gl' }, svg); txt(svg, m.l - 6, Y(v) + 3.5, (o.yfmt || (x => +x.toPrecision(4)))(v), { 'text-anchor': 'end' }); });
    (o.hlines || []).forEach(l => { el('line', { x1: m.l, x2: W - m.r, y1: Y(l.y), y2: Y(l.y), class: 'p2-thr' }, svg); txt(svg, W - m.r - 2, Y(l.y) - 4, l.label, { 'text-anchor': 'end', class: 'p2-bandtxt' }); });
    o.cats.forEach((c, i) => { const lines = Array.isArray(c) ? c : [c]; lines.forEach((s, j) => txt(svg, m.l + bw * (i + 0.5), H - m.b + 15 + 13 * j, s, { 'text-anchor': 'middle' })); });
    if (o.ylabel) txt(svg, 12, (H - m.b + m.t) / 2, o.ylabel, { 'text-anchor': 'middle', transform: `rotate(-90 12 ${(H - m.b + m.t) / 2})` });
    const ns = o.series.length;
    o.series.forEach((s, si) => {
      if (o.kind === 'line') {
        const pts = s.vals.map((v, i) => v == null ? null : [m.l + bw * (i + 0.5), Y(v), v]);
        const d = pts.filter(Boolean).map((p, i) => (i ? 'L' : 'M') + p[0] + ' ' + p[1]).join('');
        el('path', { d, class: 'p2-ln ' + s.cls, fill: 'none' }, svg);
        pts.forEach((p, i) => { if (p) mark(svg, s.shape || 0, p[0], p[1], (s.hollow && s.hollow[i] ? 'p2-hollow ' : '') + s.cls, 5, `${s.name}, ${o.cats[i]}: ${(o.valfmt || (x => x))(p[2])}`); });
      } else if (o.kind === 'bars') {
        const gw = bw * 0.78 / ns;
        s.vals.forEach((v, i) => { if (v == null) return; const x = m.l + bw * i + bw * 0.11 + gw * si, base = o.base != null ? o.base : 0;
          const r = el('rect', { x, y: Math.min(Y(v), Y(base)), width: gw - 1.5, height: Math.max(1, Math.abs(Y(v) - Y(base))), class: 'p2-bar ' + s.cls }, svg);
          const t = el('title', {}, r); t.textContent = `${s.name}, ${Array.isArray(o.cats[i]) ? o.cats[i].join(' ') : o.cats[i]}: ${(o.valfmt || (x => x))(v)}`;
          if (o.labels) txt(svg, x + gw / 2 - 0.75, Y(v) - 4, o.labels(v), { 'text-anchor': 'middle', class: 'p2-val' }); });
      } else {
        o.cats.forEach((_, i) => { const x = m.l + bw * i + bw * 0.16, w = bw * 0.68; let acc = 0; for (let k = 0; k < si; k++) acc += o.series[k].vals[i] || 0;
          const v = s.vals[i] || 0; if (v <= 0 || acc >= y1) return;
          const r = el('rect', { x, y: Y(Math.min(acc + v, y1)), width: w, height: Math.max(0, Y(acc) - Y(Math.min(acc + v, y1))), class: 'p2-bar ' + s.cls }, svg);
          const t = el('title', {}, r); t.textContent = `${s.name}, ${Array.isArray(o.cats[i]) ? o.cats[i].join(' ') : o.cats[i]}: ${v.toFixed(1)} ms`; });
      }
    });
    if (o.kind === 'stack') o.cats.forEach((_, i) => txt(svg, m.l + bw * (i + 0.5), Y(Math.min(tops[i], y1)) - 4, tops[i].toFixed(0) + (tops[i] > y1 ? ' ↑' : ''), { 'text-anchor': 'middle', class: 'p2-val' }));
    { const vf = o.tabfmt || o.valfmt || (x => (+x).toFixed(3)), cn = c => Array.isArray(c) ? c.join(' ') : c;
      dataTable(h, o.aria, ['', ...o.series.map(x => x.name)], o.cats.map((c, i) => [cn(c), ...o.series.map(x => x.vals[i] == null ? 'n/a' : (o.kind === 'stack' ? (+x.vals[i]).toFixed(1) + ' ms' : vf(x.vals[i])))])); }
    const lg = $('#' + id + '-lg'); if (lg) lg.innerHTML = o.series.map(s => `<span><svg width="14" height="12" aria-hidden="true">${o.kind === 'line' ? `<circle cx="7" cy="6" r="4" class="${s.cls}"/>` : `<rect width="14" height="12" rx="2" class="p2-bar ${s.cls}"/>`}</svg>${esc(s.name)}</span>`).join('');
  }

  /* --- markup */
  const sbRows = P.scoreboard.map(r => `<tr><td style="text-align:left;white-space:normal">${esc(r.question)}</td><td class="mono">${esc(r.issue)}</td><td>${chip(r.verdict)}</td><td style="text-align:left;white-space:normal">${esc(r.headline)}</td></tr>`).join('');
  host.innerHTML = `
    <div class="tbl p2-sb"><table><caption class="p2-capt">Scoreboard: every phase-2 question under one pass rule. ${esc(P.rule.text)}</caption>
      <thead><tr><th style="text-align:left">question</th><th>issue</th><th>verdict</th><th style="text-align:left">headline</th></tr></thead><tbody>${sbRows}</tbody></table></div>
    <h3 class="p2-h">Training studies: loss against the baseline</h3>
    <div class="panel"><h4>Δ validation loss, both seeds</h4><div class="sub">Each row is one arm, 30M tokens, 64 experts unless stated. Circle = seed 0, diamond = seed 1. Dots inside the shaded band are not counted. Training GPU: H100 80GB; the 128- and 256-expert arms and <code>df-alt</code> seed 1 ran on an H200 (loss is not expected to depend on the card; no same-seed pair on both cards exists, so a small card effect is not excluded).</div><div class="chart p2-chart" id="p2-dval"></div></div>
    <div class="grid2" style="margin-top:18px">
      ${panel('p2-gpt', 'Group-limited routing: GPUs per token', 'Mean distinct GPUs a token goes to (8-GPU simulation, contiguous placement). Baseline from seed 1 (<code>bal-bias</code> seed 0 had no checkpoint when this analysis ran; not re-run).', 'm=2 gives 2.7× fewer GPUs per token at +0.24 loss: a loss that counts.')}
      ${panel('p2-mib', 'Group-limited routing: modelled all-to-all', 'MiB per 1,024-token sequence from <code>theory.all_to_all_bytes</code> with k replaced by the measured GPUs per token. Modelled, not measured.', '')}
      ${panel('p2-hash', 'Hash routing against the learned router', 'Tokens per second, H100 80GB, both seeds. Hash is 2.4–2.8× faster but 0.045–0.070 worse in loss (not counted).', '')}
      ${panel('p2-gb', 'Global-batch balancing: transient imbalance', 'Peak layer-averaged MaxVio between 3M and 27M tokens, by balancing window W. A longer window leaves the router unbalanced for longer; final loss does not move.', '')}
      ${panel('p2-gbe', 'Global-batch balancing: in-sequence entropy', 'Mean over layers of how evenly one sequence uses its experts (1 = uniform), by window W. Seed 0 and seed 1.', '')}
      ${panel('p2-gran', 'Granularity: throughput against expert count', 'Tokens per second, seeds 0 and 1. Hollow points ran on an H200 with activation recompute and a chunked LM head: not comparable with the H100 points.', '')}
    </div>
    <h3 class="p2-h" id="p2-ep-h">Real expert parallelism: measured on 8 GPUs</h3>
    <p class="lede" style="margin-bottom:14px">Measured on 8 × ${esc(EPD.device)} (requested as H100; the node reports H200), one node, freshly initialised layers on random token ids, no trained checkpoint. Section 6's earlier numbers are <b>simulated</b> and stay as they were.</p>
    <div class="grid2">
      ${panel('p2-ep-s', 'Step time, small shape (12 layers × 384 wide, 8 × 1,024 tokens per GPU)', 'Milliseconds per step, EP = 1, 2, 4, 8, balanced and collapsed routing. The all-to-all segments (orange and red in the legend, drawn with a dark outline) are the communication. Bars above 200 ms are clipped (↑).', 'Collapsed routing makes the all-to-all about half of the step at EP = 8.')}
      ${panel('p2-ep-l', 'Step time, large shape (8 layers × 1,024 wide, 4 × 1,024 tokens per GPU)', 'Same layout. The model fits on one GPU, so EP = 1 is already as fast as EP = 8 when balanced. Bars above 200 ms are clipped (↑) and labelled with the true value.', '')}
      ${panel('p2-ov', 'Overlap off vs on (v2 re-measurement, balanced)', 'Mean of 3 interleaved repeats, ms per step. Overlap is slower in every pair; the backward all-to-alls are not overlapped.', '')}
      ${panel('p2-ovr', 'Overlap on / off step-time ratio, v1 and v2', 'Above 1 = overlap made the step slower. v1 is the single run before the review fix, v2 the re-measurement.', '')}
    </div>
    <h3 class="p2-h">Placement and serving (evaluation on ${esc(ST.gpu)}; nothing here is a speed measurement)</h3>
    <div class="grid2">
      ${panel('p2-pl', 'Expert placement, 8 GPUs: max / mean GPU load', 'Bars start at 1.00 (perfect). Fitted on the same domain or on another.', 'Greedy cuts the same-domain excess 2.5–5.7×; under a domain shift only 1.00–1.96×.')}
      ${panel('p2-k', "Serving with fewer experts (k')", "Δ val loss against k' = 8, renormalised weights, 2M held-out tokens, five checkpoints. Dashed line = 0.09.", '')}
      ${panel('p2-q', 'Fake-quantised weights', 'Δ val loss against the unquantised model (group size 32). Dashed line = 0.09: every point is far below it.', '')}
      ${panel('p2-fl', 'Routing flips', 'Share of tokens whose top-8 set differs from the fp32-router, batch-16 reference. The other dispatch backend flips 0%.', 'Flips are real but move held-out loss by at most 0.0002.')}
    </div>`;

  /* --- draw */
  dvalChart($('#p2-dval'));
  const G = TR.group, order = ['m4', 'm2', 'm1'];
  catChart('p2-gpt', { kind: 'bars', cats: ['unlimited', 'm = 4', 'm = 2', 'm = 1'], series: [{ name: 'GPUs per token', cls: 'c0', vals: [G.baseline.gpus_per_token[0], ...order.map(a => G.arms[a].gpus_per_token[0])] }], ymin: 0, ymax: 6.2, h: 240, yfmt: v => v.toFixed(0), labels: v => v.toFixed(2), aria: 'GPUs per token by group limit' });
  catChart('p2-mib', { kind: 'bars', cats: ['unlimited', 'm = 4', 'm = 2', 'm = 1'], series: [{ name: 'MiB per sequence', cls: 'c1', vals: [G.baseline.a2a_mib[0], ...order.map(a => G.arms[a].a2a_mib[0])] }], ymin: 0, ymax: 200, h: 240, yfmt: v => v.toFixed(0), labels: v => v.toFixed(0), aria: 'Modelled all-to-all MiB by group limit' });
  const H = TR.hash;
  catChart('p2-hash', { kind: 'bars', cats: ['learned (bal-bias)', 'hash'], series: [0, 1].map(s => ({ name: 'seed ' + s, cls: 's' + s, vals: [H.baseline.seeds[s].tok_s, H.arms.hash.seeds[s].tok_s] })), ymin: 0, h: 240, yfmt: v => Math.round(v / 1000) + 'k', labels: v => Math.round(v / 1000) + 'k', valfmt: v => Math.round(v).toLocaleString() + ' tok/s', aria: 'Tokens per second, hash vs learned routing' });
  const GB = TR.gb, wk = ['bal-aux-1e-3', 'bal-gb-w8', 'bal-gb-w64'];
  catChart('p2-gb', { kind: 'bars', cats: ['W = 1', 'W = 8', 'W = 64'], series: [0, 1].map(s => ({ name: 'seed ' + s, cls: 's' + s, vals: wk.map(n => GB.transient[n + (s ? '-s1' : '')].maxvio_peak) })), ymin: 0, h: 240, yfmt: v => v.toFixed(0), labels: v => v.toFixed(1), aria: 'Peak MaxVio during training by balancing window' });
  catChart('p2-gbe', { kind: 'line', cats: ['W = 1', 'W = 8', 'W = 64'], series: [0, 1].map(s => ({ name: 'seed ' + s, cls: 's' + s, shape: s, vals: [GB.baseline.scope[s], GB.arms.w8.scope[s], GB.arms.w64.scope[s]] })), ymin: 0.95, ymax: 0.975, h: 240, yfmt: v => v.toFixed(3), valfmt: v => v.toFixed(4), aria: 'In-sequence expert entropy by balancing window', m: { l: 58 } });
  const GR = TR.gran, ge = ['e8', 'e16', 'e32', 'e64', 'e128', 'e256'], gv = (s) => ge.map(a => a === 'e64' ? GR.baseline.seeds[s].tok_s : GR.arms[a].seeds[s].tok_s);
  catChart('p2-gran', { kind: 'line', cats: ['8 × 1024', '16 × 512', '32 × 256', '64 × 128', '128 × 64', '256 × 32'], series: [0, 1].map(s => ({ name: 'seed ' + s, cls: 's' + s, shape: s, vals: gv(s), hollow: ge.map(a => a === 'e128' || a === 'e256') })), ymin: 0, h: 260, yfmt: v => Math.round(v / 1000) + 'k', valfmt: v => Math.round(v).toLocaleString() + ' tok/s', aria: 'Throughput against expert count', m: { l: 48 } });

  /* EP step breakdown */
  const rowsEP = (sh) => { const cats = [], pick = []; [1, 2, 4, 8].forEach(e => ['even', 'collapsed'].forEach(rt => { cats.push([`EP ${e}`, rt === 'even' ? 'balanced' : 'collapsed']); pick.push(EPD.rows[`${sh}_ep${e}_${rt}`]); })); return { cats, pick }; };
  const stackSeries = pick => [
    { name: 'forward (compute)', cls: 'c0', vals: pick.map(r => r.forward - r.a2a_fwd) }, { name: 'all-to-all forward', cls: 'c3', vals: pick.map(r => r.a2a_fwd) },
    { name: 'backward (compute)', cls: 'c2', vals: pick.map(r => r.backward - r.a2a_bwd) }, { name: 'all-to-all backward', cls: 'c4', vals: pick.map(r => r.a2a_bwd) },
    { name: 'gradient sync', cls: 'c5', vals: pick.map(r => r.grad_sync) }, { name: 'optimizer', cls: 'c6', vals: pick.map(r => r.optimizer) }];
  [['p2-ep-s', 'tier0'], ['p2-ep-l', 'large']].forEach(([id, sh]) => { const { cats, pick } = rowsEP(sh); catChart(id, { kind: 'stack', cats, twoLine: true, series: stackSeries(pick), ymin: 0, ymax: 200, h: 300, yfmt: v => v, aria: `Step-time breakdown, ${sh} shape, EP 1 to 8, balanced and collapsed routing`, m: { l: 40 } }); });
  const ovk = ['tier0_ep4', 'tier0_ep8', 'large_ep4', 'large_ep8'], ovl = ['small', 'small', 'large', 'large'];
  const ovCats = [], ovPick = []; ovk.forEach((k, i) => ['comp_off', 'comp_on'].forEach(c => { ovCats.push([`${ovl[i]} EP ${k.slice(-1)}`, c === 'comp_off' ? 'off' : 'on']); ovPick.push(EPD.overlap_v2[k][c]); }));
  catChart('p2-ov', { kind: 'stack', cats: ovCats, twoLine: true, series: [
    { name: 'forward', cls: 'c0', vals: ovPick.map(r => r.forward) }, { name: 'backward', cls: 'c2', vals: ovPick.map(r => r.backward) }, { name: 'gradient sync + optimizer', cls: 'c5', vals: ovPick.map(r => r.grad_sync + r.optimizer) }],
    ymin: 0, h: 300, yfmt: v => v, aria: 'Step time with overlap off and on', m: { l: 40 } });
  catChart('p2-ovr', { kind: 'bars', cats: ['small EP 4', 'small EP 8', 'large EP 4', 'large EP 8'], series: [{ name: 'v1 (1 run)', cls: 's0', vals: ovk.map(k => EPD.overlap_v2[k].v1_ratio) }, { name: 'v2 (median of 3)', cls: 's1', vals: ovk.map(k => EPD.overlap_v2[k].ratio) }], ymin: 0.8, ymax: 1.7, base: 1, h: 280, yfmt: v => v.toFixed(1), labels: v => v.toFixed(2), hlines: [{ y: 1, label: 'no change' }], valfmt: v => v.toFixed(2) + '×', aria: 'Overlap on over off step-time ratio' });

  /* placement and serving */
  const PL = ST.placement, pn = ['bal-bias', 'bal-bias-s1', 'bal-aux-1e-3', 'bal-aux-1e-3-s1', 'bal-bias-seq', 'bal-bias-seq-s1'];
  catChart('p2-pl', { kind: 'bars', cats: pn.map(n => n.replace('bal-', '').replace('-s1', ' s1').replace('-1e-3', '')), series: [
    { name: 'in order', cls: 'c5', vals: pn.map(n => PL[n]['8'].inorder.same_mean) }, { name: 'greedy, same domain', cls: 'c0', vals: pn.map(n => PL[n]['8'].greedy.same_mean) },
    { name: 'greedy, other domain', cls: 'c3', vals: pn.map(n => PL[n]['8'].greedy.cross_mean) }, { name: 'replicas, other domain', cls: 'c2', vals: pn.map(n => PL[n]['8'].rep_m_G.cross_mean) }],
    ymin: 1, ymax: 1.3, base: 1, h: 300, yfmt: v => v.toFixed(2), valfmt: v => v.toFixed(3), aria: 'Max over mean GPU load by placement, 8 GPUs', m: { l: 44, r: 8 } });
  const KS = ST.k, kn = Object.keys(KS), kc = ['c0', 'c3', 'c2', 'c4', 'c5'];
  catChart('p2-k', { kind: 'line', cats: ["k' = 8", "k' = 6", "k' = 4", "k' = 2"], series: kn.map((n, i) => ({ name: n, cls: kc[i % 5], shape: i % 2, vals: [0, KS[n].delta['6'], KS[n].delta['4'], KS[n].delta['2']] })), ymin: -0.02, ymax: 0.8, hlines: [{ y: TH, label: '0.09' }], h: 300, yfmt: v => v.toFixed(1), valfmt: v => sgn(v, 3), aria: "Validation loss change against serving k'", m: { l: 40 } });
  const QS = ST.quant, qn = Object.keys(QS), schemes = ['int8/experts', 'int4/experts', 'int4/experts+attention', 'mxfp4/experts', 'mxfp4/experts+attention'];
  catChart('p2-q', { kind: 'line', cats: ['int8', 'int4', 'int4 + attn', 'MXFP4', 'MXFP4 + attn'], series: qn.map((n, i) => ({ name: n, cls: kc[i % 5], shape: i % 2, vals: schemes.map(s => QS[n].delta[s]) })), ymin: -0.01, ymax: 0.1, hlines: [{ y: TH, label: '0.09' }], h: 300, yfmt: v => v.toFixed(2), valfmt: v => sgn(v, 4), aria: 'Validation loss change after fake quantisation', m: { l: 44 } });
  const FL = ST.flips, fn = Object.keys(FL);
  catChart('p2-fl', { kind: 'bars', cats: fn.map(n => n.replace('bal-', '').replace('-s1', ' s1').replace('-1e-3', '')), series: [{ name: 'bf16 router', cls: 'c3', vals: fn.map(n => 100 * FL[n].flip.bf16_router) }, { name: 'batch 1', cls: 'c0', vals: fn.map(n => 100 * FL[n].flip.batch1) }, { name: 'batch 4', cls: 'c2', vals: fn.map(n => 100 * FL[n].flip.batch4) }], ymin: 0, h: 280, yfmt: v => v + '%', valfmt: v => v.toFixed(2) + '%', labels: v => v.toFixed(1), aria: 'Share of tokens whose chosen experts flip', m: { l: 40 } });

  /* ---- phase-2b: balancer shootout (#20), Muon (#22), dispatch (#28), public models (#30); data from P.shootout, P.muon, P.dispatch, P.public */
  const SB = P.shootout, MU = P.muon, DPD = P.dispatch, PB = P.public;
  const verdictList = issue => `<ul class="p2-vl">${P.scoreboard.filter(r => r.issue === issue).map(r => `<li>${chip(r.verdict)} ${esc(r.question)} <span class="mono">${esc(r.headline)}</span></li>`).join('')}</ul>`;
  host.insertAdjacentHTML('beforeend', `
    <h3 class="p2-h" id="p2-sh-h">Balancer shootout (#20)</h3>
    <p class="lede" style="margin-bottom:14px">Seven balancers against two baselines, two seeds each, 30M tokens. The lagged quantile is the causal, trainable method; the same-batch quantile <b>oracle</b> sees the batch it routes, so it is a non-causal ceiling, not a method. Forced-even routes on random logits: a speed ceiling, its loss is not a result. ${SB.runs} runs, $${SB.cost_usd.toFixed(2)} as logged.</p>
    ${verdictList('#20')}
    <div class="grid2">
      ${panel('p2-sh-mv', 'MaxVio at the end of training', 'Mean of the last 20 logged values of the layer-averaged MaxVio, seeds 0 and 1 (lower is more even). Forced-even has one run.', 'The lagged quantile is several times more even than both baselines; the oracle is almost perfectly even.')}
      ${panel('p2-sh-dv', 'Δ validation loss against sign bias', 'Same seed. Dashed line = the 0.09 that would count. Dots inside ±0.09, or with seeds on opposite sides of zero, are not counted; only softmax + z-loss counts, as a loss.', '')}
    </div>
    <h3 class="p2-h" id="p2-mu-h">Muon against AdamW (#22)</h3>
    <p class="lede" style="margin-bottom:14px">Same recipe, data and schedule; only the optimizer (and Muon's peak learning rate) differ. The AdamW baselines are the existing <code>bal-bias-seq</code> runs, from an earlier commit; the AdamW code path is unchanged. Idle experts are frozen under Muon but keep drifting on momentum under AdamW, and gate|up and qkv are orthogonalised as one matrix each. Four runs, $${MU.cost_usd.toFixed(2)} as logged.</p>
    ${verdictList('#22')}
    <div class="grid2">
      ${panel('p2-mu-val', 'Validation loss at 30M tokens', `Seeds 0 and 1. The axis starts at 4.0, not at zero, so the bars only show differences. The gain is ${MU.effect.over_seed_gap[0].toFixed(0)}× to ${MU.effect.over_seed_gap[1].toFixed(0)}× the AdamW seed spread (${MU.effect.seed_gap.toFixed(3)}) and ${MU.effect.over_threshold[0].toFixed(1)}× to ${MU.effect.over_threshold[1].toFixed(1)}× the 0.09 threshold.`, '')}
      ${panel('p2-mu-mv', 'MaxVio at the end of training', 'Mean of the last 20 logs. Higher under Muon on both seeds, not by 2× on both: inconclusive. Idle experts are frozen under Muon, so the comparison is not like for like.', '')}
    </div>
    <h3 class="p2-h" id="p2-dp-h">Dispatch backends and capacity factor (#28)</h3>
    <p class="lede" style="margin-bottom:14px">One MoE layer on one ${esc(DPD.gpu)}, 32,768 tokens, top-8, forward + backward, ${DPD.repeats} repeats per cell, ${DPD.repeat_spread.configs} cells. Throughput, so the test is effect size against the repeat ranges, not the training pass rule. The cost of this job is not recorded in the result files. "Balanced" is an untrained, near-uniform router.</p>
    ${verdictList('#28')}
    <div class="grid2">
      ${panel('p2-dp-b', 'Layer throughput, balanced routing', 'Million tokens per second (median of 3 repeats), dropless. bmm and gmm barely move with the number of experts; the loop does not.', '')}
      ${panel('p2-dp-c', 'Layer throughput, collapsed routing', 'Every token to the same 8 experts. gmm hung on the watchdog at 64 and 256 experts (no bar); bmm falls back to the loop there and ties it.', '')}
      ${panel('p2-dp-d', 'Capacity factor: share of assignments dropped', 'padded-bmm layer, by capacity factor (2.0 is loosest, 1.0 tightest). Balanced routing drops little; a collapsed router drops most of its assignments.', '')}
      ${panel('p2-dp-s', 'Capacity factor: step time against dropless', 'bmm step time divided by the dropless step (1 = no change, below 1 = faster). The step gets cheaper only where tokens are dropped.', '')}
    </div>
    <h3 class="p2-h" id="p2-pb-h">Public models: OLMoE and Qwen4 side by side (#30)</h3>
    <p class="lede" style="margin-bottom:14px">Inference only on released checkpoints: ${esc(PB.olmoe.model)} (${PB.olmoe.layers} layers, ${PB.olmoe.experts} experts, ${esc(PB.olmoe.gpu)}) and ${esc(PB.qwen4.model)} (${PB.qwen4.layers} layers, ${PB.qwen4.experts} experts, ${esc(PB.qwen4.gpu)}). <b>The Qwen4 numbers come from the FP8-quantised checkpoint</b>, one text sample and one calibration set; the job costs are not recorded. Statistics only: no weights or text. Issue #30 stays open.</p>
    ${verdictList('#30')}
    <div class="grid2">
      ${panel('p2-pb-mo', 'OLMoE: MaxVio per layer', `Held-out tokens (${PB.olmoe.eval_tokens.toLocaleString('en-US')}). ${PB.olmoe.router.dead_total} dead and ${PB.olmoe.router.near_dead_total} near-dead experts over all layers.`, '')}
      ${panel('p2-pb-mq', 'Qwen4: MaxVio per layer', `Held-out tokens (${PB.qwen4.eval_tokens.toLocaleString('en-US')}). ${PB.qwen4.router.dead_total} dead and ${PB.qwen4.router.near_dead_total.toLocaleString('en-US')} near-dead experts over the ${PB.qwen4.layers} layers.`, '')}
      ${panel('p2-pb-ep', 'Simulated 8-GPU placement: max / mean GPU load', `Fitted on 64 calibration sequences, measured on held-out counts; bars start at 1.00 (perfect). The replica placements use ${PB.olmoe.ep.slots_per_gpu.rep_m_G} and ${PB.olmoe.ep.slots_per_gpu.rep_m_2G} (OLMoE) or ${PB.qwen4.ep.slots_per_gpu.rep_m_G} and ${PB.qwen4.ep.slots_per_gpu.rep_m_2G} (Qwen4) slots per GPU, not ${PB.olmoe.ep.slots_per_gpu.greedy} or ${PB.qwen4.ep.slots_per_gpu.greedy}.`, '')}
      ${panel('p2-pb-po', 'OLMoE: expert pruning, loss increase', 'Δ nats/token on all held-out tokens against the unpruned model. REAP-style is better than random at every share; frequency is a narrow win at 12.5% and worse than random at 25% and 50%.', '')}
      ${panel('p2-pb-pq', 'Qwen4 (FP8): expert pruning at 25%', `Δ nats/token on the first ${PB.qwen4.prune.eval_sequences} held-out sequences (${PB.qwen4.prune.eval_tokens.toLocaleString('en-US')} tokens, unpruned loss ${PB.qwen4.prune.base_nll.toFixed(4)}): compare only with each other. Frequency is best here: the opposite order to OLMoE. One calibration set, one share.`, 'An observation, not a finding: see the confound in the next two charts.')}
      ${panel('p2-pb-mass', 'Routing mass removed at 25% (held-out counts)', 'Mean over layers of the share of expert assignments that go to the removed experts. The REAP-style score is a per-token mean and ignores usage frequency: on Qwen4 it removes about five times more routing mass than the frequency rule. This confound has to be ruled out before the ordering is put down to FP8 noise.', '')}
      ${panel('p2-pb-nd', 'Removed experts that are near-dead at 25%', 'Share of the removed experts with under 10% of the layer mean count on held-out text. OLMoE has none.', '')}
    </div>`);
  const sa = ['bal-bias', 'bal-aux-1e-3'], sarms = SB.order;
  const shName = { 'bal-bias': ['sign bias', '(baseline)'], 'bal-aux-1e-3': ['softmax + aux', '(baseline)'], 'sh-quantile-lag': ['quantile', 'lagged'], 'sh-quantile': ['quantile', 'oracle'], 'sh-quantile-ema': ['oracle', '+ EMA'],
    'sh-linear-bias': ['linear', 'γ 3e-3'], 'sh-linear-bias-g1e-3': ['linear', 'γ 1e-3'], 'sh-aux-sigmoid': ['sigmoid', '+ aux'], 'sh-zloss-softmax': ['softmax', '+ z-loss'], 'sh-forced-even': ['forced-even', '(control)'] };
  const shSeeds = n => SB.baselines[n] ? SB.baselines[n].seeds : SB.arms[n].seeds;
  const allSh = [...sa, ...sarms];
  catChart('p2-sh-mv', { kind: 'bars', twoLine: true, w: 700, cats: [...allSh, 'sh-forced-even'].map(n => shName[n]), series: [0, 1].map(s => ({ name: 'seed ' + s, cls: 's' + s, vals: [...allSh.map(n => shSeeds(n)[s].maxvio), s ? null : SB.forced_even.maxvio] })), ymin: 0, h: 300, yfmt: v => v.toFixed(1), labels: v => v.toFixed(2), valfmt: v => v.toFixed(3), aria: 'MaxVio at the end of training for each balancer, two seeds', m: { l: 40 } });
  catChart('p2-sh-dv', { kind: 'bars', twoLine: true, w: 700, cats: sarms.map(n => shName[n]), series: [0, 1].map(s => ({ name: 'seed ' + s, cls: 's' + s, vals: sarms.map(n => SB.arms[n].vs['bal-bias'].dval[s]) })), ymin: -0.1, ymax: 0.25, hlines: [{ y: TH, label: '0.09' }], h: 300, yfmt: v => v.toFixed(2), labels: v => sgn(v, 2), valfmt: v => sgn(v, 3), aria: 'Change in validation loss against sign bias for each balancer, two seeds', m: { l: 44 } });
  const mArms = [['AdamW', 'lr 2e-3'], ['Muon', 'lr 2e-3'], ['Muon', 'lr 1e-3']];
  const mSeed = (s, f) => [MU.baseline.seeds[s][f], MU.arms['lr2e-3'].seeds[s][f], MU.arms['lr1e-3'].seeds[s][f]];
  catChart('p2-mu-val', { kind: 'bars', twoLine: true, cats: mArms, series: [0, 1].map(s => ({ name: 'seed ' + s, cls: 's' + s, vals: mSeed(s, 'val') })), ymin: 4.0, ymax: 4.8, base: 4.0, h: 280, yfmt: v => v.toFixed(1), labels: v => v.toFixed(2), valfmt: v => v.toFixed(3), aria: 'Validation loss, AdamW and Muon, two seeds, axis starting at 4.0', m: { l: 40 } });
  catChart('p2-mu-mv', { kind: 'bars', twoLine: true, cats: mArms, series: [0, 1].map(s => ({ name: 'seed ' + s, cls: 's' + s, vals: mSeed(s, 'maxvio') })), ymin: 0, h: 280, yfmt: v => v.toFixed(1), labels: v => v.toFixed(2), valfmt: v => v.toFixed(3), aria: 'MaxVio at the end of training, AdamW and Muon, two seeds', m: { l: 40 } });
  const dpE = [16, 64, 256], dpB = [['loop', 'c5'], ['bmm', 'c0'], ['gmm', 'c3']];
  const dpS = r => dpB.map(([b, cls]) => ({ name: b, cls, vals: dpE.map(E => DPD.tok_s_m[`${r}_${E}_${b}`] == null ? null : DPD.tok_s_m[`${r}_${E}_${b}`]) }));
  catChart('p2-dp-b', { kind: 'bars', cats: dpE.map(E => `E = ${E}`), series: dpS('balanced'), ymin: 0, ymax: 6, h: 260, yfmt: v => v.toFixed(0), labels: v => v.toFixed(1), valfmt: v => v.toFixed(2) + 'M tok/s', aria: 'Layer throughput by backend and expert count, balanced routing', m: { l: 36 } });
  catChart('p2-dp-c', { kind: 'bars', cats: dpE.map(E => `E = ${E}`), series: dpS('collapsed'), ymin: 0, ymax: 6, h: 260, yfmt: v => v.toFixed(0), labels: v => v.toFixed(1), valfmt: v => v.toFixed(2) + 'M tok/s', tabfmt: v => v.toFixed(2) + 'M tok/s', aria: 'Layer throughput by backend and expert count, collapsed routing (gmm hung at 64 and 256 experts)', m: { l: 36 } });
  const cfk = ['balanced_64', 'collapsed_64', 'balanced_256', 'collapsed_256'], cfn = k => k.replace('_', ' ').replace('balanced', 'balanced E =').replace('collapsed', 'collapsed E =');
  const cfc = ['c0', 'c4', 'c2', 'c3'];
  const cfCats = DPD.cf.curves.balanced_64.cf.map(x => 'cf ' + x);
  catChart('p2-dp-d', { kind: 'line', cats: cfCats, series: cfk.map((k, i) => ({ name: cfn(k), cls: cfc[i], shape: i % 2, vals: DPD.cf.curves[k].dropped.map(x => 100 * x) })), ymin: 0, ymax: 100, h: 280, yfmt: v => v + '%', valfmt: v => v.toFixed(1) + '%', aria: 'Share of assignments dropped by capacity factor', m: { l: 40 } });
  catChart('p2-dp-s', { kind: 'line', cats: cfCats, series: cfk.map((k, i) => ({ name: cfn(k), cls: cfc[i], shape: i % 2, vals: DPD.cf.curves[k].step_ratio })), ymin: 0, ymax: 1.3, hlines: [{ y: 1, label: 'dropless' }], h: 280, yfmt: v => v.toFixed(1), valfmt: v => v.toFixed(2) + '× dropless', aria: 'bmm step time against dropless by capacity factor', m: { l: 40 } });
  const pbL = n => Array.from({ length: PB[n].layers }, (_, i) => String(i));
  catChart('p2-pb-mo', { kind: 'line', cats: pbL('olmoe'), series: [{ name: 'MaxVio', cls: 's0', shape: 0, vals: PB.olmoe.router.maxvio }], ymin: 0, h: 240, yfmt: v => v.toFixed(1), valfmt: v => v.toFixed(2), aria: 'OLMoE MaxVio per layer', m: { l: 36 } });
  catChart('p2-pb-mq', { kind: 'line', cats: pbL('qwen4'), series: [{ name: 'MaxVio', cls: 's1', shape: 1, vals: PB.qwen4.router.maxvio }], ymin: 0, h: 240, yfmt: v => v.toFixed(0), valfmt: v => v.toFixed(2), aria: 'Qwen4 MaxVio per layer', m: { l: 36 } });
  const epk = [['inorder', 'in order'], ['greedy', 'greedy'], ['rep_m_G', 'greedy + replicas (m = G)'], ['rep_m_2G', 'greedy + replicas (m = 2G)'], ['greedy_oracle', 'oracle']];
  catChart('p2-pb-ep', { kind: 'bars', twoLine: true, cats: ['in order', 'greedy', ['greedy +', 'replicas G'], ['greedy +', 'replicas 2G'], 'oracle'], series: [['olmoe', 'OLMoE', 'c0'], ['qwen4', 'Qwen4 (FP8)', 'c3']].map(([n, nm, cls]) => ({ name: nm, cls, vals: epk.map(([k]) => PB[n].ep[k].mean) })), ymin: 1, ymax: 1.4, base: 1, h: 280, yfmt: v => v.toFixed(2), labels: v => v.toFixed(2), valfmt: v => v.toFixed(3), aria: 'Simulated 8-GPU max over mean load by placement, OLMoE and Qwen4', m: { l: 40 } });
  const pr = (n, k) => Object.values(PB[n].prune.rows).map(r => r[k]);
  catChart('p2-pb-po', { kind: 'bars', cats: Object.values(PB.olmoe.prune.rows).map(r => `${100 * r.frac}%`), series: [{ name: 'REAP-style', cls: 'c0', vals: pr('olmoe', 'reap') }, { name: 'frequency', cls: 'c3', vals: pr('olmoe', 'frequency') }, { name: 'random (mean of 3)', cls: 'c5', vals: pr('olmoe', 'random_mean') }], ymin: 0, h: 280, yfmt: v => v.toFixed(1), labels: v => v.toFixed(2), valfmt: v => v.toFixed(4), aria: 'OLMoE loss increase after pruning 12.5, 25 and 50 percent of experts', m: { l: 36 } });
  catChart('p2-pb-pq', { kind: 'bars', cats: Object.values(PB.qwen4.prune.rows).map(r => `${100 * r.frac}%`), series: [{ name: 'REAP-style', cls: 'c0', vals: pr('qwen4', 'reap') }, { name: 'frequency', cls: 'c3', vals: pr('qwen4', 'frequency') }, { name: 'random (mean of 3)', cls: 'c5', vals: pr('qwen4', 'random_mean') }], ymin: 0, h: 280, yfmt: v => v.toFixed(2), labels: v => v.toFixed(3), valfmt: v => v.toFixed(4), aria: 'Qwen4 loss increase after pruning 25 percent of experts', m: { l: 40 } });
  const at25 = n => PB[n].prune.rows.p250.removed;
  catChart('p2-pb-mass', { kind: 'bars', cats: ['OLMoE', 'Qwen4 (FP8)'], series: [{ name: 'frequency rule', cls: 'c3', vals: ['olmoe', 'qwen4'].map(n => 100 * at25(n).frequency.mass_held_mean) }, { name: 'REAP-style rule', cls: 'c0', vals: ['olmoe', 'qwen4'].map(n => 100 * at25(n).reap.mass_held_mean) }], ymin: 0, h: 260, yfmt: v => v + '%', labels: v => v.toFixed(1) + '%', valfmt: v => v.toFixed(2) + '%', aria: 'Routing mass removed by each pruning rule at 25 percent, held-out counts', m: { l: 40 } });
  catChart('p2-pb-nd', { kind: 'bars', cats: ['OLMoE', 'Qwen4 (FP8)'], series: [{ name: 'frequency rule', cls: 'c3', vals: ['olmoe', 'qwen4'].map(n => 100 * at25(n).frequency.near_dead_share) }, { name: 'REAP-style rule', cls: 'c0', vals: ['olmoe', 'qwen4'].map(n => 100 * at25(n).reap.near_dead_share) }], ymin: 0, ymax: 100, h: 260, yfmt: v => v + '%', labels: v => v.toFixed(0) + '%', valfmt: v => v.toFixed(1) + '%', aria: 'Share of removed experts that are near-dead, by pruning rule at 25 percent', m: { l: 40 } });

  /* ---- phase-2c: seed noise and seeds needed, Sinkhorn (#12), deletion tuning (#13); data from P.noise, P.sinkhorn, P.deletion */
  const NZ = P.noise, SK = P.sinkhorn, DL = P.deletion, n30 = NZ.summary.horizon30m, n50 = NZ.summary.horizon50m;
  const fx = (v, d) => (+v).toFixed(d), usd = v => '$' + fx(v, 2);
  host.querySelector('.p2-sb').insertAdjacentHTML('afterend', `
    <h3 class="p2-h" id="p2-nz-h">Why so many results are inconclusive</h3>
    <p class="lede" style="margin-bottom:14px">Most rows of the scoreboard say <i>inconclusive</i>. That is what the data allows, not a polite way of saying no effect. From the ${NZ.summary.all.n} arms that were run with two seeds, the per-run noise in final validation loss is <b>${fx(NZ.sigma, 3)}</b> (pooled over ${n30.n} same-recipe pairs at 30M tokens; ${fx(n30.rel_se * 100, 0)}% relative uncertainty in that estimate: a crude figure from few pairs). Most technique effects in this repo are a few hundredths.</p>
    <div class="grid2">
      ${panel('p2-nz-hist', 'How far apart two seeds land', `Absolute difference in final validation loss between seed 0 and seed 1 of the same recipe, ${n30.n} pairs at 30M tokens, in bins of 0.02. Only ${n30.over_thresh} pair exceeds the 0.09 the pass rule asks for.`, '')}
      ${panel('p2-nz-pw', 'How often the rule would pass a real effect', `Model, not a measurement: if two independent runs differ by the true gap and each per-seed difference has SD ${fx(NZ.delta_sd, 3)}, this is the chance that both seeds clear 0.09 in the right direction.`, `A real gap of 0.05 passes about ${fx(100 * NZ.rule_power['0p05'], 0)} times in 100; the rule is strict on purpose.`)}
    </div>
    <div class="panel"><h4>Seeds per arm to resolve each comparison</h4><div class="sub">Estimate: n ≈ 2 (2.8 σ / Δ)² for 80% power and a two-sided 5% level, with σ = ${fx(NZ.sigma, 3)} and Δ the observed mean of the two per-seed differences. Assumes the decision is a test on the mean difference, not the repo's pass rule (|Δ| > 0.09 on every seed, same sign), and independent, equal, normal noise with a true gap equal to the observed one; a log axis. The vertical line is the two seeds used. Bars at or under it need no more than two seeds under such a test; cost is both arms at $${fx(NZ.usd_per_run, 2)} per run (the logged mean for a 30M-token H100 run is $${fx(NZ.logged_usd_per_run_h100_30m, 2)}).</div><div class="p2-leg" id="p2-nz-n-lg"></div><div class="chart p2-chart" id="p2-nz-n"></div>
      <p class="p2-cap">${NZ.resolved_with_two} of ${NZ.comparisons.length} comparisons need no more than two seeds per arm under a mean-difference test; ${NZ.two_seed_resolved_by_rule} of them are already wins or losses under the pass rule and ${NZ.two_seed_inconclusive} are still inconclusive. ${NZ.needed_over_two} need more. Sizing from a two-seed mean is unstable and optimistic, so prefer margin-based sizing. Gaps near zero need hundreds of seeds: that is an equivalence question, not a seeds question.</p></div>
    <div class="obs"><aside class="note"><b>What would resolve it</b>More seeds (the chart gives the count); paired runs with the same seed and data order, whose benefit was not measured here; bigger models and longer runs; and equivalence margins instead of "no difference": ruling out a gap of 0.09 needs about ${fx(NZ.margins['0p09'], 0)} seeds per arm, 0.05 about ${fx(NZ.margins['0p05'], 0)}, 0.03 about ${fx(NZ.margins['0p03'], 0)}. The ${n50.n} pairs at 50M tokens (dense and continued runs) are much tighter, ${fx(n50.sd, 4)}, and are kept out of this estimate.</aside></div>`);
  /* ---- seed wave (docs/PREREGISTRATION_seedwave.md): Welch 95% interval over 5 seeds; data from P.seedwave */
  const SW = P.seedwave, swDone = SW.comparisons.filter(c => c.verdict !== 'not run'), swNot = SW.comparisons.filter(c => c.verdict === 'not run');
  const swName = c => `${c.arm} vs ${c.baseline}`, swV = c => c.verdict === 'effect' ? (c.mean_delta < 0 ? 'wins' : 'loses') : 'inconclusive';
  $('#p2-nz-n').closest('.panel').nextElementSibling.insertAdjacentHTML('afterend', `
    <h3 class="p2-h" id="p2-sw-h">Seed wave: five seeds for the pre-registered comparisons</h3>
    <p class="lede" style="margin-bottom:14px">The analysis was written down before the runs (<a href="https://github.com/sourav-dhar/moe-lab/blob/main/docs/PREREGISTRATION_seedwave.md">pre-registration</a>): the Welch 95% interval of <i>arm minus baseline</i> in final validation loss over 5 seeds each. <b>effect</b> means the interval excludes 0; <b>inconclusive</b> means it does not. <b>${SW.runs_done} of the ${SW.runs_planned} planned runs were run</b>; ${SW.runs_not_run} were not (listed below). Pre-registered; 5 seeds.</p>
    <ul class="p2-vl">${P.scoreboard.filter(r => r.id.startsWith('seedwave-')).map(r => `<li>${chip(r.verdict)} ${esc(r.question)} <span class="mono">${esc(r.headline)}</span></li>`).join('')}</ul>
    ${panel('p2-sw-f', 'Difference in final validation loss, arm minus baseline', `Mean of 5 seeds each with its Welch 95% interval. The grey band is ±${SW.half}, the margin for 'no effect larger than ${SW.half}'. Right of zero = the arm has the higher (worse) loss.`, `No completed interval lies inside the band, so equivalence was not shown for any comparison: ${SW.equivalence_reached ? 'one or more did' : 'none did'}. Observed gaps may be inflated because these comparisons were chosen after two seeds looked largest.`)}
    <div class="obs"><aside class="note"><b>Not run (${SW.runs_not_run} of ${SW.runs_planned} runs)</b>${swNot.map(c => '<code>' + esc(c.arm) + '</code>').join(', ')}. They have no seed-wave result and their two-seed verdicts stand. The first stage (${SW.batch1.runs} runs) was stopped by the pre-registered budget guard (credits used ${fx(SW.cost.credits_used, 2)} of the ${fx(SW.cost.stop_line, 2)} stop line; billed $${fx(SW.cost.billed_usd, 2)}) after two batches (${SW.cost.cancelled_runs} runs, about $${SW.cost.cancelled_credit_about} of credit) were cancelled by local tooling errors; that spend is not recorded in any result file. A second stage ran the ${SW.batch2.runs} shared-expert runs (${SW.batch2.h200_runs.length} of them on an H200, the rest on an H100). The ${SW.cost.runs} runs that finished cost ${usd(SW.cost.cost_usd)} as logged (${fx(SW.cost.gpu_hours, 2)} GPU-hours; ${usd(SW.batch1.cost_usd)} for the first stage and ${usd(SW.batch2.cost_usd)} for the second); Modal's billing is the source of truth. <code>seed</code> changes the initialisation only: all five seeds share the data order. Throughput is not comparable across these runs.</aside></div>`);
  { const h = $('#p2-sw-f'), rows = swDone, W = 540, rh = 40, m = { l: 140, r: 54, t: 8, b: 40 }, H = m.t + m.b + rh * rows.length, x0 = -0.14, x1 = 0.12;
    const X = v => m.l + (W - m.l - m.r) * (v - x0) / (x1 - x0), svg = svgOf(h, W, H, 'Forest plot: difference in final validation loss, arm minus baseline, mean and Welch 95% interval over 5 seeds, six pre-registered comparisons');
    svg.style.minWidth = '0';   /* fits a phone without sideways scrolling */
    el('rect', { x: X(-SW.half), y: m.t, width: X(SW.half) - X(-SW.half), height: H - m.t - m.b, class: 'p2-band' }, svg);
    [-0.1, -0.05, 0, 0.05, 0.1].forEach(v => { el('line', { x1: X(v), x2: X(v), y1: m.t, y2: H - m.b, class: v === 0 ? 'p2-zero' : 'gl' }, svg); txt(svg, X(v), H - m.b + 14, sgn(v, 2).replace('+0.00', '0').replace('−0.00', '0'), { 'text-anchor': 'middle' }); });
    txt(svg, X(0), H - 6, 'arm minus baseline (final validation loss)', { 'text-anchor': 'middle' });
    rows.forEach((c, i) => { const y = m.t + i * rh + rh / 2, v = swV(c), cls = v === 'wins' ? 'c2' : v === 'loses' ? 'c3' : 'c5';
      txt(svg, m.l - 8, y - 6, c.arm, { 'text-anchor': 'end' }); txt(svg, m.l - 8, y + 13, 'vs ' + c.baseline, { 'text-anchor': 'end', 'font-style': 'italic' });
      el('line', { x1: X(c.ci_lo), x2: X(c.ci_hi), y1: y, y2: y, class: 'p2-link', style: 'stroke:var(--p2-' + cls + ');stroke-width:3' }, svg);
      [c.ci_lo, c.ci_hi].forEach(e => el('line', { x1: X(e), x2: X(e), y1: y - 6, y2: y + 6, style: 'stroke:var(--p2-' + cls + ');stroke-width:2' }, svg));
      const tip = `${swName(c)}: ${sgn(c.mean_delta, 3)} [${sgn(c.ci_lo, 3)}, ${sgn(c.ci_hi, 3)}], ${c.verdict}; two-seed rule: ${c.two_seed_rule} (${c.two_seed_dval.map(x => sgn(x, 3)).join(', ')})`;
      const mk = c.verdict === 'effect' ? mark(svg, 1, X(c.mean_delta), y, cls, 6, tip) : mark(svg, 0, X(c.mean_delta), y, cls + ' p2-hollow', 5, tip);
      txt(svg, W - 4, y + 4, v === 'inconclusive' ? '' : v, { 'text-anchor': 'end', class: 'p2-v ' + v }); });
    dataTable(h, 'Seed wave: arm minus baseline in final validation loss, 5 seeds each, Welch 95% interval', ['arm vs baseline', 'mean difference', '95% interval', 'verdict', 'two-seed rule (seed 0, seed 1)'],
      SW.comparisons.map(c => [swName(c), c.verdict === 'not run' ? '—' : sgn(c.mean_delta, 3), c.verdict === 'not run' ? '—' : `[${sgn(c.ci_lo, 3)}, ${sgn(c.ci_hi, 3)}]`, c.verdict === 'not run' ? 'not run' : c.verdict, `${c.two_seed_rule} (${c.two_seed_dval.map(x => sgn(x, 3)).join(', ')})`]));
    $('#p2-sw-f-lg').innerHTML = '<span><svg width="14" height="14" aria-hidden="true"><path d="M7 1L13 7L7 13L1 7Z" class="c2"/></svg>effect, lower loss (wins)</span><span><svg width="14" height="14" aria-hidden="true"><path d="M7 1L13 7L7 13L1 7Z" class="c3"/></svg>effect, higher loss (loses)</span><span><svg width="14" height="14" aria-hidden="true"><circle cx="7" cy="7" r="5" class="c5" fill="none" stroke="var(--p2-c5)" stroke-width="2.4"/></svg>inconclusive (interval includes 0)</span><span><svg width="14" height="12" aria-hidden="true"><rect width="14" height="12" style="fill:color-mix(in srgb, var(--accent) 16%, transparent);stroke:var(--ink-2);stroke-width:.6"/></svg>±' + SW.half + ' margin</span>';
  }
  host.insertAdjacentHTML('beforeend', `
    <h3 class="p2-h" id="p2-sk-h">Sinkhorn routing (#12)</h3>
    <p class="lede" style="margin-bottom:14px">Sinkhorn balanced assignment (${SK.iters} iterations, softmax scores) evens out expert load during training with no auxiliary loss. <b>The training-time selection is non-causal: it sees the whole batch, future tokens included, and is never used at inference.</b> The deployed router is plain top-k, measured here on ${SK.evalpath.tokens.toLocaleString('en-US')} held-out tokens (${esc(SK.evalpath.gpu)}). Two training runs, ${usd(SK.cost.cost_usd)} as logged; the follow-up jobs record no cost.</p>
    ${verdictList('#12')}
    <div class="grid2">
      ${panel('p2-sk-mv', 'MaxVio: the router trained with, and the router that serves', 'Layer-averaged MaxVio (lower is more even). The Sinkhorn selection used in training reaches about 0.5; the plain top-k router that is deployed is worse than the aux-loss baseline on both seeds, and leaves experts dead.', 'Dead experts on the eval path: Sinkhorn 4 and 2, softmax + aux 0 and 0.')}
      ${panel('p2-sk-dv', 'Δ validation loss', 'Against the baseline of the same seed. Dashed line = 0.09. Against softmax + aux the seeds disagree in sign; against sign bias seed 1 is under 0.09, and the comparison also changes the score function (softmax against sigmoid).', '')}
      ${panel('p2-sk-ab', 'Step time, 8 iterations over 0 (same host)', 'Three alternating repeats of 100 steps on one H100, random tokens, untrained router. Below 1 = the 8-iteration step was shorter. It says nothing about trained-router speed.', 'No slowdown was measured; this replaces the earlier no-overhead statement.')}
      ${panel('p2-sk-gap', 'Validation minus training loss', 'Sinkhorn trains with one router and is validated with another, so its train loss is not comparable with the baselines.', '')}
    </div>
    <h3 class="p2-h" id="p2-dl-h">Deletion tuning on an MoE (#13)</h3>
    <p class="lede" style="margin-bottom:14px">A trainable mask on the expert weights (deletion tuning) against one-shot deletion and against training the weights, on unseen WikiText-103 text (${esc(DL.license)}; statistics only), one trained checkpoint (${DL.layers} layers, ${DL.experts} experts, top-${DL.top_k}), ${DL.steps} steps on one ${esc(DL.gpu)}. <b>Every arm is one seed</b>: by the pass rule each is <i>inconclusive (one seed)</i>, although the effect sizes are far above 0.09; they are large but unreplicated. The arms used different learning rates, so the bars do not rank the methods. The first run (v1) tuned on data the checkpoint had already seen in pretraining; it is a superseded, flawed design. The mask-lr 5e-4 arm at eta 1/32 was not run for lack of budget; cost not recorded.</p>
    ${verdictList('#13')}
    <div class="grid2">
      ${panel('p2-dl-d', 'Change in loss against the base model', 'Negative is better. Target = WikiText-103 held-out, off-domain = FineWeb-Edu held-out. One seed each. Every trained arm gains on the target and loses off-domain.', 'One-shot deletion moves neither loss by more than 0.003.')}
      ${panel('p2-dl-t', 'Target loss during tuning', 'Hard-mask (or trained) evaluation every 100 steps. Deletion tuning stops moving after about 100 to 200 steps; the trained arms are still improving at step 400.', '')}
      ${panel('p2-dl-s', 'Share of mask logits still trainable', 'Fraction of logits in the band where the sharpened sigmoid still passes a gradient, by step. The sharpening schedule freezes the mask early.', 'From 1.00 to 0.011 by step 100 at eta 1/32.')}
      ${panel('p2-dl-v1', 'v1 (seen data, superseded): change in target loss', `The first design tuned on text the checkpoint had mostly trained on (${esc(DL.v1.topic)} slice, 3% deletion). It plateaued at a tiny gain: a flawed design, not evidence about deletion tuning.`, '')}
    </div>`);
  /* ---- expert choice (#11) and ReMoE (#15): data from P.expert_choice, P.remoe and the run curves in data.js */
  const EXC = P.expert_choice, RMX = P.remoe, ecp = EXC.pairs, ecr = EXC.runs;
  host.insertAdjacentHTML('beforeend', `
    <h3 class="p2-h" id="p2-ec-h">Expert-choice routing (#11)</h3>
    <p class="lede" style="margin-bottom:14px">Every expert takes its top-c tokens of the micro-batch, so load is exactly even with no balancing loss. <b>The training selection is non-causal</b> (a token's experts depend on later tokens of the batch); the validation loss is the causal evaluation path, plain token-choice top-k of the same scores. Eight runs (${usd(P.cost.expert_choice.cost_usd)} as logged, all H100, three Modal workspaces across the wave). The expert-choice arms use raw gates, so the matched controls are token choice with raw gates; <b>the gate convention alone loses</b> (seed 1 clears the 0.09 line by only ${(ecp.gate_k8_vs_aux.dval[1] - TH).toFixed(3)}), and the checkpoint measurements of the train and evaluation routing were <b>not run</b>.</p>
    ${verdictList('#11')}
    <div class="grid2">
      ${panel('p2-ec-dv', 'Δ validation loss', 'Seed 0 and seed 1. Dashed lines = ±0.09. The two selection comparisons are lower on both seeds but under 0.09; the gate convention alone (raw against renormalised gates, the same top-8 token choice) is above 0.09 on both, seed 1 only just.', 'Inconclusive, inconclusive, loses.')}
      ${panel('p2-ec-gap', 'Validation minus training loss', 'Descriptive, not a pre-declared metric. The expert-choice training loss uses the non-causal selection; the controls train and evaluate with the same router. The measurement that would show the mismatch directly (leaky against causal loss) was not run.', '')}
    </div>
    <h3 class="p2-h" id="p2-rm-h">ReMoE: ReLU routing (#15)</h3>
    <p class="lede" style="margin-bottom:14px">ReLU gates with a controller that holds the share of closed gates at ${RMX.target.toFixed(3)} (top-8 of 64 on average). Two runs (${usd(P.cost.remoe.cost_usd)} as logged). <b>The loss row is inconclusive: both gaps are under 0.09, and the sparsity target was also missed on seed 0</b> (last-third sparsity ${RMX.seeds[0].sparsity_last_third.toFixed(3)} and ${RMX.seeds[1].sparsity_last_third.toFixed(3)} against the ${RMX.target.toFixed(3)} ± 0.05 band); the controller's coefficient reached its floor on both seeds, and the load is far less even than with sign bias.</p>
    ${verdictList('#15')}
    <div class="grid2">
      ${panel('p2-rm-sp', 'Share of closed gates over training', `Averaged over the 12 ReLU layers. The dashed line is the ${RMX.target} target. Sparsity crossed it at ${(RMX.seeds[0].first_over_target_tokens / 1e6).toFixed(1)}M and ${(RMX.seeds[1].first_over_target_tokens / 1e6).toFixed(1)}M tokens and stayed above it; the coefficient λ was at its floor of 1e-30 from ${(RMX.seeds[0].lambda_floor_first_tokens / 1e6).toFixed(1)}M tokens on both seeds, so the controller could no longer act.`, '')}
      ${panel('p2-rm-layer', 'Active experts per token, by layer', `Mean of the last 20 logs. The controller sees only the all-layer average: layer 0 stays near dense while the middle layers of seed 0 are almost closed (layer 5: ${(100 * RMX.seeds[0].layer_zero_tok[5]).toFixed(0)}% of tokens get no expert). The dashed line is the top-8 reference.`, '')}
    </div>`);
  { /* histogram of |seed gap| at 30M tokens */
    const ds = NZ.pairs.filter(p => p.tokens_m < 40).map(p => Math.abs(p.d)), bins = [0, .02, .04, .06, .08, .1];
    const cnt = bins.slice(0, -1).map((b, i) => ds.filter(d => d >= b && d < bins[i + 1]).length);
    catChart('p2-nz-hist', { kind: 'bars', cats: bins.slice(0, -1).map((b, i) => `${fx(b, 2)}–${fx(bins[i + 1], 2)}`), series: [{ name: 'pairs', cls: 'c0', vals: cnt }], ymin: 0, ymax: 14, yn: 7, h: 240, yfmt: v => v.toFixed(0), labels: v => v.toFixed(0), valfmt: v => v + ' pairs', tabfmt: v => v + ' pairs', aria: 'Number of seed pairs by absolute difference in final validation loss', m: { l: 36 } });
    const gaps = ['0p03', '0p05', '0p09', '0p15', '0p3'];
    catChart('p2-nz-pw', { kind: 'bars', cats: ['0.03', '0.05', '0.09', '0.15', '0.30'], series: [{ name: 'chance both seeds clear 0.09', cls: 'c3', vals: gaps.map(g => 100 * NZ.rule_power[g]) }], ymin: 0, ymax: 100, h: 240, yfmt: v => v + '%', labels: v => v.toFixed(0) + '%', valfmt: v => v.toFixed(1) + '%', aria: 'Chance that both seeds pass the pass rule by true gap', m: { l: 40 } });
  }
  { /* seeds needed, log axis, one bar per comparison; verdict is text and shape as well as colour */
    const h = $('#p2-nz-n'), rows = NZ.comparisons, W = 700, rh = 22, m = { l: 230, r: 120, t: 6, b: 34 }, H = m.t + m.b + rh * rows.length, lo = 0, hi = Math.log10(2000);
    const X = v => m.l + (W - m.l - m.r) * (Math.log10(Math.max(v, 1)) - lo) / (hi - lo);
    const svg = svgOf(h, W, H, 'Estimated seeds per arm needed to resolve each headline comparison, log scale, against the two seeds used');
    [1, 2, 5, 10, 50, 100, 500, 2000].forEach(v => { el('line', { x1: X(v), x2: X(v), y1: m.t, y2: H - m.b, class: v === 2 ? 'p2-zero' : 'gl' }, svg); txt(svg, X(v), H - m.b + 14, String(v), { 'text-anchor': 'middle' }); });
    txt(svg, m.l, H - 6, 'estimated seeds per arm (log scale); the line at 2 is what was run', { 'text-anchor': 'start' });
    rows.forEach((r, i) => { const y = m.t + i * rh + rh / 2;
      txt(svg, m.l - 8, y + 4, r.label, { 'text-anchor': 'end' });
      const rc = el('rect', { x: X(1), y: y - 6, width: Math.max(1, X(r.n_est) - X(1)), height: 12, class: 'p2-bar ' + (r.seeds_per_arm <= 2 ? 'c0' : 'c3') }, svg);
      const t = el('title', {}, rc); t.textContent = `${r.label}: mean Δ ${sgn(r.mean, 3)}, about ${fx(r.n_est, 1)} seeds per arm, ${r.runs_total} runs, ${usd(r.cost_usd)}`;
      txt(svg, X(r.n_est) + 6, y + 4, `${r.seeds_per_arm} · ${usd(r.cost_usd)}`, { 'text-anchor': 'start', class: 'p2-val' });
      txt(svg, W - 4, y + 4, r.verdict === 'inconclusive' ? '' : r.verdict, { 'text-anchor': 'end', class: 'p2-v ' + r.verdict }); });
    dataTable(h, 'Estimated seeds per arm to resolve each comparison (80% power, two-sided 5%)', ['comparison', 'Δval seed 0', 'Δval seed 1', 'mean Δ', 'verdict', 'seeds per arm', 'runs, both arms', 'cost'],
      rows.map(r => [r.label, sgn(r.dval[0], 3), sgn(r.dval[1], 3), sgn(r.mean, 3), r.verdict, `${r.seeds_per_arm} (n ≈ ${fx(r.n_est, 1)})`, String(r.runs_total), usd(r.cost_usd)]));
    $('#p2-nz-n-lg').innerHTML = '<span><svg width="14" height="12" aria-hidden="true"><rect width="14" height="12" rx="2" class="p2-bar c0"/></svg>no more than two seeds (mean-difference test)</span><span><svg width="14" height="12" aria-hidden="true"><rect width="14" height="12" rx="2" class="p2-bar c3"/></svg>more than two needed</span>';
  }
  { const ev = SK.evalpath.models, bs = SK.baselines.aux, ss = SK.seeds;
    catChart('p2-sk-mv', { kind: 'bars', twoLine: true, cats: [['Sinkhorn', 'seed 0'], ['Sinkhorn', 'seed 1'], ['softmax + aux', 'seed 0'], ['softmax + aux', 'seed 1']], series: [
      { name: 'training path (Sinkhorn selection; aux: same router)', cls: 'c0', vals: [ss[0].maxvio, ss[1].maxvio, bs[0].maxvio, bs[1].maxvio] },
      { name: 'eval path (plain top-k, deployed)', cls: 'c3', vals: ['rt-sinkhorn', 'rt-sinkhorn-s1', 'bal-aux-1e-3', 'bal-aux-1e-3-s1'].map(n => ev[n].maxvio_mean) }],
      ymin: 0, h: 280, yfmt: v => v.toFixed(1), labels: v => v.toFixed(2), valfmt: v => v.toFixed(3), aria: 'MaxVio on the training path and the eval path, Sinkhorn and softmax plus aux, two seeds', m: { l: 40 } });
    catChart('p2-sk-dv', { kind: 'bars', cats: ['vs softmax + aux', 'vs sign bias'], series: [0, 1].map(s => ({ name: 'seed ' + s, cls: 's' + s, vals: [SK.vs.aux.dval[s], SK.vs.bias.dval[s]] })), ymin: -0.1, ymax: 0.15, hlines: [{ y: TH, label: '0.09' }], h: 280, yfmt: v => v.toFixed(2), labels: v => sgn(v, 3), valfmt: v => sgn(v, 3), aria: 'Change in validation loss of Sinkhorn against two baselines, two seeds', m: { l: 44 } });
    catChart('p2-sk-ab', { kind: 'bars', cats: ['repeat 1', 'repeat 2', 'repeat 3'], series: [{ name: 'step time ratio', cls: 'c1', vals: SK.ab.ratio }], ymin: 0.6, ymax: 1.2, base: 1, h: 280, yfmt: v => v.toFixed(1), labels: v => v.toFixed(3), hlines: [{ y: 1, label: 'no change' }], valfmt: v => v.toFixed(3), aria: 'Step-time ratio with 8 Sinkhorn iterations over 0, three repeats', m: { l: 40 } });
    const gl = [['Sinkhorn', 'seed 0'], ['Sinkhorn', 'seed 1'], ['softmax + aux', 'seed 0'], ['softmax + aux', 'seed 1'], ['sign bias', 'seed 0'], ['sign bias', 'seed 1']], gr = [...ss, ...bs, ...SK.baselines.bias];
    catChart('p2-sk-gap', { kind: 'bars', twoLine: true, w: 700, cats: gl, series: [{ name: 'val − train', cls: 'c5', vals: gr.map(r => r.val_train_gap) }], ymin: 0, h: 260, yfmt: v => v.toFixed(2), labels: v => v.toFixed(3), valfmt: v => v.toFixed(3), aria: 'Validation minus training loss, Sinkhorn and two baselines', m: { l: 44 } });
  }
  { const A = DL.arms, ks = DL.order, nm = { wanda_e32: ['Wanda', 'η 1/32'], wanda_e2048: ['Wanda', 'η 1/2048'], reap_oneshot: ['REAP', 'one-shot'], dt_e32: ['DT', 'η 1/32'], dt_e2048: ['DT', 'η 1/2048'], reap_trained: ['REAP + ', 'trained'], fft: ['full', 'fine-tune'] };
    catChart('p2-dl-d', { kind: 'bars', twoLine: true, w: 700, cats: ks.map(k => nm[k]), series: [{ name: 'target (WikiText-103)', cls: 'c0', vals: ks.map(k => A[k].dtarget) }, { name: 'off-domain (FineWeb-Edu)', cls: 'c3', vals: ks.map(k => A[k].doff) }], ymin: -1.1, ymax: 0.7, base: 0, h: 300, yfmt: v => v.toFixed(1), labels: v => sgn(v, 2), valfmt: v => sgn(v, 4), aria: 'Change in target and off-domain loss against the base model for each deletion arm, one seed each', m: { l: 44 } });
    const steps = ['0', '100', '200', '300', '400'], tr = ['dt_e32', 'dt_e2048', 'reap_trained', 'fft'], cl = ['c0', 'c4', 'c2', 'c3'];
    catChart('p2-dl-t', { kind: 'line', cats: steps.map(x => 'step ' + x), series: tr.map((k, i) => ({ name: A[k].label, cls: cl[i], shape: i % 2, vals: steps.map(x => A[k].target_by_step[x]) })), ymin: 3.8, ymax: 5.0, h: 300, yfmt: v => v.toFixed(1), valfmt: v => v.toFixed(3), aria: 'Target loss at steps 0 to 400 for four tuned arms', m: { l: 40 } });
    catChart('p2-dl-s', { kind: 'line', cats: steps.map(x => 'step ' + x), series: ['dt_e32', 'dt_e2048'].map((k, i) => ({ name: A[k].label, cls: ['c0', 'c4'][i], shape: i, vals: steps.map(x => A[k].dynamics[x].share_trainable) })), ymin: 0, ymax: 1.05, h: 260, yfmt: v => v.toFixed(1), valfmt: v => v.toFixed(3), aria: 'Share of trainable mask logits by step', m: { l: 40 } });
    const v1 = DL.v1.arms, v1k = ['dt_routed', 'dt_blind', 'wanda_routed', 'expert_reap', 'fft'];
    catChart('p2-dl-v1', { kind: 'bars', twoLine: true, w: 700, cats: [['DT', 'routed'], ['DT', 'router-blind'], ['Wanda', 'routed'], ['REAP', 'experts'], ['full', 'fine-tune']], series: [{ name: 'target loss change (v1)', cls: 'c5', vals: v1k.map(k => v1[k].dtarget) }], ymin: -0.07, ymax: 0.03, base: 0, h: 260, yfmt: v => v.toFixed(2), labels: v => sgn(v, 3), valfmt: v => sgn(v, 4), aria: 'v1 change in target loss, seen data, superseded design', m: { l: 44 } });
  }
  { const nm = [['cf1', 'vs ctl-k8'], ['cf2', 'vs ctl-k16'], ['gate', 'ctl-k8 vs aux']], ks = ['cf1_vs_k8', 'cf2_vs_k16', 'gate_k8_vs_aux'];
    catChart('p2-ec-dv', { kind: 'bars', twoLine: true, cats: nm, series: [0, 1].map(sd => ({ name: 'seed ' + sd, cls: 's' + sd, vals: ks.map(k => ecp[k].dval[sd]) })), ymin: -0.15, ymax: 0.3, hlines: [{ y: TH, label: '0.09' }, { y: -TH, label: '−0.09' }], h: 280, yfmt: v => v.toFixed(2), labels: v => sgn(v, 3), valfmt: v => sgn(v, 3), aria: 'Change in validation loss: expert choice against its matched controls, and the gate convention alone, two seeds', m: { l: 44 } });
    const g = ['ec-cf1', 'ec-ctl-k8', 'ec-cf2', 'ec-ctl-k16'];
    catChart('p2-ec-gap', { kind: 'bars', cats: g.map(x => x.replace('ec-', '')), series: [0, 1].map(sd => ({ name: 'seed ' + sd, cls: 's' + sd, vals: g.map(x => ecr[x + (sd ? '-s1' : '')].val_train_gap) })), ymin: 0, h: 280, yfmt: v => v.toFixed(2), labels: v => v.toFixed(3), valfmt: v => v.toFixed(3), aria: 'Validation minus training loss for the expert-choice arms and their token-choice controls, two seeds', m: { l: 44 } });
  }
  { const rr = ['rt-relu', 'rt-relu-s1'].map(n => RUNS[n] && RUNS[n].curve);
    if (rr.every(Boolean) && rr[0].sparsity) {
      const ix = rr[0].tokens.map((_, i) => i).filter(i => i % 4 === 0 || i === rr[0].tokens.length - 1);
      catChart('p2-rm-sp', { kind: 'line', cats: ix.map(i => (rr[0].tokens[i] / 1e6).toFixed(0) + 'M'), series: rr.map((c, sd) => ({ name: 'seed ' + sd, cls: 's' + sd, shape: sd, vals: ix.map(i => c.sparsity[i]) })), ymin: 0.3, ymax: 1, hlines: [{ y: RMX.target, label: 'target 0.875' }], h: 280, yfmt: v => v.toFixed(1), valfmt: v => v.toFixed(3), aria: 'Share of closed gates over training for the two ReMoE runs against the 0.875 target', m: { l: 44 } }); }
    catChart('p2-rm-layer', { kind: 'bars', cats: RMX.seeds[0].layer_active.map((_, i) => String(i)), series: RMX.seeds.map((x, sd) => ({ name: 'seed ' + sd, cls: 's' + sd, vals: x.layer_active })), ymin: 0, hlines: [{ y: 8, label: 'top-8' }], h: 280, yfmt: v => v.toFixed(0), valfmt: v => v.toFixed(2), aria: 'Active experts per token in each ReLU layer, two seeds', m: { l: 44 }, ylabel: 'active experts' });
  }
}

function redrawAll() { CHARTS.forEach(c => c.draw()); }
function start() { bindData(); bindDerived();
  if (best) Object.assign(ctx, { best, bestLabel: lab(best), bestVal: RUNS[best].final_val, contVal: has('dense-cont') ? RUNS['dense-cont'].final_val : null });
  kpis(); seam(); balance(); grow(); inside(); place(); claims(); guide(); phase2(); document.dispatchEvent(new Event('moelab:ready')); }
hero();
if (window.MOELAB) start(); else window.MOELAB_START = start;
})();
