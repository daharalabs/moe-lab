/* moe-lab · editorial behaviour: reading progress, scroll-spy, staged reveal, count-up, video figures, explainers in view,
   and the deferred load of the data files (data.js is ~8.5 MB, so it is fetched on first need, not at first paint). */
(function () {
'use strict';
const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;
const $$ = (s, r = document) => Array.from(r.querySelectorAll(s));
const io = (fn, opt) => 'IntersectionObserver' in window ? new IntersectionObserver(fn, opt) : null;

/* ---- deferred data: on first need (the chapters are near, or the reader acts), with a late fallback ---- */
let started = false, loading = false;
const FILES = ['data.js', 'findings.js', 'learn.js', 'phase2.js'], LIMIT = 45000;
function loadFailed(what) {
  loading = false;
  let box = document.getElementById('data-status');
  if (!box) {
    box = document.createElement('div'); box.id = 'data-status'; box.className = 'data-status';
    box.setAttribute('role', 'status');
    const main = document.getElementById('main'); (main || document.body).insertBefore(box, (main || document.body).firstChild);
  }
  box.innerHTML = '';
  const msg = document.createElement('p'); msg.textContent = 'The chart data did not finish loading (' + what + '). The text of this page is complete; the charts need the data files.';
  const b = document.createElement('button'); b.type = 'button'; b.className = 'btn'; b.textContent = 'Try again';
  b.addEventListener('click', () => { box.remove(); loadData(true); });
  box.append(msg, b);
}
function loadData(retry) {
  if (loading || (started && !retry)) return;
  started = true; loading = true;
  let n = 0, failed = false;
  const timer = setTimeout(() => { if (!failed && n < FILES.length) { failed = true; loadFailed('timed out'); } }, LIMIT);
  FILES.forEach(f => {
    const s = document.createElement('script'); s.src = f + (retry ? '?retry=' + Date.now() : ''); s.async = false;
    s.onload = () => {
      if (failed || ++n < FILES.length) return;
      clearTimeout(timer); loading = false;
      if (window.MOELAB_START) window.MOELAB_START();
    };
    s.onerror = () => { if (failed) return; failed = true; clearTimeout(timer); loadFailed(f + ' could not be fetched'); s.remove(); };
    document.body.appendChild(s);
  });
}
const first = document.getElementById('seam');
const need = io(es => { if (es.some(e => e.isIntersecting)) { need.disconnect(); loadData(); } }, { rootMargin: '500px 0px' });
if (need && first) need.observe(first); else loadData();
['scroll', 'pointerdown', 'keydown', 'touchstart', 'hashchange'].forEach(t => addEventListener(t, () => loadData(), { once: true, passive: true }));
if (location.hash.length > 1) loadData();
setTimeout(() => loadData(), 25000);

/* ---- chart labels: on a narrow screen the SVG is scaled down, so raise the label size in viewBox units to keep ~11px on screen ---- */
function fitCharts() {
  $$('.chart, .p2-chart').forEach(h => {
    const svg = h.querySelector('svg'), vb = svg && svg.viewBox && svg.viewBox.baseVal; if (!vb || !vb.width) return;
    const k = svg.getBoundingClientRect().width / vb.width;
    if (k > 0 && k < 0.95) h.style.setProperty('--fs', (11 / k).toFixed(1) + 'px'); else h.style.removeProperty('--fs');
  });
}
let ft = 0; addEventListener('resize', () => { clearTimeout(ft); ft = setTimeout(fitCharts, 120); });
document.addEventListener('moelab:ready', () => { fitCharts(); setTimeout(fitCharts, 600); });
if (document.fonts && document.fonts.load) { document.fonts.load('500 24px "IBM Plex Sans"'); }

/* ---- reading progress hairline ---- */
const bar = document.querySelector('.progress i');
let tick = false;
function progress() {
  tick = false;
  const h = document.documentElement, max = h.scrollHeight - innerHeight;
  if (bar) bar.style.setProperty('--p', max > 0 ? Math.min(1, scrollY / max).toFixed(4) : 0);
}
addEventListener('scroll', () => { if (!tick) { tick = true; requestAnimationFrame(progress); } }, { passive: true });
progress();

/* ---- scroll-spy for the running header ---- */
const links = $$('nav.top a[href^="#"]');
const byId = new Map(links.map(a => [a.getAttribute('href').slice(1), a]));
const navWrap = document.querySelector('nav.top .links');
const spy = io(es => es.forEach(e => {
  if (!e.isIntersecting) return;
  links.forEach(a => a.removeAttribute('aria-current'));
  const a = byId.get(e.target.id);
  if (!a) { if (navWrap) navWrap.scrollTo({ left: 0, behavior: reduce ? 'auto' : 'smooth' }); return; }
  a.setAttribute('aria-current', 'true');
  if (navWrap && navWrap.scrollWidth > navWrap.clientWidth) navWrap.scrollTo({ left: Math.max(0, a.offsetLeft - 120), behavior: reduce ? 'auto' : 'smooth' });
}), { rootMargin: '-40% 0px -55% 0px' });
if (spy) { const h = document.querySelector('section.hero'); if (h) spy.observe(h); byId.forEach((_, id) => { const s = document.getElementById(id); if (s) spy.observe(s); }); }

/* ---- staged reveal (once) ---- */
function reveal(root) {
  const sel = '.head, .guide-head, .pull, .stat, .panel, .finding, .vid, .xpf, .tbl, .note, .p2-h, #p2-body > *';
  /* a very tall block (a long list on a phone) can never be 5% visible, so a slice of 120 px on screen also counts */
const rv = io(es => es.forEach(e => { if (e.isIntersecting && (e.intersectionRatio >= 0.05 || e.intersectionRect.height >= 120)) { e.target.classList.add('in'); rv.unobserve(e.target); } }), { rootMargin: '0px 0px -8% 0px', threshold: [0, 0.005, 0.01, 0.02, 0.05] });
  if (!rv || reduce) return;
  $$(sel, root).forEach((el, i) => {
    if (el.classList.contains('rv')) return;
    const sib = el.parentElement ? Array.from(el.parentElement.children).indexOf(el) : 0;
    el.style.setProperty('--i', Math.min(sib, 5)); el.classList.add('rv'); rv.observe(el);
  });
}
document.documentElement.classList.add('js');
reveal(document);
document.addEventListener('moelab:ready', () => reveal(document));

/* ---- count-up for headline stats: the final value is already in the DOM text; this only animates a visitor's view ---- */
function countUp(node) {
  const tn = Array.from(node.childNodes).find(n => n.nodeType === 3 && /\d/.test(n.data)); if (!tn) return;
  const final = tn.data, m = final.match(/\d[\d,]*\.?\d*/); if (!m) return;
  const to = parseFloat(m[0].replace(/,/g, '')), dec = (m[0].split('.')[1] || '').length;
  if (!isFinite(to) || to === 0) return;
  const t0 = performance.now(), D = 1100;
  (function step(t) {
    const k = Math.min(1, (t - t0) / D), e = 1 - Math.pow(1 - k, 4);
    tn.data = k < 1 ? final.replace(m[0], (to * e).toFixed(dec)) : final;
    if (k < 1) requestAnimationFrame(step);
  })(t0);
}
const cu = io(es => es.forEach(e => { if (e.isIntersecting) { cu.unobserve(e.target); countUp(e.target); } }), { threshold: 0.6 });
function counters() { if (cu && !reduce) $$('.stat b, .kpi .v').forEach(el => { if (!el.dataset.cu) { el.dataset.cu = 1; cu.observe(el); } }); }
counters(); document.addEventListener('moelab:ready', counters);

/* ---- sideways-scroll regions: mark the side that still has content, so a cut-off chart or table reads as "scroll" ---- */
/* the explainer's svg scrolls on its own inside a wrapper, so the caption under it stays put and is not faded */
$$('.xpf').forEach(f => {
  const svg = f.querySelector(':scope > svg'); if (!svg) return;
  const w = document.createElement('div'); w.className = 'xpf-scroll'; f.insertBefore(w, svg); w.appendChild(svg); f.classList.add('wrapped');
});
const SCROLLERS = '.tbl, .xpf-scroll, .chart, .p2-chart, .p2-dt';
function scrollHint(el) {
  const l = el.scrollLeft > 2, r = el.scrollLeft + el.clientWidth < el.scrollWidth - 2;
  el.classList.toggle('sc-l', l); el.classList.toggle('sc-r', r);
}
const hinted = new WeakSet();
function scrollHints() {
  $$(SCROLLERS).forEach(el => {
    if (!hinted.has(el)) { hinted.add(el); el.addEventListener('scroll', () => scrollHint(el), { passive: true }); }
    scrollHint(el);
  });
}
scrollHints();
document.addEventListener('moelab:ready', () => { scrollHints(); setTimeout(scrollHints, 700); });
addEventListener('resize', () => setTimeout(scrollHints, 200));
addEventListener('load', scrollHints);

/* ---- video figures: poster until visible, muted loop while on screen, play/pause button ---- */
$$('figure.vid').forEach(f => {
  const v = f.querySelector('video'), b = f.querySelector('.vbtn'); if (!v || !b) return;
  let user = null;                                   // null = follow visibility; true/false = the reader decided
  const set = on => { b.setAttribute('aria-pressed', on ? 'true' : 'false'); };
  const play = () => { const p = v.play(); if (p && p.catch) p.catch(() => set(false)); set(true); };
  const stop = () => { v.pause(); set(false); };
  set(false);
  b.addEventListener('click', () => { user = v.paused; user ? play() : stop(); });
  const vis = io(es => es.forEach(e => { if (user !== null || reduce) return; e.isIntersecting ? play() : stop(); }), { threshold: 0.4 });
  if (vis) vis.observe(f);
});

/* ---- SVG explainers only animate while on screen ---- */
const xp = io(es => es.forEach(e => e.target.classList.toggle('in-view', e.isIntersecting)), { threshold: 0.2 });
if (xp) $$('.xpf').forEach(f => xp.observe(f));
})();
