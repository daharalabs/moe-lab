/* moe-lab · Glossary section: a searchable list drawn from docs/glossary.js (built from docs/GLOSSARY.md by tools/make_glossary.py).
   Plain DOM, no dependencies. Without the data file the section says so and the Markdown link still works. */
(() => {
const G = window.MOELAB_GLOSSARY, host = document.getElementById('gl-root');
if (!host) return;
const REPO = 'https://github.com/daharalabs/moe-lab/blob/main/docs/GLOSSARY.md';
if (!G || !G.entries) { host.innerHTML = `<p class="gl-empty">The glossary data did not load. The same text is in <a href="${REPO}">docs/GLOSSARY.md</a>.</p>`; return; }

const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;
const esc = s => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
/* inline Markdown: `code`, **bold**, *italic*, [text](#term-anchor) */
const md = s => esc(s).split('`').map((seg, i) => i % 2 ? `<code>${seg}</code>`
  : seg.replace(/\[([^\]]+)\]\(#([\w-]+)\)/g, '<a href="#gl-$2" data-gl="$2">$1</a>')
       .replace(/\*\*([^*]+)\*\*/g, '<b>$1</b>').replace(/(^|[\s(])\*(\S[^*]*?\S|\S)\*(?=[\s).,;:]|$)/g, '$1<i>$2</i>')).join('');
const plain = s => s.replace(/`/g, '').replace(/\[([^\]]+)\]\(#[\w-]+\)/g, '$1').replace(/\*/g, '').toLowerCase();

const F = G.fields, groupTitle = Object.fromEntries(G.groups.map(g => [g.id, g.title]));
const byId = new Map(G.entries.map(e => [e.id, e]));
const hay = new Map(G.entries.map(e => [e.id, plain(e.term + ' ' + e.f.join(' '))]));

const cheat = `<div class="tbl gl-cheat" role="region" aria-label="Metrics cheat-sheet (scrolls sideways on narrow screens)" tabindex="0"><table><caption class="p2-capt">Metrics cheat-sheet: what each number means, which direction is better, and where it is reported</caption>
<thead><tr><th scope="col">Metric</th><th scope="col">Meaning</th><th scope="col">Better</th><th scope="col">Where reported</th></tr></thead><tbody>
${G.cheat.map(r => `<tr><th scope="row"><a href="#gl-${r.anchor}" data-gl="${r.anchor}">${esc(r.label)}</a></th><td>${md(r.meaning)}</td><td>${md(r.better)}</td><td>${md(r.where)}</td></tr>`).join('')}
</tbody></table></div>`;

const index = `<details class="gl-index"><summary>Index by where it is used</summary>
<div class="tbl" role="region" aria-label="Index by where it is used (scrolls sideways on narrow screens)" tabindex="0"><table><thead><tr><th scope="col">README section</th><th scope="col">Terms</th></tr></thead><tbody>
${G.index.map(r => `<tr><th scope="row">${esc(r.section)}</th><td>${r.terms.map(t => `<a href="#gl-${t.anchor}" data-gl="${t.anchor}">${esc(t.label)}</a>`).join(', ')}</td></tr>`).join('')}
</tbody></table></div></details>`;

const item = e => `<article class="gl-item" id="gl-${e.id}" data-g="${e.group}">
  <div class="gl-head"><h3 class="gl-term">${esc(e.term)}</h3><span class="gl-grp">${esc(groupTitle[e.group] || '')}</span></div>
  <div class="gl-body"><p class="gl-def">${md(e.f[0])}</p>
  <details class="gl-more"><summary>How it is calculated, a worked example, and where it is used</summary>
  <dl>${F.slice(1).map((name, i) => `<dt>${esc(name)}</dt><dd>${md(e.f[i + 1])}</dd>`).join('')}</dl></details></div>
</article>`;

host.innerHTML = `
<div class="gl-tools" role="search">
  <label class="gl-label" for="gl-q">Filter the glossary</label>
  <div class="gl-row"><input id="gl-q" type="search" autocomplete="off" spellcheck="false" placeholder="term, arm name or issue number" aria-controls="gl-list">
  <button type="button" class="btn" id="gl-clear" hidden>Clear</button></div>
  <div class="seg" id="gl-groups" role="group" aria-label="Glossary theme"></div>
  <p class="gl-count" id="gl-count" role="status" aria-live="polite"></p>
</div>
${cheat}
${index}
<div id="gl-list">${G.entries.map(item).join('')}</div>
<p class="gl-empty" id="gl-none" hidden>No entry matches. Try a shorter word, or clear the filter.</p>
<p class="gl-foot">The same text, with the code reference and worked-example checks, is <a href="${REPO}">docs/GLOSSARY.md</a> on GitHub.</p>`;

const q = host.querySelector('#gl-q'), clear = host.querySelector('#gl-clear'), count = host.querySelector('#gl-count');
const none = host.querySelector('#gl-none'), tabs = host.querySelector('#gl-groups');
const items = Array.from(host.querySelectorAll('.gl-item'));
let grp = 'all';
tabs.innerHTML = [['all', 'All']].concat(G.groups.map(g => [g.id, g.title])).map(([id, t]) => `<button type="button" data-g="${id}" aria-pressed="${id === 'all'}">${esc(t)}</button>`).join('');

function apply() {
  const terms = q.value.toLowerCase().split(/\s+/).filter(Boolean);
  let n = 0;
  for (const el of items) {
    const id = el.id.slice(3), ok = (grp === 'all' || el.dataset.g === grp) && terms.every(t => hay.get(id).includes(t));
    el.hidden = !ok; if (ok) n++;
  }
  clear.hidden = !q.value;
  none.hidden = n > 0;
  count.textContent = (terms.length || grp !== 'all') ? `${n} of ${items.length} entries` : `${items.length} entries`;
  tabs.querySelectorAll('button').forEach(b => b.setAttribute('aria-pressed', b.dataset.g === grp));
}
q.addEventListener('input', apply);
clear.addEventListener('click', () => { q.value = ''; apply(); q.focus(); });
tabs.addEventListener('click', ev => { const b = ev.target.closest('button'); if (!b) return; grp = b.dataset.g; apply(); });

/* jump to an entry (from a link inside the glossary or from the URL): show it, open it, scroll to it */
function go(id, push) {
  const el = document.getElementById('gl-' + id); if (!el || !byId.has(id)) return false;
  if (el.hidden) { q.value = ''; grp = 'all'; apply(); }
  el.querySelector('details.gl-more').open = true;
  if (push) history.pushState(null, '', '#gl-' + id);
  el.scrollIntoView({ behavior: reduce ? 'auto' : 'smooth', block: 'start' });
  el.classList.add('gl-hit'); setTimeout(() => el.classList.remove('gl-hit'), reduce ? 0 : 1600);
  return true;
}
host.addEventListener('click', ev => {
  const a = ev.target.closest('a[data-gl]'); if (!a) return;
  if (go(a.dataset.gl, true)) ev.preventDefault();
});
const fromHash = () => { const m = location.hash.match(/^#gl-([\w-]+)$/); if (m) go(m[1], false); };
addEventListener('hashchange', fromHash);
apply();
if (location.hash.startsWith('#gl-')) requestAnimationFrame(fromHash);
})();
