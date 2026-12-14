/* moe-lab · Concept map section: a filterable table drawn from docs/concept_map.js (built from docs/CONCEPT_MAP.md by
   tools/make_concept_map.py). Plain DOM, no dependencies. Term and metric links jump to the Glossary entry (#gl-<anchor>), which
   glossary-page.js opens. Without the data file the section says so and the Markdown link still works. */
(() => {
const C = window.MOELAB_CONCEPTS, host = document.getElementById('cm-root');
if (!host) return;
const REPO = 'https://github.com/sourav-dhar/moe-lab/blob/main/docs/CONCEPT_MAP.md';
if (!C || !C.rows) { host.innerHTML = `<p class="cm-empty">The concept map data did not load. The same table is in <a href="${REPO}">docs/CONCEPT_MAP.md</a>.</p>`; return; }

const esc = s => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
/* inline Markdown: `code`, **bold**, \$ for a dollar sign */
const md = s => esc(s).replace(/\\\$/g, '$').split('`').map((seg, i) => i % 2 ? `<code>${seg}</code>` : seg.replace(/\*\*([^*]+)\*\*/g, '<b>$1</b>')).join('');
const plain = s => s.replace(/`/g, '').replace(/\\\$/g, '$').replace(/\*/g, '').toLowerCase();
const glink = t => `<a href="#gl-${t.anchor}">${esc(t.label)}</a>`;
const KIND = { tested: 'Tested', implemented: 'Implemented, not run yet', 'not done': 'Not done' };

const hay = C.rows.map(r => plain([r.term.label, r.what, r.metrics.map(m => m.label).join(' '), r.where, r.status, r.why].join(' ')));
const counts = k => C.rows.filter(r => r.kind === k).length;

const row = r => `<tr data-k="${r.kind}">
<th scope="row">${glink(r.term)}</th>
<td data-label="${esc(C.head[1])}">${md(r.what)}</td>
<td data-label="${esc(C.head[2])}">${r.metrics.map(glink).join('; ')}</td>
<td data-label="${esc(C.head[3])}">${md(r.where)}</td>
<td data-label="${esc(C.head[4])}"><span class="cm-chip cm-${r.kind.replace(' ', '-')}">${KIND[r.kind]}</span> ${md(r.status.replace(/^(tested|implemented, not run yet|not done)[:,]?\s*/, ''))}</td>
<td data-label="${esc(C.head[5])}">${md(r.why)}</td></tr>`;

host.innerHTML = `
<div class="cm-tools" role="search">
  <label class="cm-label" for="cm-q">Filter the concept map</label>
  <div class="cm-row"><input id="cm-q" type="search" autocomplete="off" spellcheck="false" placeholder="term, metric, arm name or issue number" aria-controls="cm-body">
  <button type="button" class="btn" id="cm-clear" hidden>Clear</button></div>
  <div class="seg" id="cm-kinds" role="group" aria-label="Status"></div>
  <p class="cm-count" id="cm-count" role="status" aria-live="polite"></p>
</div>
<div class="tbl cm-tbl" role="region" aria-label="Concept map (scrolls sideways on narrow screens)" tabindex="0"><table>
<caption class="p2-capt">Concept map: each technique or term, the metrics that judge it, where it lives in this repository, and its status.</caption>
<thead><tr>${C.head.map(h => `<th scope="col">${esc(h)}</th>`).join('')}</tr></thead>
<tbody id="cm-body">${C.rows.map(row).join('')}</tbody></table></div>
<p class="cm-empty" id="cm-none" hidden>No row matches. Try a shorter word, or clear the filter.</p>
<p class="cm-foot">The same table, with the checks that keep it from drifting, is <a href="${REPO}">docs/CONCEPT_MAP.md</a> on GitHub.</p>`;

const q = host.querySelector('#cm-q'), clear = host.querySelector('#cm-clear'), count = host.querySelector('#cm-count');
const none = host.querySelector('#cm-none'), tabs = host.querySelector('#cm-kinds');
const rows = Array.from(host.querySelectorAll('#cm-body tr'));
let kind = 'all';
tabs.innerHTML = [['all', `All (${C.rows.length})`]].concat(Object.keys(KIND).map(k => [k, `${KIND[k]} (${counts(k)})`]))
  .map(([id, t]) => `<button type="button" data-k="${id}" aria-pressed="${id === 'all'}">${esc(t)}</button>`).join('');

function apply() {
  const terms = q.value.toLowerCase().split(/\s+/).filter(Boolean);
  let n = 0;
  rows.forEach((tr, i) => {
    const ok = (kind === 'all' || tr.dataset.k === kind) && terms.every(t => hay[i].includes(t));
    tr.hidden = !ok; if (ok) n++;
  });
  clear.hidden = !q.value;
  none.hidden = n > 0;
  count.textContent = (terms.length || kind !== 'all') ? `${n} of ${rows.length} rows` : `${rows.length} rows`;
  tabs.querySelectorAll('button').forEach(b => b.setAttribute('aria-pressed', b.dataset.k === kind));
}
q.addEventListener('input', apply);
clear.addEventListener('click', () => { q.value = ''; apply(); q.focus(); });
tabs.addEventListener('click', ev => { const b = ev.target.closest('button'); if (!b) return; kind = b.dataset.k; apply(); });
apply();
})();
