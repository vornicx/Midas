'use strict';
// ---- small tools ---------------------------------------------------------------------------------
// Text always goes in as text nodes, never as markup: memories can hold anything.
function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (v == null || v === false) continue;
    if (k.startsWith('on')) node.addEventListener(k.slice(2), v);
    else if (k === 'class') node.className = v;
    else if (k === 'value') node.value = v;
    else node.setAttribute(k, v === true ? '' : v);
  }
  node.append(...children.flat(3).filter(c => c != null && c !== false && c !== ''));
  return node;
}
const ICONS = {
  home: 'M3 11l9-7 9 7M5 10v10h5v-6h4v6h5V10', memory: 'M5 4h11l3 3v13H5zM9 9h6M9 13h6M9 17h3',
  guard: 'M12 3l8 3v6c0 5-3.5 8-8 9-4.500-1-8-4-8-9V6zM8.500 12l2.500 2.500L15.500 10', undo: 'M4 5v5h5M4.500 10A8 8 0 1 1 4 14',
  settings: 'M4 7h9M17 7h3M4 17h3M11 17h9M15 4.800v4.400M9 14.800v4.400', warn: 'M12 4l9 16H3zM12 10v4M12 17v.01',
  info: 'M12 3a9 9 0 1 0 0 18a9 9 0 1 0 0-18M12 11v5M12 8v.01',
};
function icon(name) {
  const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg'), path = document.createElementNS(svg.namespaceURI, 'path');
  svg.setAttribute('viewBox', '0 0 24 24'); svg.setAttribute('class', 'i'); svg.setAttribute('aria-hidden', 'true');
  path.setAttribute('d', ICONS[name]); svg.append(path);
  return svg;
}
async function call(path, body) {
  let answer, data;
  try {
    answer = await fetch('/app/' + path, body === undefined ? {} : { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(body) });
    data = await answer.json();
  } catch { closed(); throw new Error(''); }
  if (answer.status === 401) { closed(); throw new Error(''); }
  if (!answer.ok) throw new Error(data.error || String(answer.status));
  return data;
}
const ask = (path, query = {}) => call(path + '?' + new URLSearchParams(query));
function toast(text, bad = false) {
  if (!text) return;
  const box = el('div', { class: bad ? 'bad' : '' }, text);
  document.getElementById('toasts').append(box);
  setTimeout(() => box.remove(), Math.max(4500, text.length * 70));
}
// Runs an action from a control: no double clicks, and problems are said out loud.
async function doing(control, action) {
  if (control.disabled) return;
  control.disabled = true; control.classList.add('busy');
  try { return await action(); } catch (e) { if (e.message) toast(problem(e.message), true); } finally { control.disabled = false; control.classList.remove('busy'); }
}
const button = (text, action, kind = '', props = {}) => el('button', { type: 'button', class: 'btn ' + kind, onclick: e => doing(e.currentTarget, action), ...props }, text);
const toggle = (label, on, action, disabled = false) => el('button', {
  type: 'button', role: 'switch', class: 'switch', 'aria-checked': String(!!on), 'aria-label': label, disabled,
  onclick: e => { const b = e.currentTarget; doing(b, () => action(b.getAttribute('aria-checked') !== 'true')); } });
const choice = (label, options, current, pick) => el('div', { class: 'choice', role: 'group', 'aria-label': label }, options.map(([value, text]) =>
  el('button', { type: 'button', 'aria-pressed': String(value === current), onclick: e => doing(e.currentTarget, () => pick(value)) }, text)));

// ---- the drawings: real characters, that turn into gold where you touch them ---------------------
const still = matchMedia('(prefers-reduced-motion: reduce)');
const entered = new Set();  // each one makes its entrance once
function art(name) {
  const { line, columns, rows } = DRAWINGS[name], cells = [];
  rows.forEach((row, y) => {
    let x = 0, gold = 0;
    for (const c of row) {
      if (c === '<') gold = 1; else if (c === '>') gold = 0;
      else { if (c !== ' ') cells.push({ c, x, y, gold, light: .3 + .7 * RAMP.indexOf(c) / RAMP.length, late: 0, heat: 0 }); x++; }
    }
  });
  const canvas = el('canvas', { class: 'art', 'aria-hidden': 'true' });
  canvas.style.aspectRatio = `${columns} / ${rows.length * line}`;  // not the one of its pixels, that are rounded
  const pen = canvas.getContext('2d');
  let w = 0, begin = 0, running = false, last = 0, at = null;
  // Gold arrives from the right, as the hand does.
  for (const k of cells) k.late = (1 - k.x / columns) * .55 + Math.random() * .25;
  const show = now => {
    const age = begin ? (now - begin) / 1000 : 9, step = Math.min(.1, (now - last) / 1000);
    last = now;
    pen.clearRect(0, 0, canvas.width, canvas.height);
    pen.font = `800 ${w / .6}px "Midas Mono", ui-monospace, monospace`;
    let alive = age < 1.5;
    for (const k of cells) {
      if (at) { const d = Math.hypot(k.x * w - at.x, k.y * w * line - at.y) / at.r; if (d < 1) k.heat = Math.max(k.heat, Math.min(1, 1.5 * (1 - d))); }
      const shown = Math.min(1, Math.max(0, (age - k.late * .7) * 4)), gold = k.gold ? Math.min(1, Math.max(0, (age - .25 - k.late) * 3)) : 0;
      const g = Math.max(gold, k.heat), v = shown * Math.min(1, k.light + k.heat * .4);
      const spark = gold * k.heat * .6;  // what already was gold shines
      const mix = (a, b, c) => { const m = a + (b - a) * g; return Math.round((m + (255 - m) * spark) * v + c * (1 - v)); };
      pen.fillStyle = `rgb(${mix(240, 255, 11)},${mix(235, 184, 11)},${mix(224, 34, 12)})`;
      pen.fillText(k.c, k.x * w, (k.y + .5) * w * line + w * .55);
      if (k.heat) { k.heat = Math.max(0, k.heat - step * .8); alive = true; }
    }
    return alive;
  };
  const paint = now => { running = canvas.isConnected && show(now); if (running) requestAnimationFrame(paint); };
  const wake = () => { if (!running && w) { running = true; last = performance.now(); requestAnimationFrame(paint); } };
  const fit = () => {
    const size = Math.round(canvas.clientWidth * (devicePixelRatio || 1));
    if (!size || size === canvas.width && w) return;
    w = size / columns; canvas.width = size; canvas.height = Math.round(rows.length * line * w);
    show(performance.now()); wake();
  };
  document.fonts.load('800 12px "Midas Mono"').catch(() => {}).then(() => {
    if (!entered.has(name) && !still.matches) begin = performance.now();
    entered.add(name);
    new ResizeObserver(fit).observe(canvas);
    const frame = canvas.parentElement;
    if (!frame || still.matches) return;
    frame.addEventListener('pointermove', e => {
      const box = canvas.getBoundingClientRect(), k = canvas.width / box.width;
      at = { x: (e.clientX - box.left) * k, y: (e.clientY - box.top) * k, r: 58 * k }; wake();
    });
    frame.addEventListener('pointerleave', () => { at = null; });
  });
  return canvas;
}
const PICTURE = { memory: 'book', guard: 'finger', undo: 'apple', settings: 'ring' };
const top_ = (title, text, ...actions) => el('div', { class: 'hero side ' + PICTURE[page] }, art(PICTURE[page]), el('div', { class: 'said' }, el('h1', {}, title), text && el('p', {}, text), actions.length > 0 && el('div', { class: 'actions' }, actions)));
const panel = (title, text, ...body) => el('section', { class: 'panel' }, title && el('header', {}, el('h2', {}, title), text && el('p', {}, text)), body);
const row = (title, text, ...end) => el('li', {}, el('div', { class: 'grow' }, el('h3', {}, title), text && el('p', {}, text)), end);
const empty = (title, text, ...more) => el('div', { class: 'empty' }, el('h3', {}, title), text && el('p', {}, text), more);
const quiet = picture => (title, text, ...more) => el('div', { class: 'hero side small ' + picture }, art(picture), el('div', { class: 'said' }, el('h2', {}, title), text && el('p', {}, text), more));
const calm = quiet('rest'), nothing = quiet('open');  // all is well, or there is nothing here yet
const list = names => names.length < 2 ? names.join('') : names.slice(0, -1).join(', ') + ` ${t('and')} ` + names.at(-1);

function when(at) {
  const s = Date.now() / 1000 - at;
  if (s < 60) return t('now');
  if (s < 3600) return t('min', { n: Math.round(s / 60) });
  if (s < 86400) return t('hour', { n: Math.round(s / 3600) });
  return new Date(at * 1000).toLocaleDateString(lang, { day: 'numeric', month: 'short', ...(s > 300 * 86400 && { year: 'numeric' }) });
}
function day(at) {
  const midnight = new Date().setHours(0, 0, 0, 0) / 1000, back = (midnight - at) / 86400;
  return t(back <= 0 ? 'today' : back <= 1 ? 'yesterday' : back <= 6 ? 'this_week' : back <= 30 ? 'this_month' : 'older');
}

// A dialog that resolves to null when dismissed. `body` may hold fields; `read` takes their value.
function dialog({ title, text, body, ok, danger, only, read = () => true, action }) {
  return new Promise(resolve => {
    const box = document.getElementById('dialog');
    const finish = value => { box.onclose = null; box.close(); resolve(value); };
    const yes = button(ok, async () => { const value = read(); if (action) await action(value); finish(value); }, danger ? 'bad' : 'main');
    box.replaceChildren(el('h2', { id: 'dialog-title' }, title), text ? el('p', { class: 'dim' }, text) : '', ...(body ? [body].flat() : []),
      el('div', { class: 'actions' }, !only && button(t('cancel'), () => finish(null)), yes));
    box.setAttribute('aria-labelledby', 'dialog-title');
    box.onclose = () => resolve(null);
    box.showModal();
    (box.querySelector('textarea, input') || yes).focus();
  });
}

// ---- state shared by the pages -------------------------------------------------------------------
let state = null, page = '', job = { state: 'idle' }, drawn = 0;
const main = document.getElementById('main');
async function refresh() { state = await ask('overview'); drawNav(); }
async function change(path, body, note) {
  state = await call(path, body);
  drawNav();
  await draw();
  if (note) toast(note);
}

function closed() {
  clearInterval(timer);
  main.replaceChildren(calm(t('closed_title'), t('closed_text'), el('p', {}, button(t('reload'), () => location.reload(), 'main'))));
}

// ---- pieces used in more than one page -----------------------------------------------------------
const guardable = () => state.agents.filter(a => a.guard != null && a.installed && a.connected !== false);
const listening = () => state.agents.filter(a => a.capture != null && a.connected);

function agentsPanel(all = false) {
  const agents = state.agents.filter(a => a.installed || a.connected), others = state.agents.filter(a => !a.installed && !a.connected);
  const note = a => a.connected === null ? t('only_guard') : a.connected ? t(a.guard === null ? 'only_memory' : 'connected') : t('not_connected');
  return panel(t('agents'), t('agents_text'),
    agents.length ? el('ul', { class: 'rows' }, agents.map(a => row(a.name, note(a),
      state.guard.mode !== 'off' && a.guard != null && a.connected !== false && el('span', { class: 'tag ' + (a.guard ? 'good' : 'warn') }, t(a.guard ? 'protected' : 'not_protected')),
      a.connected !== null && toggle(t('connect_x', { x: a.name }), a.connected, on => change('connect', { agent: a.id, on }, t('restart_x', { x: a.name }))))))
      : empty(t('setup_none'), t('setup_none_text')),
    all && others.length > 0 && el('div', { class: 'body' }, el('p', { class: 'dim small' }, `${t('more_agents')}: ${list(others.map(a => a.name))}.`)));
}
async function setGuard(mode) {
  await change('guard', { mode }, t('restart_all') + (mode !== 'off' && state.agents.some(a => a.id === 'codex' && a.connected) ? ' ' + t('codex_trust') : ''));
}
const guardRow = () => row(t('guard_switch'), guardable().length ? t('guard_switch_text') : t('guard_none'),
  toggle(t('guard_switch'), state.guard.mode !== 'off', on => setGuard(on ? 'standard' : 'off'), !guardable().length && state.guard.mode === 'off'));
const captureRow = () => row(t('capture_switch'), listening().length ? t('capture_switch_text') : t('capture_none'),
  toggle(t('capture_switch'), state.capture, on => change('capture', { on }, t('restart_all')), !listening().length && !state.capture));
const logRow = e => row(reason(e.reason), [when(e.at), e.folder].filter(Boolean).join(' · '),
  e.again === 'open' && page === 'guard' && button(t('no_more'), async () => { await call('exceptions/again', { at: String(e.at) }); toast(t('no_more_done')); await draw(); }, 'quiet'),
  e.again === 'settled' ? el('span', { class: 'tag' }, t('settled')) : el('span', { class: 'tag ' + (e.decision === 'deny' ? 'bad' : 'warn') }, t(e.decision === 'deny' ? 'd_deny' : 'd_ask')));

function jobNotice() {
  if (job.state !== 'running') return '';
  const known = job.total > 0;
  return el('div', { class: 'notice info', role: 'status' }, icon('info'), el('div', {}, el('h3', {}, t(job.name === 'reindex' && !known ? 'job_reindex_start' : 'job_' + job.name)),
    known ? el('progress', { max: job.total, value: job.done }) : el('progress')));
}
async function startJob(name) {
  job = await call(name, {});
  await draw();
  follow();
}
async function follow() {
  while (job.state === 'running') {
    await new Promise(r => setTimeout(r, 700));
    try { job = await ask('job'); } catch { return; }
    const box = document.getElementById('job');
    if (box) box.replaceChildren(jobNotice());
  }
  if (job.state === 'failed') toast(job.name === 'update' ? t('update_failed') : t('job_failed', { x: TEXT[lang].err[job.error] || job.error }), true);
  if (job.state === 'done' && job.name === 'update') return reopen();
  if (job.state === 'done') toast(t(`job_${job.name}_done`));
  await refresh(); await draw();
}
async function reopen() {  // the new version takes the place of this one
  clearInterval(timer);
  await fetch('/app/restart', { method: 'POST', headers: { 'content-type': 'application/json' }, body: '{}' });
  for (let i = 0; i < 60; i++) {
    await new Promise(r => setTimeout(r, 500));
    try { if (i > 1 && (await fetch('/app/ping')).ok) { store.set('midas-note', 'job_update_done'); return location.reload(); } } catch { /* not yet */ }
  }
  closed();
}

// ---- home ----------------------------------------------------------------------------------------
const FIXES = {
  no_agents: () => el('a', { class: 'btn', href: '#settings' }, t('see_agents')),
  split: () => el('a', { class: 'btn', href: '#settings' }, t('see_agents')),
  old_model: () => button(t('p_old_model_go'), () => startJob('reindex'), 'main'),
  update: () => button(t('p_update_go'), () => startJob('update'), 'main'),
};
const URGENT = ['not_on_path', 'no_agents', 'split'];

const fresh = () => !state.agents.some(a => a.connected) && state.guard.mode === 'off' && !state.memories;


function setupPage() {
  const found = state.agents.filter(a => a.installed && a.connected === false);
  const chosen = new Set(found.map(a => a.id));
  const want = { guard: true, capture: true, icon: true };
  const pick = (label, set) => { const s = toggle(label, true, on => { s.setAttribute('aria-checked', String(on)); set(on); }); return s; };
  const hero = el('section', { class: 'hero' }, art('hands'), el('div', { class: 'said' }, el('div', {}, el('h1', {}, t('setup_title')), el('p', {}, t('setup_text')))));
  if (!found.length) return [hero, panel('', '', empty(t('setup_none'), t('setup_none_text'), el('p', {}, el('br'), button(t('reload'), async () => { await refresh(); await draw(); }))))];
  return [hero,
    panel(t('setup_agents'), t('setup_agents_text'), el('ul', { class: 'rows' }, found.map(a => row(a.name, '', pick(t('connect_x', { x: a.name }), on => on ? chosen.add(a.id) : chosen.delete(a.id)))))),
    panel('', '', el('ul', { class: 'rows' },
      row(t('guard_switch'), t('guard_switch_text'), pick(t('guard_switch'), on => { want.guard = on; })),
      row(t('capture_switch'), t('capture_switch_text'), pick(t('capture_switch'), on => { want.capture = on; })),
      row(t('icon'), t('icon_text'), pick(t('icon'), on => { want.icon = on; })))),
    button(t('setup_go'), async () => {
      const failed = [];
      for (const agent of chosen) { try { state = await call('connect', { agent, on: true }); } catch (e) { failed.push(e.message); } }
      if (want.guard && guardable().length) state = await call('guard', { mode: 'standard' });
      if (want.capture && listening().length) state = await call('capture', { on: true });
      if (state.agents.some(a => a.connected) && !state.model.ready) await startJob('download').catch(() => {});  // or the first agent would wait for it
      if (want.icon) { try { await call('icon', { on: true }); } catch (e) { failed.push(e.message); } }
      failed.forEach(f => toast(problem(f), true));
      drawNav(); await draw();
      if (state.agents.some(a => a.connected)) await dialog({ title: t('setup_done'), text: t('setup_restart') + (state.agents.some(a => a.id === 'codex' && a.guard) ? ' ' + t('codex_trust') : ''), ok: t('understood'), only: true });
    }, 'main big')];
}

async function homePage() {
  if (fresh()) return setupPage();
  const bad = state.problems.some(p => URGENT.includes(p.code));
  const names = state.agents.filter(a => a.connected).map(a => a.name);
  const fact = (href, n, label, sub) => el('a', { class: 'panel', href }, el('b', {}, num(n)), el('span', {}, label, sub ? ` · ${sub}` : ''));
  return [
    el('section', { class: 'hero short' + (bad ? ' warn' : '') }, art('hands'), el('div', { class: 'said' }, el('div', { class: 'badge' }, icon(bad ? 'warn' : 'guard')),
      el('div', {}, el('h1', {}, t(bad ? 'attention_title' : 'ok_title')), el('p', {}, names.length ? t('with', { x: list(names) }) + ' ' : '', t(state.guard.mode === 'off' ? 'guard_off' : 'guard_on'))))),
    state.problems.map(p => el('div', { class: 'notice' + (URGENT.includes(p.code) ? '' : ' info') }, icon(URGENT.includes(p.code) ? 'warn' : 'info'),
      el('div', {}, el('h3', {}, t('p_' + p.code, { x: p.detail })), el('p', { class: 'dim small' }, t(`p_${p.code}_text`, { x: p.detail }))), job.state !== 'running' && FIXES[p.code]?.())),
    el('div', { class: 'facts' }, fact('#memory', state.memories, plural('memories', state.memories), state.new ? t('new_week', { n: '+' + num(state.new) }) : ''),
      fact('#guard', state.rules, plural('rules', state.rules)), fact('#undo', state.undo, plural('copies', state.undo))),
    panel('', '', el('ul', { class: 'rows' }, guardRow(), captureRow())),
    agentsPanel(),
    panel(t('last_alerts'), '', state.log.length ? el('ul', { class: 'rows' }, state.log.slice(0, 3).map(logRow), el('li', {}, el('a', { class: 'btn quiet', href: '#guard' }, t('see_all'))))
      : el('div', { class: 'body' }, calm(t('no_alerts')))),
  ];
}

// ---- memory --------------------------------------------------------------------------------------
const view = { q: '', kind: '', project: '', tab: 'all' };
const KINDS = ['fact', 'preference', 'constraint', 'chat', 'commitment', 'mission', 'note'];

async function removeMemory(id, rule) {
  const sure = await dialog({ title: t(rule ? 'rule_remove' : 'remove_title'), text: t(rule ? 'rule_remove_text' : 'remove_text'), ok: t(rule ? 'take_off' : 'remove'), danger: true, action: () => call('memories/remove', { id }) });
  if (sure) { toast(t(rule ? 'rule_removed' : 'removed')); await refresh(); await draw(); }
}
async function editMemory(id, text, rule) {
  const field = el('textarea', { 'aria-label': t('edit_title'), value: text });
  const done = await dialog({ title: t('edit_title'), text: t('edit_text'), body: field, ok: t('save'), read: () => field.value.trim(), action: async v => { if (v && v !== text) { slow(); await call(rule ? 'rules/edit' : 'memories/edit', { id, text: v }); } } });
  if (done && done !== text) { toast(t('saved')); await draw(); }
}
const slow = () => { if (state.model.state !== 'ready') toast(t('saving_slow')); };

function memoryRow(m) {
  const said = el('p', { class: 'said' + (m.content.length > 420 ? ' long' : '') }, m.content);
  const past = el('ul', { class: 'past', hidden: true });
  const tools = [
    m.content.length > 420 && button(t('show_all_text'), () => said.classList.toggle('long'), 'quiet'),
    m.revised && button(t('past'), async () => {
      if (!past.childElementCount) past.append(...(await ask('history', { id: m.id })).history.slice(0, -1).reverse().map(h => el('li', { class: 'dim small' }, h.content, el('br'), when(h.created_at))));
      past.hidden = !past.hidden;
    }, 'quiet'),
    button(t('edit'), () => editMemory(m.id, m.content, m.rule), 'quiet'), button(t('remove'), () => removeMemory(m.id), 'quiet')];
  return el('li', { class: 'memory' }, said, el('footer', {}, el('span', { class: 'tag' }, t(m.rule ? 'k_constraint' : 'k_' + m.kind)),
    m.provenance === 'user_confirmation' && el('span', { class: 'tag good' }, t('confirmed')), m.project && el('span', { class: 'tag' }, m.project.split(/[\\/]/).pop()),
    el('span', { class: 'dim small' }, when(m.updated_at)), el('span', { class: 'actions' }, tools)), past);
}

async function addMemory() {
  const field = el('textarea', { placeholder: t('add_hint'), 'aria-label': t('add_title') });
  let kind = 'fact';
  const kinds = el('div', {}); const show = () => kinds.replaceChildren(choice(t('kind'), ['fact', 'preference', 'mission', 'commitment'].map(k => [k, t('k_' + k)]), kind, k => { kind = k; show(); }));
  show();
  const done = await dialog({ title: t('add_title'), body: [field, kinds], ok: t('save'), read: () => field.value.trim(), action: async text => { slow(); await call('memories/add', { text, kind }); } });
  if (done) { toast(t('saved')); await refresh(); await draw(); }
}

async function memoryPage() {
  const [conflicts, pending] = await Promise.all([ask('conflicts'), ask('pending')]);
  const tab = (id, n) => [id, t('tab_' + id) + (n ? ` (${n})` : '')];
  const head = [top_(t('memory'), t('memory_text'), button(t('add'), addMemory, 'main')),
    choice(t('memory'), [tab('all'), tab('conflicts', conflicts.length), tab('pending', pending.length)], view.tab, v => { view.tab = v; return draw(); })];
  if (view.tab === 'conflicts') return [...head, conflicts.length ? [el('p', { class: 'dim' }, t('conflicts_text')), conflicts.map(c => panel('', '', el('div', { class: 'body' }, el('div', { class: 'pair' },
    [[c.a, c.b], [c.b, c.a]].map(([keep, drop]) => el('div', {}, el('p', {}, keep.content), el('span', { class: 'dim small' }, when(keep.updated_at)),
      button(t('keep_this'), async () => { await call('memories/keep', { keep: keep.id, drop: drop.id }); toast(t('saved')); await refresh(); await draw(); })))))))]
    : calm(t('no_conflicts'))];
  if (view.tab === 'pending') return [...head, pending.length ? [el('p', { class: 'dim' }, t('pending_text')), panel('', '', el('ul', { class: 'rows' }, pending.map(p => row(p.content, when(p.created_at),
    button(t('close_it'), async () => { await call('pending/close', { id: p.id, text: '' }); toast(t('closed')); await refresh(); await draw(); })))))] : calm(t('no_pending'))];

  const results = el('div', {}), search = el('input', { type: 'search', placeholder: t('search'), 'aria-label': t('search'), value: view.q });
  const filters = el('div', { class: 'actions' });
  let asked = 0, wait;
  const model = m => m === 'ready' || !view.q ? '' : el('div', { class: 'notice info' }, icon('info'), el('div', {}, t(m === 'loading' ? 'model_loading' : m === 'failed' ? 'model_failed' : 'model_missing')),
    m !== 'loading' && button(t(m === 'failed' ? 'try_again' : 'model_get'), async () => { await call('model', {}); await run(); }));
  async function run(offset = 0) {
    const mine = ++asked, found = await ask('memories', { ...view, offset });
    if (mine !== asked || !results.isConnected) return;
    const box = [];
    let group, title = '';
    for (const m of found.items) {
      const next = view.q ? '-' : day(m.updated_at);
      if (next !== title) { if (!view.q) box.push(el('h2', { class: 'day' }, next)); box.push(group = el('ul', { class: 'panel' })); title = next; }
      group.append(memoryRow(m));
    }
    if (found.related.length) box.push(el('h2', { class: 'day' }, t(found.items.length ? 'related' : 'no_exact')), el('ul', { class: 'panel' }, found.related.map(memoryRow)));
    if (offset) {
      const last = results.dataset.day === box[0]?.textContent;
      if (last) { results.lastElementChild.previousElementSibling.append(...box[1].children); box.splice(0, 2); }
      results.lastElementChild.remove(); results.append(...box);
    } else results.replaceChildren(model(found.model), ...(box.length ? box : [view.q ? nothing(t('no_results', { x: view.q }), t('no_results_text')) : view.kind || view.project ? nothing(t('no_filtered')) : nothing(t('no_memories'), t('no_memories_text'))]));
    results.dataset.day = title;
    if (found.more) results.append(el('div', { class: 'empty' }, button(t('more'), () => run(offset + 40))));
    if (found.model === 'loading' && view.q) setTimeout(() => mine === asked && results.isConnected && run().catch(() => {}), 1200);
  }
  const showFilters = () => filters.replaceChildren(choice(t('kind'), [['', t('all')], ...KINDS.map(k => [k, t('ks_' + k)])], view.kind, k => { view.kind = k; showFilters(); return run(); }),
    state.projects.length > 0 ? el('select', { 'aria-label': t('project'), onchange: e => { view.project = e.target.value; run(); } }, el('option', { value: '' }, t('all_projects')),
      state.projects.map(p => el('option', { value: p.name, selected: p.name === view.project }, p.label.split(/[\\/]/).pop()))) : '');
  search.addEventListener('input', () => { clearTimeout(wait); wait = setTimeout(() => { view.q = search.value.trim(); run().catch(() => {}); }, 220); });
  showFilters();
  setTimeout(() => run().catch(() => {}));
  return [...head, search, filters, results];
}

// ---- protection ----------------------------------------------------------------------------------
async function guardPage() {
  const [p, rules] = await Promise.all([ask('protection'), ask('rules')]);
  const field = el('input', { type: 'text', placeholder: t('rule_hint'), 'aria-label': t('add_rule') });
  const reading = el('div', { class: 'verdict', hidden: true, 'aria-live': 'polite' });
  const where = state.projects.length ? el('select', { 'aria-label': t('where') }, el('option', { value: '' }, t('everywhere')), state.projects.map(x => el('option', { value: x.name }, x.label.split(/[\\/]/).pop()))) : null;
  let wait;
  const explain = async () => {
    const text = field.value.trim(); if (!text) { reading.hidden = true; return; }
    const e = await ask('explain', { text }); if (text !== field.value.trim()) return;
    reading.hidden = false; reading.className = 'verdict ' + { blocks: 'good', asks: 'good', advice: 'warn' }[e.effect];
    reading.textContent = e.about && e.effect === 'blocks' ? t('e_about', { x: e.about }) : t('e_' + e.effect);
  };
  field.addEventListener('input', () => { clearTimeout(wait); wait = setTimeout(() => explain().catch(() => {}), 200); });
  const add = button(t('add_rule'), async () => { slow(); await call('rules/add', { text: field.value, project: where ? where.value : '' }); toast(t('rule_saved')); await refresh(); await draw(); }, 'main');
  field.addEventListener('keydown', e => { if (e.key === 'Enter') add.click(); });
  const suggest = s => button(s, () => { field.value = s; field.focus(); return explain(); }, 'quiet');

  const tried = el('div', { class: 'verdict', hidden: true, 'aria-live': 'polite' }), command = el('input', { type: 'text', class: 'mono', placeholder: t('test_hint'), 'aria-label': t('test'), spellcheck: 'false', autocapitalize: 'off' });
  const go = button(t('test_go'), async () => {
    if (!command.value.trim()) return command.focus();
    const v = await ask('try', { command: command.value });
    tried.hidden = false; tried.className = 'verdict ' + { deny: 'bad', ask: 'warn', '': 'good' }[v.decision];
    tried.replaceChildren(el('h3', {}, t('t_' + (v.decision || 'pass'))), v.reason && el('p', { class: 'small' }, reason(v.reason)) || '',
      v.yours && el('div', { class: 'actions' }, button(t(v.decision ? 'allow_always' : 'ask_always'), () => except(command.value, !v.decision).then(() => go.click()), 'quiet')) || '');
  });
  command.addEventListener('keydown', e => { if (e.key === 'Enter') go.click(); });

  const except = async (what, asks) => { await call('exceptions/add', { pattern: what, asks }); toast(t(asks ? 'asks_saved' : 'saved')); listed((await ask('protection')).exceptions); };
  const pattern = el('input', { type: 'text', class: 'mono', placeholder: t('exception_hint'), 'aria-label': t('exceptions'), spellcheck: 'false', autocapitalize: 'off' });
  const made = asks => async () => { if (!pattern.value.trim()) return pattern.focus(); await except(pattern.value, asks); pattern.value = ''; };
  const allow = button(t('allow'), made(false)), consult = button(t('consult'), made(true));
  const exceptions = el('ul', { class: 'rows long' });
  const listed = found => { exceptions.hidden = !found.length; exceptions.replaceChildren(...found.map(x => row(x.pattern ? el('code', {}, x.pattern) : reason(x.reason), x.folder ? t('only_in', { x: x.folder }) : '',
    el('span', { class: 'tag ' + (x.asks ? 'warn' : 'good') }, t(x.asks ? 'x_asks' : 'x_passes')), button(t('take_off'), async () => { await call('exceptions/remove', { name: x.name }); await draw(); }, 'quiet')))); };
  listed(p.exceptions);
  pattern.addEventListener('keydown', e => { if (e.key === 'Enter') allow.click(); });
  const tone = { blocks: 'good', asks: 'warn', advice: '' };
  return [
    top_(t('guard'), t('guard_text')),
    panel(t('mode'), '', el('div', { class: 'body' }, guardable().length || p.mode !== 'off' ? [choice(t('mode'), ['off', 'standard', 'strict'].map(m => [m, t('m_' + m)]), p.mode, m => m === p.mode ? null : setGuard(m)),
      el('p', { class: 'dim' }, t(`m_${p.mode}_text`))] : el('p', { class: 'dim' }, t('guard_none')))),
    panel(t('rules'), t('rules_text'), el('div', { class: 'body' }, field, reading, el('div', { class: 'actions' }, add, where), !rules.length && el('div', {}, el('p', { class: 'dim' }, t('no_rules')), el('div', { class: 'actions' }, ['s_1', 's_2', 's_3', 's_4'].map(s => suggest(t(s)))))),
      rules.length > 0 && el('ul', { class: 'rows' }, rules.map(r => row(r.text, [r.project.split(/[\\/]/).pop() || t('everywhere'), !r.firm && t('passing')].filter(Boolean).join(' · '),
        el('span', { class: 'tag ' + tone[r.effect] }, t('r_' + r.effect)), el('span', { class: 'actions' }, r.firm && button(t('edit'), () => editMemory(r.id, r.text, true), 'quiet'), button(t('take_off'), () => removeMemory(r.id, true), 'quiet')))))),
    panel(t('test'), t('test_text'), el('div', { class: 'body' }, el('div', { class: 'line' }, command, go), tried)),
    panel(t('exceptions'), t('exceptions_text'), el('div', { class: 'body' }, el('div', { class: 'line two' }, pattern, allow, consult)), exceptions),
    panel(t('log'), '', p.log.length ? el('ul', { class: 'rows long' }, p.log.map(logRow)) : el('div', { class: 'body' }, calm(t('no_alerts')))),
  ];
}

// ---- recover -------------------------------------------------------------------------------------
async function undoPage() {
  const { days, items } = await ask('undo');
  const short = path => path.split(/[\\/]/).slice(-2).join('/');
  const what = e => [e.count ? plural('files', e.count) : '', ...e.refs.map(([kind, name]) => t('ref_' + kind, { x: name }))].filter(Boolean).join(', ');
  return [top_(t('undo'), days ? t('undo_text', { n: num(days) }) : t('undo_off')),
    items.length ? panel('', '', el('ul', { class: 'rows' }, items.map(e => el('li', {}, el('div', { class: 'grow' }, el('h3', {}, what(e)),
      e.files.length > 0 && el('p', {}, e.files.slice(0, 3).map(short).join(', '), e.count > 3 ? ' ' + t('and_more', { n: num(e.count - 3) }) : ''), el('p', {}, el('code', {}, e.command)), el('p', {}, `${when(e.at)} · ${e.folder}`)),
      button(t('restore'), async () => {
        let done;
        if (!await dialog({ title: t('restore_title'), text: t('restore_text'), ok: t('restore'), action: async () => { done = await call('undo', { id: e.id }); } })) return;
        if (done.failed.length) toast(t('restore_failed', { x: done.failed.join(', ') }), true);
        else toast(done.restored.length ? t('restored', { x: done.restored.slice(0, 4).map(short).join(', ') + (done.restored.length > 4 ? '…' : '') }) : t('restored_none'));
        await refresh(); await draw();
      }))))) : nothing(t('no_undo'), t('no_undo_text'))];
}

// ---- settings ------------------------------------------------------------------------------------
async function settingsPage() {
  const [made, chain] = await Promise.all([ask('icon'), ask('integrity')]);
  const m = state.model, pickFile = el('input', { type: 'file', hidden: true, accept: '.json,.jsonl,.md,.mdc,.cursorrules,.txt', 'aria-label': t('bring'), onchange: e => {
    const file = e.target.files[0]; if (!file) return;
    doing(bring, async () => { slow(); const { added } = await call('import', { name: file.name, text: await file.text() }); toast(plural('imported', added)); await refresh(); });
    e.target.value = ''; } });
  const bring = button(t('bring'), () => pickFile.click());
  const update = state.problems.find(p => p.code === 'update');
  return [
    top_(t('settings'), t('settings_text')),
    agentsPanel(true),
    panel(t('memory'), '', el('ul', { class: 'rows' }, captureRow(),
      row(t('share'), t('share_text'), toggle(t('share'), state.per_project, async on => {
        if (await dialog({ title: t('share_title'), text: t(on ? 'share_on' : 'share_off'), ok: t('change') })) await change('per_project', { on }, t('restart_all'));
      }, !state.agents.some(a => a.connected))),
      row(t('searcher'), t(m.choice === 'hashing' ? 'searcher_words' : m.old ? 'searcher_old' : m.ready ? 'searcher_ready' : 'searcher_missing'), job.state !== 'running' && (m.old ? button(t('p_old_model_go'), () => startJob('reindex'), 'main') : !m.ready && button(t('get_now'), () => startJob('download')))))),
    panel(t('backup'), '', el('ul', { class: 'rows' }, row(t('download'), t('backup_text'), el('a', { class: 'btn', href: '/app/backup', download: '' }, t('download'))), row(t('bring'), t('bring_text'), bring, pickFile))),
    panel(t('app'), '', el('ul', { class: 'rows' },
      row(t('icon'), t('icon_text'), toggle(t('icon'), made.installed, async on => { await call('icon', { on }); toast(t(on ? 'icon_on' : 'icon_off')); await draw(); })),
      row(t('language'), '', choice(t('language'), [['es', 'Español'], ['en', 'English']], lang, v => { lang = v; store.set('midas-lang', v); drawNav(); return draw(); })),
      row(t('theme'), '', choice(t('theme'), ['auto', 'light', 'dark'].map(v => [v, t('th_' + v)]), store.get('midas-look') || 'auto', v => { store.set('midas-look', v); look(); return draw(); })),
      row(t('version', { x: state.version }), update ? t('p_update', { x: update.detail }) : '', update ? job.state !== 'running' && button(t('p_update_go'), () => startJob('update'), 'main')
        : button(t('check'), async () => { const u = await call('update/check', {}); await refresh(); await draw(); if (u.status !== 'available') toast(t(u.status === 'current' ? 'up_to_date' : 'no_check'), u.status !== 'current'); })))),
    panel(t('advanced'), '', el('ul', { class: 'rows' },
      row(t('file'), el('code', {}, state.db)),
      chain.supported && row(t('integrity'), chain.ok ? t('integrity_ok', { n: num(chain.entries) }) : t('integrity_bad', { n: chain.first_invalid_seq })),
      row(t('technical'), t('technical_text'), el('a', { class: 'btn', href: '/inspector', target: '_blank' }, t('open'))),
      row(t('disconnect_all'), t('disconnect_text'), button(t('disconnect'), async () => {
        if (!await dialog({ title: t('disconnect_title'), text: t('disconnect_text'), ok: t('disconnect'), danger: true })) return;
        for (const a of state.agents.filter(x => x.connected)) state = await call('connect', { agent: a.id, on: false });
        state = await call('guard', { mode: 'off' }); state = await call('capture', { on: false });
        drawNav(); await draw(); toast(t('disconnected'));
      }, 'bad', { disabled: !state.agents.some(a => a.connected) && state.guard.mode === 'off' })))),
  ];
}

// ---- frame ---------------------------------------------------------------------------------------
const PAGES = { home: homePage, memory: memoryPage, guard: guardPage, undo: undoPage, settings: settingsPage };
function drawNav() {
  document.documentElement.lang = lang;
  const skip = document.querySelector('.skip'); skip.textContent = t('skip'); skip.onclick = e => { e.preventDefault(); main.focus(); };
  const urgent = state && !fresh() ? state.problems.filter(p => URGENT.includes(p.code)).length : 0;
  document.getElementById('nav').replaceChildren(el('div', { class: 'brand' }, el('img', { src: '/icon-64.png', alt: '' }), 'Midas'),
    ...Object.keys(PAGES).map(p => el('a', { href: '#' + p, 'aria-current': p === page ? 'page' : null }, icon(p), el('span', {}, t(p)), p === 'home' && urgent > 0 && el('span', { class: 'count' }, urgent))));
}
async function draw() {
  const mine = ++drawn, parts = await PAGES[page]();
  if (mine !== drawn) return;
  main.replaceChildren(...[el('div', { id: 'job' }, jobNotice()), ...parts].flat(3).filter(Boolean));
  if (!document.getElementById('job').childElementCount) document.getElementById('job').hidden = true; else document.getElementById('job').hidden = false;
}
async function route() {
  const next = PAGES[location.hash.slice(1)] ? location.hash.slice(1) : 'home', moved = next !== page;
  page = next; drawNav(); document.title = page === 'home' ? 'Midas' : `${t(page)} · Midas`;
  await draw();
  if (moved) window.scrollTo(0, 0);
}
function look() { const v = store.get('midas-look'); if (v === 'light' || v === 'dark') document.documentElement.dataset.theme = v; else delete document.documentElement.dataset.theme; }

// Looking at the page keeps the app awake; home follows what the agents are doing.
const timer = setInterval(async () => {
  if (document.querySelector('dialog[open]') || document.querySelector('.busy')) { ask('job').catch(() => {}); return; }
  const before = JSON.stringify(state);
  try { await refresh(); } catch { return; }
  if (page === 'home' && !document.hidden && JSON.stringify(state) !== before && state.agents.some(a => a.connected)) draw().catch(() => {});
}, 10000);
look();
window.addEventListener('hashchange', () => route().catch(() => {}));
(async () => {
  drawNav(); main.replaceChildren(el('p', { class: 'dim' }, t('loading')));
  try {
    await refresh(); job = await ask('job'); await route();
    const note = store.get('midas-note'); if (note) { store.set('midas-note', ''); toast(t(note)); }
    if (job.state === 'running') follow();
  } catch (e) { if (e.message) main.replaceChildren(empty(problem(e.message))); }
})();
