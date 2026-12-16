'use strict';

const $ = (id) => document.getElementById(id);
const list = $('docs'), empty = $('empty'), cards = new Map();
let status = {};

const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const mb = (b) => (b / 1048576).toFixed(b < 10485760 ? 1 : 0) + ' МБ';
const LABEL = {queued: 'В очереди', running: 'В работе', done: 'Готово', failed: 'Ошибка'};

async function api(url, opts) {
  const r = await fetch(url, opts);
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(j.detail || `HTTP ${r.status}`);
  return j;
}

function banner(text, err) {
  const b = $('banner');
  b.innerHTML = text; b.classList.toggle('hidden', !text); b.classList.toggle('error', !!err);
}

const keyLabel = (has, src) => !has ? 'нет ключа' : src === 'env' ? 'ключ из окружения' : 'ключ в файле';

async function refreshStatus() {
  status = await api('/api/docs/status');
  const ks = status.key_sources || {};
  const cv = status.custom_vlm || {};
  const customTxt = cv.configured ? `${cv.name}${cv.has_key ? ' (ключ задан)' : ' (без ключа)'}` : 'не настроен';
  $('status-info').textContent = `Marker: ${status.marker_ready ? 'установлен' : 'установится при первом PDF'} · DeepSeek: ${keyLabel(status.has_key, ks.deepseek)} · OpenRouter: ${keyLabel(status.has_or_key, ks.openrouter)}${status.proxy && status.proxy.active ? ' через прокси ' + status.proxy.active : (status.proxy && status.proxy.exists ? ' (файл прокси неверен!)' : '')} · Свой API: ${customTxt}`;
  if (ks.keys_file) document.querySelectorAll('.keys-file').forEach((e) => { e.textContent = ks.keys_file; });
  if ($('custom-url') && !$('custom-url').dataset.dirty) {
    $('custom-url').value = cv.url || '';
    $('custom-model').value = cv.model || '';
    $('custom-name').value = (cv.configured && cv.name && cv.name !== (cv.model || '').split('/').pop()) ? cv.name : '';
  }
  const cOpt = $('opt-engine')?.querySelector('option[value="custom"]');
  if (cOpt) cOpt.textContent = cv.configured ? `${cv.name} (по картинке страницы)` : 'Свой OpenAI-API (GigaChat Omni / SGLang / Ollama)';
  if (!status.marker_ready) banner('Окружение Marker ещё не установлено — оно скачается и настроится автоматически при загрузке первого PDF (~5 ГБ, разовая операция).', false);
  else banner('');
  syncEngine();
}

function card(doc) {
  let el = cards.get(doc.id);
  if (!el) {
    el = document.createElement('article'); el.className = 'job';
    list.prepend(el); cards.set(doc.id, el);
  }
  empty.classList.add('hidden');
  const s = doc.summary, files = doc.files || [];
  const names = {stats: 'Статистика (JSON)', md: 'Markdown (Marker)', checked: 'Markdown после проверки', issues: 'Замечания (JSON)', brief: 'Справка', bundle: 'Всё одним архивом (md + рисунки)', plan: 'План страниц', report: 'Отчёт запуска', analysis: 'Анализ страниц'};
  const exts = {stats: '.json', md: '.md', checked: '.md', issues: '.json', brief: '.json', bundle: '.zip', plan: '.json', report: '.json', analysis: '.json'};
  let extra = '';
  if (doc.status === 'done' && s) {
    extra = `<div class="job-message">${s.pages} стр.` + (s.checked
      ? ` · замечаний: ${s.issues} (уверенных: ${s.high})` + (s.failed_pages?.length ? ` · не проверены стр.: ${s.failed_pages.join(', ')}` : '')
        + (s.rejected_pages ? ` · правок отклонено: ${s.rejected_pages}` : '')
      : ' · без проверки') + (s.formulas != null ? ` · формул: ${s.formulas}, таблиц: ${s.tables}` + (s.flagged ? ` · <b>страниц с флагами: ${s.flagged}</b>` : '') : '') + '</div>';
  }
  el.innerHTML = `
    <div class="job-head"><div class="job-title"><span class="job-name">${esc(doc.filename)}</span>
      <span class="job-meta">${mb(doc.size)}${doc.opts.check ? (doc.opts.check_engine === 'qwen' ? ' · проверка Qwen по картинке' : doc.opts.check_engine === 'deepseek_vl' ? ' · проверка DeepSeek по картинке' : doc.opts.check_engine === 'custom' ? ' · проверка через свой API' : ' · проверка DeepSeek') : ''}${doc.opts.force_ocr ? ' · force OCR' : ''}</span></div>
      <span class="badge ${doc.status}">${LABEL[doc.status] || doc.status}</span></div>
    <div class="progress"><div class="progress-bar" style="width:${Math.round(doc.progress * 100)}%"></div></div>
    <div class="job-message">${esc(doc.stage)}${liveText(doc.live)}</div>
    ${doc.error ? `<div class="job-error" style="white-space:pre-wrap">${esc(doc.error)}</div>` : ''}
    ${extra}
    ${files.length ? `<div class="doc-group"><div class="doc-group-title">Скачать</div><div class="doc-links">${files.map((k) => `<a href="/api/docs/${doc.id}/files/${k}">${names[k]}${exts[k] ? ` <small>${exts[k]}</small>` : ''}</a>`).join('')}</div></div>` : ''}
    <div class="doc-group"><div class="doc-links">
      ${doc.status === 'done' && files.includes('stats') ? `<button class="ghost" data-act="stats">Статистика</button>` : ''}
      ${doc.status === 'done' && files.includes('issues') ? `<button class="ghost" data-act="issues">Показать замечания</button>` : ''}
      ${doc.status === 'failed' ? `<button class="ghost" data-act="retry">Повторить</button>` : ''}
      ${doc.status !== 'running' ? `<button class="ghost" data-act="del">Убрать</button>` : ''}</div></div>
    <div class="issues"></div><div class="stats"></div>`;
  el.querySelectorAll('[data-act]').forEach((b) => b.onclick = () => act(doc, b.dataset.act, el));
  if (doc.status === 'queued' || doc.status === 'running') poll(doc.id);
}

async function act(doc, what, el) {
  try {
    if (what === 'retry') card((await api(`/api/docs/${doc.id}/retry`, {method: 'POST'})).doc);
    if (what === 'del') { await api(`/api/docs/${doc.id}`, {method: 'DELETE'}); el.remove(); cards.delete(doc.id); }
    if (what === 'stats') {
      const box = el.querySelector('.stats');
      if (box.innerHTML) { box.innerHTML = ''; return; }
      box.innerHTML = renderStats(await (await fetch(`/api/docs/${doc.id}/files/stats`)).json());
    }
    if (what === 'issues') {
      const items = await (await fetch(`/api/docs/${doc.id}/files/issues`)).json();
      el.querySelector('.issues').innerHTML = items.length
        ? '<ul class="issue-list">' + items.map((i) => `<li class="${i.confidence === 'low' ? 'low' : ''}"><b>стр. ${i.page}</b> · ${esc(i.kind)} · ${esc(i.problem)}${i.where ? ` — <code>${esc(i.where)}</code>` : ''}${i.fix ? `<br>→ ${esc(i.fix)}` : ''}${i.confidence === 'low' ? ' <i>(не уверен, не применено)</i>' : ''}</li>`).join('') + '</ul>'
        : '<p class="field-hint">Замечаний нет.</p>';
    }
  } catch (e) { banner(esc(e.message), true); }
}

const clock = (v) => v == null ? '—' : `${Math.floor(v / 60)}:${String(Math.round(v % 60)).padStart(2, '0')}`;
function liveText(l) {
  if (!l) return '';
  if (l.total == null) return ` — ${esc(l.title)} ${l.pct}%`;
  return ` — <b>${esc(l.title)}</b>: ${l.n} из ${l.total} (${l.pct}%)` + (l.elapsed != null ? ` · прошло ${clock(l.elapsed)}` : '') + (l.eta != null && l.n < l.total ? ` · осталось ~${clock(l.eta)}` : '');
}
const pct = (v) => v == null ? '—' : Math.round(v * 100) + '%';
const sec = (v) => v == null ? '—' : v >= 90 ? `${Math.floor(v / 60)} мин ${Math.round(v % 60)} с` : `${v} с`;

const CLASS_RU = {digital: 'цифровая', scan: 'скан', figure: 'рисунок', blank: 'пустая'};

function renderStats(st) {
  const t = st.total, tm = st.timings || {};
  const tile = (k, v, hint) => `<div class="tile" title="${esc(hint || '')}"><b>${v}</b><span>${k}</span></div>`;
  let h = '<div class="tiles">'
    + tile('страниц', t.pages) + tile('слов', t.words) + tile('формул', t.formulas, 'блочные и строчные')
    + tile('с ошибкой скобок', t.formulas_bad, 'несбалансированные { } или \\left/\\right') + tile('таблиц', t.tables)
    + tile('кривых строк таблиц', t.ragged_rows, 'число столбцов не совпадает с заголовком')
    + tile('рисунков', t.figures, `файлов картинок: ${t.image_files}`) + tile('заголовков', t.headings)
    + tile('слов кириллица+латиница', t.mixed_words, 'признак OCR-подмен букв')
    + tile('страниц с текстовым слоем', `${t.pages_with_layer}/${t.pages}`)
    + tile('слова слоя найдены', pct(t.layer_word_recall), 'доля слов текстового слоя PDF, найденных в выводе')
    + tile('числа вывода есть в слое', pct(t.layer_num_precision), 'доля чисел вывода, встречающихся в текстовом слое')
    + tile('страниц с флагами', t.pages_flagged) + tile('Marker', sec(tm.marker), `${t.sec_per_page} с на страницу`)
    + (tm.check ? tile('проверка ' + ((st.check && st.check.engine) || 'DeepSeek'), sec(tm.check)) : '') + '</div>';
  const mk = st.marker;
  if (mk) {
    h += `<p class="field-hint">Время: ожидание GPU ${sec(Math.round(mk.wait))} · загрузка моделей ${sec(Math.round(mk.load_models))} · распознавание ${sec(Math.round(mk.convert))}.`
      + (Object.keys(t.methods || {}).length ? ' Источник текста по страницам: ' + Object.entries(t.methods).map(([a, b]) => `${esc(a)} — ${b}`).join(', ') + '.' : '')
      + (Object.keys(t.blocks || {}).length ? ' Блоков: ' + Object.entries(t.blocks).sort((a, b) => b[1] - a[1]).map(([a, b]) => `${esc(a)} ${b}`).join(', ') + '.' : '') + '</p>';
    const rows = Object.entries(mk.steps || {});
    if (rows.length) h += '<table class="stat-table"><thead><tr><th>Этап Marker</th><th>запусков</th><th>элементов</th><th>секунд</th><th>элем./с</th></tr></thead><tbody>'
      + rows.sort((a, b) => b[1].seconds - a[1].seconds).map(([k, v]) => `<tr><td>${esc(k)}</td><td>${v.bars}</td><td>${v.items}</td><td>${v.seconds}</td><td>${v.seconds ? (v.items / v.seconds).toFixed(1) : '—'}</td></tr>`).join('') + '</tbody></table>';
  }
  const pl = st.plan;
  if (pl && (pl.segments.length || pl.note)) {
    const cls = Object.entries(pl.classes || {}).map(([a, b]) => `${esc(CLASS_RU[a] || a)} ${b}`).join(', ');
    h += `<p class="field-hint"><b>План (${pl.mode === 'custom' ? 'свой' : pl.mode === 'auto' ? 'автоматический' : 'без плана'})</b>${cls ? ' · классы страниц: ' + cls : ''}`
      + (t.loops ? ` · <b>зацикливаний Marker: ${t.loops}</b> (не устранено: ${t.loops_unresolved})` : '') + '</p>'
      + (pl.note ? `<p class="job-error">${esc(pl.note)}</p>` : '')
      + '<table class="stat-table"><thead><tr><th>страницы</th><th>режим</th><th>причина</th></tr></thead><tbody>'
      + pl.segments.map((g) => `<tr><td>${esc(g.pages)}</td><td>${g.skip ? 'пропуск' : (g.force_ocr ? 'OCR' : 'текстовый слой') + (g.strip_existing_ocr ? ' + перезапись слоя' : '')}</td><td>${esc(g.reason || '')}</td></tr>`).join('')
      + '</tbody></table>'
      + (pl.warnings.length ? `<p class="field-hint">Предупреждения: ${pl.warnings.map(esc).join('; ')}</p>` : '');
  }
  if (st.check) {
    const k = Object.entries(st.check.by_kind || {}).map(([a, b]) => `${esc(a)}: ${b}`).join(', ');
    const cost = st.check.cost_usd != null ? `; токенов ${st.check.tokens_in}/${st.check.tokens_out}, ≈$${st.check.cost_usd}` : '';
    h += `<p class="field-hint">${esc(st.check.engine || 'DeepSeek')}: замечаний ${st.check.issues} (уверенных ${st.check.high})${k ? ' — ' + k : ''}; правок отклонено: ${st.check.rejected_pages}${cost}.</p>`;
  }
  h += '<table class="stat-table"><thead><tr><th>стр.</th><th>знаков</th><th>слов</th><th>формул</th><th>таблиц</th><th>рис.</th><th>класс</th><th>режим</th><th>путь</th><th>источник</th><th>блоки</th><th>слов слоя</th><th>чисел в слое</th><th>флаги</th></tr></thead><tbody>'
    + st.pages.map((p, i) => `<tr class="${p.flags.length ? 'flag' : ''}"><td>${i + 1}</td><td>${p.chars}</td><td>${p.words}</td><td>${p.formulas}${p.formulas_bad ? ` (<b>${p.formulas_bad}</b> с ошибкой)` : ''}</td><td>${p.tables}${p.ragged_rows ? ` (<b>${p.ragged_rows}</b> крив.)` : ''}</td><td>${p.figures}</td><td>${esc(CLASS_RU[p.class] || p.class || '—')}</td><td>${esc(p.config || '—')}</td><td>${esc(p.route || '—')}</td><td>${esc(p.method || '—')}</td><td>${Object.entries(p.blocks || {}).map(([a, b]) => esc(a) + ' ' + b).join(', ')}</td><td>${pct(p.layer_word_recall)}</td><td>${pct(p.layer_num_precision)}</td><td>${p.flags.map(esc).join('; ')}${p.mixed_examples.length ? ` <code>${p.mixed_examples.map(esc).join(', ')}</code>` : ''}</td></tr>`).join('')
    + '</tbody></table>';
  return h;
}

const polling = new Set();
async function poll(id) {
  if (polling.has(id)) return;
  polling.add(id);
  try {
    for (;;) {
      await new Promise((r) => setTimeout(r, 1500));
      const d = (await api(`/api/docs/${id}`)).doc;
      card(d);
      if (d.status === 'done' || d.status === 'failed') {
        refreshStatus();
        break;
      }
    }
  } catch (e) { /* документ удалён */ } finally { polling.delete(id); }
}

async function upload(files) {
  for (const f of files) {
    const q = new URLSearchParams({check: $('opt-check').checked, force_ocr: $('opt-ocr').checked,
      brief: $('opt-brief').checked, check_engine: $('opt-engine').value, langs: $('opt-langs').value.trim(), auto_plan: $('opt-plan').checked});
    const fd = new FormData(); fd.append('file', f);
    const pf = $('plan-input').files[0]; if (pf) fd.append('plan_file', pf);
    try { card((await api('/api/docs?' + q, {method: 'POST', body: fd})).doc); }
    catch (e) { banner(`${esc(f.name)}: ${esc(e.message)}`, true); }
  }
}

$('file-input').onchange = (e) => { upload([...e.target.files]); e.target.value = ''; };
const dz = $('dropzone');
['dragenter', 'dragover'].forEach((t) => dz.addEventListener(t, (e) => { e.preventDefault(); dz.classList.add('dragover'); }));
['dragleave', 'drop'].forEach((t) => dz.addEventListener(t, (e) => { e.preventDefault(); dz.classList.remove('dragover'); }));
dz.addEventListener('drop', (e) => upload([...e.dataTransfer.files].filter((f) => /\.pdf$/i.test(f.name))));
function syncEngine() {
  const eng = $('opt-engine').value, q = eng === 'qwen', v = eng === 'deepseek_vl', c = eng === 'custom';
  $('privacy').hidden = !$('opt-check').checked;
  $('privacy-ds').hidden = q || v || c; $('privacy-qwen').hidden = !q; $('privacy-dsv').hidden = !v;
  if ($('privacy-custom')) $('privacy-custom').hidden = !c;
  $('opt-brief').disabled = q || v || c;
  const ready = c ? (status.custom_vlm && status.custom_vlm.configured) : (q ? status.has_or_key : status.has_key);
  $('opt-check').title = ready ? '' : (c ? 'Сначала укажи URL и модель в блоке «Свой OpenAI-совместимый API»' : 'Сначала задай ключ');
}
$('opt-check').onchange = syncEngine;
$('opt-engine').onchange = syncEngine;
const keyPost = async (provider, key) => { try { await api('/api/docs/key', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({key, provider})}); refreshStatus(); } catch (e) { banner(esc(e.message), true); } };
$('or-key-save').onclick = async () => { await keyPost('openrouter', $('or-key-input').value); $('or-key-input').value = ''; };
$('or-key-clear').onclick = () => keyPost('openrouter', '');
$('key-save').onclick = async () => { try { await api('/api/docs/key', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({key: $('key-input').value})}); $('key-input').value = ''; refreshStatus(); } catch (e) { banner(esc(e.message), true); } };
$('key-clear').onclick = async () => { await api('/api/docs/key', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({key: ''})}); refreshStatus(); };
if ($('custom-save')) {
  ['custom-url', 'custom-model', 'custom-name'].forEach((id) => {
    $(id).oninput = () => { $('custom-url').dataset.dirty = '1'; };
  });
  $('custom-save').onclick = async () => {
    try {
      const payload = { url: $('custom-url').value.trim(), model: $('custom-model').value.trim(), name: $('custom-name').value.trim() };
      const k = $('custom-key').value.trim();
      if (k) payload.key = k;
      await api('/api/docs/custom-vlm', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(payload)});
      $('custom-key').value = '';
      delete $('custom-url').dataset.dirty;
      refreshStatus();
    } catch (e) { banner(esc(e.message), true); }
  };
  $('custom-clear').onclick = async () => {
    try {
      await api('/api/docs/custom-vlm', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({url: '', model: '', name: '', key: ''})});
      $('custom-key').value = '';
      delete $('custom-url').dataset.dirty;
      refreshStatus();
    } catch (e) { banner(esc(e.message), true); }
  };
}

(async () => {
  await refreshStatus();
  (await api('/api/docs')).docs.reverse().forEach(card);
})();
