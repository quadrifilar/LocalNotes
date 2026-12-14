'use strict';

const jobsEl = document.getElementById('jobs');
const emptyEl = document.getElementById('empty');
const dropzone = document.getElementById('dropzone');
const fileInput = document.getElementById('file-input');
const template = document.getElementById('job-template');

const cards = new Map();   // jobId -> element
const streams = new Map(); // jobId -> EventSource
const liveTimers = new Map(); // jobId -> { receivedAt, elapsed, eta, pct }

const FILE_LABELS = { md: 'Конспект MD', html: 'Конспект HTML', 'summary.md': 'AI-конспект MD', 'summary.html': 'AI-конспект HTML', 'slides.pdf': 'Слайды PDF', 'slides.zip': 'Слайды ZIP', 'slides.json': 'Слайды JSON', bundle: 'Всё архивом (ZIP)' };
const optEngine = document.getElementById('opt-engine');
const optSlides = document.getElementById('opt-slides');
const optSummarize = document.getElementById('opt-summarize');
const optSumProvider = document.getElementById('opt-sum-provider');
const optSumPreset = document.getElementById('opt-sum-preset');
let lastSystemInfo = null;
optEngine.onchange = () => { if (lastSystemInfo) renderSystemHeader(lastSystemInfo); };
optSlides.onchange = () => document.getElementById('slides-extra').classList.toggle('hidden', !optSlides.checked);
optSummarize.onchange = () => {
  document.getElementById('summary-extra').classList.toggle('hidden', !optSummarize.checked);
  document.getElementById('summary-hint').classList.toggle('hidden', !optSummarize.checked);
};

function slideOptions() {
  const base = {
    engine: optEngine.value,
    summarize_notes: optSummarize.checked,
    summary_provider: optSumProvider.value,
    summary_preset: optSumPreset.value,
  };
  return optSlides.checked
    ? { ...base, slides: true, sensitivity: document.getElementById('opt-sens').value,
        min_seconds: Number(document.getElementById('opt-minsec').value) || 3 }
    : { ...base, slides: false };
}

function slideQuery() {
  const o = slideOptions();
  const params = new URLSearchParams({ engine: o.engine });
  if (o.slides) {
    params.set('slides', 'true');
    params.set('sensitivity', o.sensitivity);
    params.set('min_seconds', String(o.min_seconds));
  }
  if (o.summarize_notes) {
    params.set('summarize_notes', 'true');
    params.set('summary_provider', o.summary_provider);
    params.set('summary_preset', o.summary_preset);
  }
  return '?' + params.toString();
}

// --- Форматирование ---------------------------------------------------------

function formatDuration(seconds) {
  if (!seconds) return '';
  const total = Math.round(seconds);
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  const s = total % 60;
  const pad = (n) => String(n).padStart(2, '0');
  return h > 0 ? `${h}:${pad(m)}:${pad(s)}` : `${m}:${pad(s)}`;
}

function formatSize(bytes) {
  if (!bytes) return '';
  const units = ['Б', 'КБ', 'МБ', 'ГБ'];
  let value = bytes;
  let unit = 0;
  while (value >= 1024 && unit < units.length - 1) {
    value /= 1024;
    unit += 1;
  }
  return `${value.toFixed(value < 10 && unit > 0 ? 1 : 0)} ${units[unit]}`;
}

// --- Отрисовка --------------------------------------------------------------

function cardFor(jobId) {
  let card = cards.get(jobId);
  if (!card) {
    card = template.content.firstElementChild.cloneNode(true);
    card.dataset.jobId = jobId;
    jobsEl.prepend(card);
    cards.set(jobId, card);
  }
  emptyEl.classList.add('hidden');
  return card;
}

function formatClock(seconds) {
  if (seconds == null || !Number.isFinite(seconds)) return '';
  const total = Math.max(0, Math.round(seconds));
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  const s = total % 60;
  const pad = (n) => String(n).padStart(2, '0');
  return h > 0 ? `${h}:${pad(m)}:${pad(s)}` : `${m}:${pad(s)}`;
}

function renderTimingEl(card, state) {
  const el = card.querySelector('.job-timing');
  if (!el) return;
  if (!state) { el.textContent = ''; return; }
  const dt = (Date.now() - state.receivedAt) / 1000;
  const elapsed = state.elapsed + dt;
  const parts = [];
  if (state.pct != null) parts.push(`${state.pct}%`);
  parts.push(`прошло ${formatClock(elapsed)}`);
  if (state.eta != null && state.eta > 0.5) {
    const rem = Math.max(0, state.eta - dt);
    parts.push(`осталось ~${formatClock(rem)}`);
  }
  el.textContent = parts.join(' · ');
}

setInterval(() => {
  for (const [jobId, state] of liveTimers) {
    const card = cards.get(jobId);
    if (!card) { liveTimers.delete(jobId); continue; }
    renderTimingEl(card, state);
  }
}, 1000);

function render(job) {
  const card = cardFor(job.id);
  const meta = [formatSize(job.size_bytes), formatDuration(job.duration)]
    .filter(Boolean)
    .join(' · ');

  card.querySelector('.job-name').textContent = job.filename;
  const metaEl = card.querySelector('.job-meta');
  metaEl.textContent = job.batch_id ? `${meta} · ${job.output_folder}` : meta;
  metaEl.title = job.output_folder || '';

  const badge = card.querySelector('.badge');
  badge.textContent = job.stage_label || job.stage;
  badge.className = `badge ${job.status}`;

  const pct = Math.round((job.progress || 0) * 100);
  const progress = card.querySelector('.progress');
  const bar = card.querySelector('.progress-bar');
  bar.style.width = `${pct}%`;
  progress.classList.toggle('hidden', isTerminal(job));

  const message = card.querySelector('.job-message');
  message.textContent = job.status === 'done' ? (job.message || '').replace(/^Готово\s*·?\s*/, '') : (job.message || '');

  if (job.status === 'running' && job.timing) {
    const state = {
      receivedAt: Date.now(),
      elapsed: Number(job.timing.elapsed) || 0,
      eta: job.timing.eta != null ? Number(job.timing.eta) : null,
      pct,
    };
    liveTimers.set(job.id, state);
    renderTimingEl(card, state);
  } else {
    liveTimers.delete(job.id);
    renderTimingEl(card, null);
  }

  card.querySelector('.job-error').textContent = job.error || '';

  const actions = card.querySelector('.job-actions');
  actions.replaceChildren();

  for (const file of job.files || []) {
    const link = document.createElement('a');
    link.href = `/api/jobs/${job.id}/files/${file.kind}`;
    link.textContent = FILE_LABELS[file.kind] || file.kind.toUpperCase();
    link.title = file.name;
    link.download = file.name || '';
    actions.append(link);
  }

  if (job.status === 'failed') {
    const retry = document.createElement('button');
    retry.textContent = 'Повторить';
    retry.onclick = () => retryJob(job.id);
    actions.append(retry);
  }

  if (job.status === 'cancelled') {
    const retry = document.createElement('button');
    retry.textContent = 'Обработать';
    retry.onclick = () => retryJob(job.id);
    actions.append(retry);
  }

  if (job.status === 'done') {
    const hasSummary = (job.files || []).some((f) => f.kind === 'summary.md');
    const sumBtn = document.createElement('button');
    sumBtn.textContent = hasSummary ? 'Пересобрать AI-конспект' : 'Собрать AI-конспект';
    sumBtn.title = 'Использует выбранные выше модель и формат (без повторного распознавания речи)';
    sumBtn.onclick = () => summarizeJob(job.id, sumBtn, card);
    actions.append(sumBtn);
  }

  if (isTerminal(job)) {
    const remove = document.createElement('button');
    remove.textContent = 'Убрать из списка';
    remove.title = 'Файлы на диске остаются на месте';
    remove.onclick = () => deleteJob(job.id);
    actions.append(remove);
  }
}

function isTerminal(job) {
  return ['done', 'failed', 'cancelled'].includes(job.status);
}

// --- Поток прогресса --------------------------------------------------------

function watch(jobId) {
  if (streams.has(jobId)) return;
  const source = new EventSource(`/api/jobs/${jobId}/events`);
  streams.set(jobId, source);

  source.onmessage = (event) => {
    const job = JSON.parse(event.data);
    render(job);
    if (job.status === 'done') {
    const hasSummary = (job.files || []).some((f) => f.kind === 'summary.md');
    const sumBtn = document.createElement('button');
    sumBtn.textContent = hasSummary ? 'Пересобрать AI-конспект' : 'Собрать AI-конспект';
    sumBtn.title = 'Использует выбранные выше модель и формат (без повторного распознавания речи)';
    sumBtn.onclick = () => summarizeJob(job.id, sumBtn, card);
    actions.append(sumBtn);
  }

  if (isTerminal(job)) {
      source.close();
      streams.delete(jobId);
    }
  };

  source.onerror = () => {
    // Соединение оборвалось — браузер переподключится сам, но если задача
    // уже завершилась, поток закрыт сервером и переподключаться незачем.
    if (source.readyState === EventSource.CLOSED) streams.delete(jobId);
  };
}

// --- Действия ---------------------------------------------------------------

async function retryJob(jobId) {
  const response = await fetch(`/api/jobs/${jobId}/retry`, { method: 'POST' });
  const data = await response.json();
  render(data.job);
  watch(jobId);
}

async function summarizeJob(jobId, btn, card) {
  const prevText = btn.textContent;
  btn.disabled = true;
  btn.textContent = 'Собираю конспект…';
  card.querySelector('.job-error').textContent = '';
  try {
    const data = await postJson(`/api/jobs/${jobId}/summarize`, {
      provider: optSumProvider.value,
      preset: optSumPreset.value,
    });
    render(data.job);
    const s = data.summary || {};
    if (s.model) {
      const msg = card.querySelector('.job-message');
      msg.textContent = `AI-конспект готов (${s.model}${s.used_slides ? ', со слайдами' : ''}${s.tokens_in ? `, токенов ${s.tokens_in}/${s.tokens_out}` : ''})`;
    }
  } catch (error) {
    card.querySelector('.job-error').textContent = error.message;
    btn.disabled = false;
    btn.textContent = prevText;
  }
}

async function deleteJob(jobId) {
  await fetch(`/api/jobs/${jobId}`, { method: 'DELETE' });
  streams.get(jobId)?.close();
  streams.delete(jobId);
  liveTimers.delete(jobId);
  cards.get(jobId)?.remove();
  cards.delete(jobId);
  if (cards.size === 0) emptyEl.classList.remove('hidden');
}

function upload(file) {
  // XHR, а не fetch: только он даёт прогресс отправки, а видео бывает на гигабайты.
  const form = new FormData();
  form.append('file', file);

  const placeholder = {
    id: `pending-${Math.random().toString(36).slice(2)}`,
    filename: file.name,
    size_bytes: file.size,
    status: 'running',
    stage: 'uploading',
    stage_label: 'Загружаю',
    progress: 0,
    message: '',
    files: [],
  };
  render(placeholder);

  const request = new XMLHttpRequest();
  request.open('POST', '/api/jobs' + slideQuery());

  request.upload.onprogress = (event) => {
    if (!event.lengthComputable) return;
    placeholder.progress = event.loaded / event.total;
    placeholder.message = `${formatSize(event.loaded)} из ${formatSize(event.total)}`;
    render(placeholder);
  };

  request.onload = () => {
    cards.get(placeholder.id)?.remove();
    cards.delete(placeholder.id);

    if (request.status >= 400) {
      let detail = 'Не удалось загрузить файл';
      try { detail = JSON.parse(request.responseText).detail || detail; } catch { /* ignore */ }
      render({ ...placeholder, status: 'failed', stage: 'failed',
               stage_label: 'Ошибка', error: detail, progress: 0 });
      return;
    }

    const { job } = JSON.parse(request.responseText);
    render(job);
    if (!isTerminal(job)) watch(job.id);
  };

  request.onerror = () => {
    render({ ...placeholder, status: 'failed', stage: 'failed',
             stage_label: 'Ошибка', error: 'Соединение с сервером потеряно' });
  };

  request.send(form);
}

// --- Drag & drop ------------------------------------------------------------

for (const type of ['dragenter', 'dragover']) {
  dropzone.addEventListener(type, (event) => {
    event.preventDefault();
    dropzone.classList.add('dragover');
  });
}

for (const type of ['dragleave', 'drop']) {
  dropzone.addEventListener(type, (event) => {
    event.preventDefault();
    dropzone.classList.remove('dragover');
  });
}

dropzone.addEventListener('drop', (event) => {
  for (const file of event.dataTransfer.files) upload(file);
});

fileInput.addEventListener('change', () => {
  for (const file of fileInput.files) upload(file);
  fileInput.value = '';
});

// Файл, брошенный мимо зоны, не должен открываться в браузере как видео.
window.addEventListener('dragover', (e) => e.preventDefault());
window.addEventListener('drop', (e) => e.preventDefault());

// --- Режим «папка целиком» --------------------------------------------------

const folderPath = document.getElementById('folder-path');
const optRecursive = document.getElementById('opt-recursive');
const optOverwrite = document.getElementById('opt-overwrite');
const btnScan = document.getElementById('btn-scan');
const btnStart = document.getElementById('btn-start');
const scanResult = document.getElementById('scan-result');
const batchBar = document.getElementById('batch-bar');

let activeBatch = null;

for (const tab of document.querySelectorAll('.tab')) {
  tab.onclick = () => {
    for (const other of document.querySelectorAll('.tab')) other.classList.remove('active');
    tab.classList.add('active');
    const folder = tab.dataset.mode === 'folder';
    document.getElementById('mode-file').classList.toggle('hidden', folder);
    document.getElementById('mode-folder').classList.toggle('hidden', !folder);
  };
}

function folderRequest() {
  return {
    ...slideOptions(),
    path: folderPath.value,
    recursive: optRecursive.checked,
    overwrite: optOverwrite.checked,
  };
}

async function postJson(url, body) {
  const response = await fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.detail || `Ошибка ${response.status}`);
  return data;
}

function showScanError(message) {
  btnStart.classList.add('hidden');
  scanResult.innerHTML = '';
  const line = document.createElement('div');
  line.className = 'error';
  line.textContent = message;
  scanResult.append(line);
}

btnScan.onclick = async () => {
  btnScan.disabled = true;
  btnScan.textContent = 'Ищу…';
  try {
    const data = await postJson('/api/scan', folderRequest());
    renderScan(data);
  } catch (error) {
    showScanError(error.message);
  } finally {
    btnScan.disabled = false;
    btnScan.textContent = 'Найти видео';
  }
};

function renderScan(data) {
  scanResult.innerHTML = '';

  const summary = document.createElement('div');
  summary.className = 'summary';
  summary.textContent = data.total === 0
    ? 'Видео не найдено'
    : `Найдено ${data.total} ${plural(data.total, 'файл', 'файла', 'файлов')}` +
      `, к обработке ${data.pending} (${formatSize(data.total_size)})`;
  scanResult.append(summary);

  if (data.already_done > 0) {
    const note = document.createElement('div');
    note.className = 'note';
    note.textContent = optOverwrite.checked
      ? `${data.already_done} уже с конспектами — будут перезаписаны`
      : `${data.already_done} уже с конспектами — пропущу`;
    scanResult.append(note);
  }

  if (data.files.length) {
    const list = document.createElement('div');
    list.className = 'scan-list';
    for (const file of data.files) {
      const row = document.createElement('div');
      const skipped = file.done && !optOverwrite.checked;
      row.className = skipped ? 'skip' : '';
      row.textContent = `${skipped ? '· ' : ''}${file.relative}`;
      row.title = file.path;
      list.append(row);
    }
    scanResult.append(list);
    if (data.truncated) {
      const note = document.createElement('div');
      note.className = 'note';
      note.textContent = 'Показаны первые 500; обработаны будут все.';
      scanResult.append(note);
    }
  }

  btnStart.classList.toggle('hidden', data.pending === 0);
  btnStart.textContent = `Обработать ${data.pending} ${plural(data.pending, 'файл', 'файла', 'файлов')}`;
}

function plural(n, one, few, many) {
  const mod10 = n % 10;
  const mod100 = n % 100;
  if (mod10 === 1 && mod100 !== 11) return one;
  if (mod10 >= 2 && mod10 <= 4 && (mod100 < 12 || mod100 > 14)) return few;
  return many;
}

btnStart.onclick = async () => {
  btnStart.disabled = true;
  try {
    const data = await postJson('/api/batches', folderRequest());
    activeBatch = data.batch.batch_id;
    btnStart.classList.add('hidden');
    scanResult.innerHTML = '';
    await refreshJobs();
    pollBatch();
  } catch (error) {
    showScanError(error.message);
  } finally {
    btnStart.disabled = false;
  }
};

function renderBatch(batch) {
  batchBar.classList.remove('hidden');
  batchBar.innerHTML = '';

  const head = document.createElement('div');
  head.className = 'head';

  const title = document.createElement('div');
  title.className = 'title';
  title.textContent = `Пакет: ${batch.finished} из ${batch.total}` +
    (batch.failed ? ` · ошибок ${batch.failed}` : '') +
    (batch.cancelled ? ` · отменено ${batch.cancelled}` : '');
  head.append(title);

  if (batch.active) {
    const cancel = document.createElement('button');
    cancel.textContent = 'Отменить остальные';
    cancel.onclick = async () => {
      await fetch(`/api/batches/${batch.batch_id}/cancel`, { method: 'POST' });
      pollBatch();
    };
    head.append(cancel);
  }

  batchBar.append(head);

  const progress = document.createElement('div');
  progress.className = 'progress';
  const bar = document.createElement('div');
  bar.className = 'progress-bar';
  bar.style.width = `${Math.round(batch.progress * 100)}%`;
  progress.append(bar);
  batchBar.append(progress);

  if (batch.current) {
    const current = document.createElement('div');
    current.className = 'current';
    current.textContent = `Сейчас: ${batch.current}`;
    batchBar.append(current);
  }
}

async function pollBatch() {
  if (!activeBatch) return;
  try {
    const { batch, jobs: batchJobs } = await (await fetch(`/api/batches/${activeBatch}`)).json();
    renderBatch(batch);
    for (const job of batchJobs) {
      render(job);
      if (!isTerminal(job) && job.status === 'running') watch(job.id);
    }
    if (batch.active) setTimeout(pollBatch, 2000);
  } catch {
    setTimeout(pollBatch, 5000);
  }
}

// --- Состояние модели -------------------------------------------------------

const banner = document.getElementById('model-banner');

function renderModelStatus(info) {
  const status = info.model_status || {};

  if (status.state === 'checking') {
    banner.className = 'banner';
    banner.textContent = 'Проверяю модель распознавания…';
    return true;
  }

  if (status.state === 'downloading') {
    banner.className = 'banner';
    banner.innerHTML =
      `<b>Скачиваю модель ${info.model}</b> — ${status.progress}.<br>` +
      'Это разовая операция, дальше модель берётся из кеша. ' +
      'Файл можно загружать уже сейчас — он дождётся своей очереди.';
    return true;
  }

  if (status.state === 'failed') {
    banner.className = 'banner error';
    banner.textContent = `Не удалось скачать модель: ${status.error || 'неизвестная ошибка'}`;
    return false;
  }

  banner.className = 'banner hidden';
  return false;
}

function renderSystemHeader(info) {
  const eng = optEngine.value;
  const isGiga = eng === 'gigaam' || eng === 'gigaam_ctc';
  const desc = isGiga && info.gigaam_profile ? info.gigaam_profile.description : info.description;
  const activeModel = eng === 'gigaam_ctc'
    ? (info.gigaam_ctc_model || 'gigaam-v4-e2e-ctc')
    : (eng === 'gigaam' ? info.gigaam_model : info.model);
  document.getElementById('system-info').textContent =
    `${desc} · ${activeModel} · ${info.language || 'auto'}`;
}

async function pollSystem() {
  let info;
  try {
    info = await (await fetch('/api/system')).json();
  } catch {
    document.getElementById('system-info').textContent = 'сервер недоступен';
    return;
  }

  lastSystemInfo = info;
  if (!optEngine.dataset.initialized) {
    optEngine.value = info.asr_engine || 'whisper';
    optEngine.dataset.initialized = '1';
    for (const val of ['gigaam', 'gigaam_ctc']) {
      const gigaOpt = optEngine.querySelector(`option[value="${val}"]`);
      if (gigaOpt && info.gigaam_available === false) {
        gigaOpt.textContent += ' (обнови: --update)';
      }
    }
  }
  renderSystemHeader(info);
  const sp = info.summary_providers || {};
  const customOpt = optSumProvider.querySelector('option[value="custom"]');
  if (customOpt && sp.custom && sp.custom_name) {
    customOpt.textContent = `${sp.custom_name} (текст + слайды)`;
  }

  // Пока модель качается, обновляем баннер — иначе старт неотличим от зависания.
  if (renderModelStatus(info)) setTimeout(pollSystem, 2000);
}

// --- Старт ------------------------------------------------------------------

async function refreshJobs() {
  const { jobs } = await (await fetch('/api/jobs')).json();
  for (const job of jobs.slice().reverse()) {
    render(job);
    // Одиночные задачи слушаем через SSE, а в пакете — только текущую:
    // открывать сотню SSE-соединений на сотню файлов незачем, остальные
    // подтягивает опрос пакета.
    if (!isTerminal(job) && (!job.batch_id || job.status === 'running')) watch(job.id);
  }
  if (jobs.length === 0) emptyEl.classList.remove('hidden');
  return jobs;
}

async function init() {
  await pollSystem();
  const jobs = await refreshJobs();

  // Если сервис перезапустили посреди пакета — подхватываем его.
  const unfinished = jobs.find((job) => job.batch_id && !isTerminal(job));
  if (unfinished) {
    activeBatch = unfinished.batch_id;
    pollBatch();
  }
}

init();
