// Recording player: shows what a session recorded - requested images, command summaries,
// recorded notes and narration added afterwards. It never re-executes commands and never
// judges a session; scientific verification is `python -m viewer.pilot --replay`.
(function () {
  'use strict';
  const $ = id => document.getElementById(id);
  const KINDS = ['chapter', 'note', 'finding', 'decision'];
  // Hidden only on request and never renumbered; a failed step is never housekeeping.
  const housekeeping = e => e.ok && (e.name === 'cells.forget' || e.dryRun || e.duplicate);
  let data = null, visible = [], current = -1, playing = false, seq = 0, imageStatus = null;
  const images = new Map();  // src -> Promise<HTMLImageElement>, small LRU

  // ---- data -------------------------------------------------------------------
  function digest(entry) {
    if (!entry.ok || entry.dryRun) return null;
    if (['view.capture','review.next','review.previous'].includes(entry.name)) return entry.summary?.sha256 || null;
    if (entry.name === 'evidence.image') return entry.args?.sha256 || null;
    return null;
  }
  function checkNarration(narration, header, entries) {
    if (!narration) return {items: [], problems: []};
    const problems = [], byN = new Map(entries.map(e => [e.n, e]));
    if (narration.contract !== 'dasv.narration' || narration.version !== 1) return {items: [], problems: ['narration has an unsupported contract']};
    if (narration.session !== header.session) return {items: [], problems: ['narration belongs to another session']};
    const items = (narration.items || []).filter((item, i) => {
      const entry = byN.get(item.n), ok = entry && entry.operation === item.operation && KINDS.includes(item.kind) && typeof item.text === 'string';
      if (!ok) problems.push('narration item ' + (i + 1) + ' does not match step ' + item.n + ' / ' + item.operation);
      return ok;
    });
    return {items, problems};
  }
  // A full transcript (file picker) carries its images inline; watch pages embed a projection.
  function fromTranscript(transcript, narration) {
    if (transcript?.contract !== 'dasv.transcript' || !Array.isArray(transcript.entries)) throw new Error('not a DAS session transcript');
    return {contract: 'dasv.watch', version: 1, title: transcript.header.app + ' session ' + transcript.header.session,
      header: transcript.header, entries: transcript.entries, images: transcript.images || {}, narration: narration || null, problems: []};
  }

  // ---- text -------------------------------------------------------------------
  function describe(entry) {
    const s = entry.summary;
    if (!s) return '';
    if (entry.name === 'view.set' || entry.name === 'view.refresh') {
      const panels = s.panels || [], scenes = [...new Set(panels.map(p => p.scene))], lit = panels.map(p => p.highlighted).filter(Boolean);
      const legend = panels.find(p => p.legend?.length)?.legend.map(e => e.value + ' ' + e.count).join(', ');
      return panels.length + ' panel' + (panels.length === 1 ? '' : 's') + ' of ' + scenes.join(', ') +
        (lit.length ? ' | highlighted ' + lit.join(', ') : '') + (legend ? ' | ' + legend : '');
    }
    if (entry.name === 'columns.count') return (s.rows || []).map(r => r.value + ': ' + r.count).join(', ');
    if (entry.name === 'cells.select' && 'count' in s) return s.count + ' cells';
    if (entry.name === 'view.capture' || entry.name === 'evidence.image') return '';
    const text = JSON.stringify(s);
    return text.length > 300 ? text.slice(0, 300) + '...' : text;
  }
  const el = (tag, cls, text) => { const n = document.createElement(tag); if (cls) n.className = cls; if (text != null) n.textContent = text; return n; };
  function narrationBlock(item) {
    const block = el('div', 'narration'); block.append(el('small', null, 'Narration (added afterwards) - ' + item.kind));
    if (item.title) block.append(el('b', null, item.title + ' '));
    block.append(document.createTextNode(item.text)); return block;
  }

  // ---- images: lazy, cached, cancellable ----------------------------------------
  function loadImage(src) {
    if (images.has(src)) { const p = images.get(src); images.delete(src); images.set(src, p); return p; }
    const promise = new Promise((resolve, reject) => {
      const img = new Image(); img.decoding = 'async';
      img.onload = () => img.decode().then(() => resolve(img), () => resolve(img));
      img.onerror = () => reject(new Error('missing'));
      img.src = src;
    });
    promise.catch(() => images.delete(src));
    images.set(src, promise);
    while (images.size > 8) images.delete(images.keys().next().value);
    return promise;
  }
  function imageAt(index) {  // the newest recorded image at or before this step
    for (let i = index; i >= 0; i--) {
      const sha = digest(data.entries[i]);
      if (sha && data.images[sha]) return {index: i, src: data.images[sha], entry: data.entries[i]};
      if (sha) return {index: i, src: null, sha, entry: data.entries[i]};
    }
    return null;
  }
  function imageLabel(entry) { return entry.name === 'evidence.image' ? entry.args?.label || 'attached image' : entry.operation; }

  // ---- rendering ----------------------------------------------------------------
  function setStatus(kind, text) { imageStatus = kind; $('status').dataset.kind = kind; $('status').textContent = text; publish(); }
  function buildLog() {
    const log = $('log'); log.replaceChildren();
    const notes = new Map();
    for (const item of data.narration.items) { if (!notes.has(item.n)) notes.set(item.n, []); notes.get(item.n).push(item); }
    data.entries.forEach((entry, i) => {
      const own = notes.get(entry.n) || [];
      for (const item of own.filter(x => x.kind === 'chapter')) {
        const li = el('li', 'chapter'); li.dataset.chapter = i;
        li.append(el('h2', null, item.title || 'Chapter')); if (item.text) li.append(el('p', null, item.text)); log.append(li);
      }
      const li = el('li'); li.dataset.index = i;
      const head = el('div', 'head'); head.append(el('span', 'n', '#' + entry.n), el('span', 'name', entry.name), el('span', 'op', entry.operation || ''));
      if (digest(entry)) head.append(el('span', 'img', 'image'));
      li.append(head);
      if (!entry.ok) li.append(el('div', 'failed', 'FAILED: ' + (entry.error || 'error')));
      if (entry.duplicate) li.append(el('div', 'summary', 'retry of step ' + entry.duplicate_of));
      if (entry.dryRun) li.append(el('div', 'summary', 'dry run'));
      if (entry.note) li.append(el('div', 'note', entry.note));
      for (const item of own.filter(x => x.kind !== 'chapter')) li.append(narrationBlock(item));
      const text = describe(entry); if (text) li.append(el('div', 'summary', text));
      li.onclick = () => { stop(); show(i); };
      log.append(li);
    });
    applyFilter();
  }
  function applyFilter() {
    const hide = $('housekeeping').checked, narrated = new Set(data.narration.items.map(x => x.n));
    visible = data.entries.map((e, i) => i).filter(i => !hide || !housekeeping(data.entries[i]) || narrated.has(data.entries[i].n));
    for (const li of $('log').children) if (li.dataset.index !== undefined) li.hidden = !visible.includes(Number(li.dataset.index));
    $('scrub').max = Math.max(0, visible.length - 1);
    const marks = $('marks'); marks.replaceChildren();
    for (const item of data.narration.items.filter(x => x.kind === 'chapter')) {
      const at = visible.indexOf(data.entries.findIndex(e => e.n === item.n));
      if (at < 0 || visible.length < 2) continue;
      const mark = el('i'); mark.style.left = (100 * at / (visible.length - 1)) + '%'; mark.title = item.title || ''; marks.append(mark);
    }
    if (current >= 0 && !visible.includes(current)) current = visible.find(i => i > current) ?? visible.at(-1) ?? -1;
    controls();
  }
  function controls() {
    const at = visible.indexOf(current), total = visible.length;
    $('prev').disabled = !data || at <= 0; $('next').disabled = !data || at >= total - 1; $('play').disabled = !data || !total;
    $('play').textContent = playing ? 'Pause' : 'Play'; $('scrub').disabled = !data || !total; $('scrub').value = Math.max(0, at);
    $('position').textContent = current < 0 ? '-' : 'step #' + data.entries[current].n + ' (' + (at + 1) + '/' + total + ')';
    for (const li of $('log').children) {
      if (Number(li.dataset.index) === current && li.dataset.index !== undefined) { li.setAttribute('aria-current', 'step'); li.scrollIntoView({block: 'nearest'}); }
      else li.removeAttribute('aria-current');
    }
  }
  // Show one step. A newer call cancels an older pending image load (seq token).
  async function show(index) {
    if (!data || index < 0 || index >= data.entries.length || !visible.length) return;
    // A hidden housekeeping step shows as the visible step it belongs after.
    if (!visible.includes(index)) index = [...visible].reverse().find(i => i < index) ?? visible[0];
    const token = ++seq; current = index; controls();
    const entry = data.entries[index], found = imageAt(index), caption = $('caption'), frame = $('frame');
    caption.replaceChildren(el('span', null, 'Step #' + entry.n + ' - ' + entry.name + (entry.operation ? ' (' + entry.operation + ')' : '')));
    if (!found) { frame.replaceChildren(el('div', 'empty', 'No image recorded yet. This pane stays empty until the session captures one; drag the divider to give the log more room.')); setStatus('ready', 'Ready'); prefetch(index); return; }
    caption.append(el('span', null, found.index === index ? ' | image: ' + imageLabel(found.entry) : ' | showing image from step #' + found.entry.n + ' (' + imageLabel(found.entry) + ')'));
    if (!found.src) { frame.replaceChildren(el('div', 'empty failed', 'Recorded image ' + found.sha + ' is not available in this page.')); setStatus('missing', 'Image missing'); return; }
    if (frame.dataset.src === found.src) { setStatus('ready', 'Ready'); prefetch(index); return; }
    setStatus('loading', 'Loading image...');
    const started = performance.now(), slow = setInterval(() => { if (token === seq) setStatus('loading', 'Loading image... ' + Math.round((performance.now() - started) / 1000) + ' s (slow or disconnected share?)'); }, 3000);
    try {
      const img = await Promise.race([loadImage(found.src), new Promise((_, reject) => setTimeout(() => reject(new Error('timeout')), 30000))]);
      if (token !== seq) return;
      const shown = img.cloneNode(); shown.alt = imageLabel(found.entry); shown.onclick = () => frame.classList.toggle('zoom');
      frame.replaceChildren(shown); frame.dataset.src = found.src; setStatus('ready', 'Ready'); prefetch(index);
    } catch (e) {
      if (token !== seq) return;
      delete frame.dataset.src;
      frame.replaceChildren(el('div', 'empty failed', (e.message === 'timeout' ? 'Image did not load within 30 s: ' : 'Image file is missing: ') + found.src));
      setStatus('missing', e.message === 'timeout' ? 'Image timed out' : 'Image missing');
    } finally { clearInterval(slow); }
  }
  function prefetch(index) {  // the next two recorded images, so playback does not wait
    let found = 0;
    for (let i = index + 1; i < data.entries.length && found < 2; i++) {
      const sha = digest(data.entries[i]);
      if (sha && data.images[sha]) { loadImage(data.images[sha]).catch(() => {}); found++; }
    }
  }

  // ---- playback -----------------------------------------------------------------
  const sleep = ms => new Promise(r => setTimeout(r, ms));
  function stop() { playing = false; controls(); }
  async function play() {
    playing = true; controls();
    if (visible.indexOf(current) >= visible.length - 1) await show(visible[0]);
    while (playing) {
      const entry = data.entries[current], narrated = data.narration.items.some(x => x.n === entry.n);
      await sleep(1500 * (narrated ? 2 : 1) / Number($('speed').value));
      if (!playing) break;
      const at = visible.indexOf(current);
      if (at >= visible.length - 1) { stop(); break; }
      await show(visible[at + 1]);  // waits for the image before the next dwell starts
    }
  }
  const step = delta => { stop(); const at = visible.indexOf(current); show(visible[Math.max(0, Math.min(visible.length - 1, at + delta))]); };

  function publish() {
    $('DASV_PLAYER_STATE').textContent = JSON.stringify({loaded: !!data, position: current, n: current >= 0 ? data.entries[current].n : null,
      total: data ? data.entries.length : 0, visible: visible.length, image: imageStatus, src: $('frame').dataset.src || null,
      narration: data ? data.narration.items.length : 0, problems: data ? data.problems : []});
  }
  function load(payload) {
    stop(); images.clear(); delete $('frame').dataset.src; $('frame').replaceChildren();
    const checked = checkNarration(payload.narration, payload.header, payload.entries);
    data = {...payload, narration: {items: checked.items}, problems: [...(payload.problems || []), ...checked.problems]};
    $('title').textContent = payload.title || 'DAS session'; $('subtitle').textContent = payload.header?.dataset || '';
    $('problems').textContent = data.problems.join('; ');
    buildLog(); current = -1; setStatus('ready', data.entries.length ? data.entries.length + ' steps' : 'No steps');
    if (visible.length) show(visible[0]); else controls();
  }

  // ---- wiring -------------------------------------------------------------------
  $('prev').onclick = () => step(-1); $('next').onclick = () => step(1);
  $('play').onclick = () => playing ? stop() : play();
  $('scrub').oninput = () => { stop(); show(visible[Number($('scrub').value)]); };
  $('housekeeping').onchange = () => { if (data) { applyFilter(); show(current); } };
  addEventListener('keydown', e => {
    if (!data || e.target.closest('input,select,textarea')) return;
    if (e.key === 'ArrowRight') { e.preventDefault(); step(1); } else if (e.key === 'ArrowLeft') { e.preventDefault(); step(-1); }
    else if (e.key === ' ') { e.preventDefault(); playing ? stop() : play(); }
  });
  $('split').onpointerdown = e => {
    const move = m => document.documentElement.style.setProperty('--log', Math.max(180, Math.min(innerWidth - 240, m.clientX)) + 'px');
    const up = () => { removeEventListener('pointermove', move); removeEventListener('pointerup', up); };
    addEventListener('pointermove', move); addEventListener('pointerup', up); e.preventDefault();
  };
  let pickedNarration = null;
  $('narration-file').onchange = async () => { const file = $('narration-file').files[0]; pickedNarration = file ? JSON.parse(await file.text()) : null; if (data) load({...data, narration: pickedNarration}); };
  $('file').onchange = async () => {
    const file = $('file').files[0]; if (!file) return;
    try { load(fromTranscript(JSON.parse(await file.text()), pickedNarration)); }
    catch (e) { $('problems').textContent = 'Cannot open transcript: ' + e.message; }
  };
  window.DASV_PLAYER = {load, show, step, play, stop, fromTranscript, state: () => JSON.parse($('DASV_PLAYER_STATE').textContent)};
  const embedded = document.getElementById('DASV_WATCH');
  if (embedded) { $('open').hidden = true; try { load(JSON.parse(embedded.textContent)); } catch (e) { $('problems').textContent = 'Cannot read this page\'s session data: ' + e.message; } }
  else publish();
})();
