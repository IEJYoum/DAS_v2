// Replay player: watch a recorded session step by step. A window, not a dramatisation:
// each step shows exactly the state its recorded command produced, in an isolated engine.
(function () {
  'use strict';
  const V = window.DASV, $ = id => document.getElementById(id), bundle = window.DASV_BUNDLE;
  const source = {context: bundle.context, scenes: bundle.scenes, columns: bundle.columns || [], columnRoot: document.baseURI};
  let replay = null, position = 0, playing = false, timer = null, busy = false, captionsOnly = false, logMode = false;
  $('dataset').textContent = bundle.context.dataset;

  function imageFor(entry) {
    if(!entry?.ok||entry.dryRun)return null;
    const sha256=entry.name==='evidence.image'?entry.args.sha256:entry.name==='view.capture'?entry.summary?.sha256:null;
    return sha256&&replay.images[sha256]?{sha256,src:replay.images[sha256],label:entry.name==='evidence.image'?entry.args.label:entry.operation}:null;
  }
  function imageElement(image) {
    const img=document.createElement('img');img.src=image.src;img.alt=image.label;img.loading='lazy';
    return img;
  }

  function describe(entry) {
    const s = entry.summary;
    if (!s) return '';
    if (entry.name === 'view.set' || entry.name === 'view.refresh')
      return s.panels.map(p => p.scene + (p.legend.length ? ': ' + p.legend.map(e => e.value + ' ' + e.count).join(', ') : '') +
        (p.highlighted ? ' | highlighted ' + p.highlighted : '')).join('\n');
    if (entry.name === 'columns.count') return (s.rows || []).map(r => r.value + ': ' + r.count).join(', ');
    const text = JSON.stringify(s);
    return text.length > 400 ? text.slice(0, 400) + '...' : text;
  }

  // Log view: every recorded call in order, as text; clicking one shows the state after it.
  function buildLog() {
    const list = $('log'); list.replaceChildren();
    replay.entries.forEach((entry, i) => {
      const item = document.createElement('li'), name = document.createElement('div');
      name.className = 'name';
      name.textContent = entry.name + (entry.dryRun ? ' (dry run)' : '') + (entry.duplicate ? ' (retry of step ' + (entry.duplicate_of + 1) + ')' : '');
      if (!entry.ok) { const bad = document.createElement('span'); bad.className = 'failed'; bad.textContent = ' FAILED: ' + (entry.error || ''); name.append(bad); }
      item.append(name);
      if (entry.note) { const note = document.createElement('div'); note.className = 'note'; note.textContent = entry.note; item.append(note); }
      const text = describe(entry);
      if (text) { const summary = document.createElement('div'); summary.className = 'summary'; summary.textContent = text; item.append(summary); }
      const image=imageFor(entry);if(image)item.append(imageElement(image));
      item.onclick = () => { stop(); go(i + 1); };
      list.append(item);
    });
  }
  function markLog() {
    const items = $('log').children;
    for (let i = 0; i < items.length; i++) {
      if (i === position - 1) { items[i].setAttribute('aria-current', 'step'); if (logMode) items[i].scrollIntoView({block: 'nearest'}); }
      else items[i].removeAttribute('aria-current');
    }
  }

  function show(result) {
    const total = replay ? replay.entries.length : 0;
    $('mode').disabled = !replay; $('mode').textContent = logMode ? 'Step view' : 'Log view'; $('log').hidden = !logMode;
    markLog();
    $('position').textContent = position + ' / ' + total;
    $('scrub').max = total; $('scrub').value = position;
    $('back').disabled = busy || position === 0; $('step').disabled = busy || position >= total; $('play').disabled = position >= total && !playing;
    $('play').textContent = playing ? 'Pause' : 'Play';
    const entry = position ? replay.entries[position - 1] : null, caption = $('caption');
    caption.replaceChildren();
    if (entry) {
      const line = document.createElement('div'); line.className = 'step';
      line.textContent = 'Step ' + position + ' of ' + total + ' | ' + entry.name + (entry.dryRun ? ' (dry run)' : '') +
        (entry.duplicate ? ' (retry of step ' + (entry.duplicate_of + 1) + ')' : '');
      if (!entry.ok) { const bad = document.createElement('span'); bad.className = 'failed'; bad.textContent = ' | FAILED: ' + (entry.error || ''); line.append(bad); }
      caption.append(line);
      if (entry.note) { const note = document.createElement('div'); note.className = 'note'; note.textContent = entry.note; caption.append(note); }
      const summary = document.createElement('div'); summary.className = 'summary'; summary.textContent = describe(entry); caption.append(summary);
      if (result?.mismatches?.length) { const diff = document.createElement('div'); diff.className = 'failed';
        diff.textContent = 'Replay differs from the recording: ' + result.mismatches.map(m => m.field).join(', '); caption.append(diff); }
    }
    const grid = $('panels'); grid.replaceChildren();
    const engine = captionsOnly || !replay ? null : replay.engine(), view = engine ? engine.read().view : null;
    const image=imageFor(entry);
    if(image){
      const figure=document.createElement('figure'),label=document.createElement('figcaption');
      label.textContent='Requested image: '+image.label;figure.append(imageElement(image),label);grid.append(figure);
    }
    for (const panel of (image?[]:(view?.panels || []))) {
      const canvas = engine.canvas(panel.panel); if (!canvas) continue;
      const figure = document.createElement('figure'), label = document.createElement('figcaption');
      label.textContent = panel.scene + (panel.polygon ? ' | polygon ' + panel.polygon + ' vertices' : '');
      figure.append(canvas, label); grid.append(figure);
    }
    $('DASV_PLAYER_STATE').textContent = JSON.stringify({position, total, mode: logMode ? 'log' : 'step', status: replay ? (captionsOnly ? 'CAPTIONS_ONLY' : replay.status()) : null,
      images:image?[{sha256:image.sha256,label:image.label}]:[],
      token: view?.token || null, panels: (view?.panels || []).map(p => ({panel: p.panel, scene: p.scene, region: p.region, cells: p.cells, highlighted: p.highlighted, polygon: p.polygon}))});
  }

  async function go(target) {
    if (busy || !replay) return;
    busy = true; show();
    let last = null;
    try {
      if (captionsOnly) position = target;
      else { await replay.seek(target); position = replay.position(); last = replay.results().at(-1) || null; }
    } catch (e) { $('problems').textContent = 'Replay stopped: ' + e.message; stop(); }
    finally { busy = false; show(last); }
  }
  function stop() { playing = false; clearTimeout(timer); timer = null; }
  function tick() {
    if (!playing) return;
    if (position >= replay.entries.length) { stop(); show(); return; }
    go(position + 1).then(() => { if (playing) timer = setTimeout(tick, Math.max(200, Number($('dwell').value) * 1000)); });
  }

  async function load(transcript) {
    stop(); position = 0; $('problems').textContent = '';
    replay = await V.replay.create(transcript, source, {captures: false});
    const problems = replay.problems.concat(replay.missing.length ? ['transcript lacks ' + replay.missing.length + ' baseline record(s)'] : []);
    captionsOnly = problems.length > 0;
    if (captionsOnly) $('problems').textContent = problems.join('; ') + '. Showing the recorded captions only; panels are not drawn.';
    buildLog(); $('scrub').disabled = false; show();
  }

  $('file').onchange = async () => {
    const file = $('file').files[0]; if (!file) return;
    try { await load(JSON.parse(await file.text())); } catch (e) { replay = null; $('problems').textContent = 'Cannot load transcript: ' + e.message; show(); }
  };
  $('step').onclick = () => { stop(); go(position + 1); };
  $('back').onclick = () => { stop(); go(position - 1); };
  $('play').onclick = () => { if (playing) { stop(); show(); } else { playing = true; tick(); } };
  $('scrub').oninput = () => { stop(); go(Number($('scrub').value)); };
  const setMode = log => { logMode = !!log; stop(); show(); };
  $('mode').onclick = () => setMode(!logMode);
  window.DASV_PLAYER = {load, go, setMode, position: () => position,
    mismatches: () => replay ? replay.results().filter(r => r.mismatches.length).map(r => ({n: r.n, name: r.entry.name, mismatches: r.mismatches})) : []};
  if (window.DASV_TRANSCRIPT) load(window.DASV_TRANSCRIPT).catch(e => { $('problems').textContent = 'Cannot load transcript: ' + e.message; });
  show();
})();
