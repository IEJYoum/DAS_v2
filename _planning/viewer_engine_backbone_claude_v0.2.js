// DASV engine backbone v0.2 (Claude draft, 2026-12-15). A sketch of shape, not final code.
// Stubs are named at the bottom. Plain <script> (no modules, no build) so it runs from file:// and http.
//
// Three rules, for humans and agents alike:
//   1. Anything a human can do is a COMMAND (named, JSON args, logged, undoable, replayable).
//   2. Anything a human can see can be READ: as data (describe) and as pixels (capture).
//   3. Nothing public takes screen coordinates or internal row numbers: scene pixels and obs IDs only.
(function (root) {
  'use strict';
  const DASV = (root.DASV = root.DASV || {});
  DASV.API = 1;                                                     // apps declare the engine API they target
  const errors = [];
  const fail = (msg) => { errors.push('DASV: ' + msg); throw new Error('DASV: ' + msg); };

  // 0. EXTENSIONS. App-specific behaviour is registered; the engine only calls what is registered.
  const reg = { app: {}, layer: {}, tool: {}, command: {} };
  DASV.register = (kind, name, impl) => {
    if (!reg[kind]) fail('unknown extension kind ' + kind);
    if (reg[kind][name]) fail(`${kind} '${name}' registered twice`);
    reg[kind][name] = impl;
  };
  DASV.get = (kind, name) => reg[kind]?.[name] || fail(`no ${kind} '${name}' registered`);

  // 1. LOAD. Built data files are scripts calling DASV.receive(key, payload); keys name files.
  const files = new Map(), waiting = new Map(), decoded = new Map();
  DASV.root = '';                                                   // set by the HTML shell
  DASV.receive = (key, payload) => {
    files.set(key, payload);
    const w = waiting.get(key); if (w) { waiting.delete(key); w.resolve(payload); }
  };
  DASV.load = (key, { fresh = false } = {}) => {
    if (!fresh && files.has(key)) return Promise.resolve(files.get(key));
    if (waiting.has(key)) return waiting.get(key).promise;
    const w = {}; w.promise = new Promise((res, rej) => { w.resolve = res; w.reject = rej; });
    waiting.set(key, w);
    const s = document.createElement('script');
    s.src = DASV.root + key + '.js' + (fresh ? '?t=' + Date.now() : '');
    s.onerror = () => { waiting.delete(key); w.reject(new Error('DASV: missing file ' + s.src)); };
    s.onload = () => { s.remove(); if (waiting.delete(key)) w.reject(new Error('DASV: ' + s.src + ' never registered ' + key)); };
    document.head.appendChild(s);
    return w.promise;
  };
  DASV.forget = (key) => { files.delete(key); decoded.delete(key); };  // panels release chunks they no longer show

  // 2. DATASET. Built part (images, cells, triplet columns) + store part (annotation records). Never re-cooked for annots.
  // cells = {obs:[str], obsToRow:Map, label:Int32Array, xy:Float32Array(2n, NaN = missing), bbox:Int32Array(4n),
  //          contour:{offsets:Uint32Array(n+1), steps:Uint8Array}}   exact pixel-edge outlines, deflated on disk
  DASV.open = async () => (DASV.index = checkIndex(await DASV.load('index')));
  DASV.scene = (id) => DASV.index.scenes[id] || fail('unknown scene ' + id);
  DASV.cells = (scene) => {
    const key = `scenes/${scene}/cells`;
    if (!decoded.has(key)) decoded.set(key, DASV.load(key).then(decodeCells));   // inflate + verify counts
    return decoded.get(key);
  };
  DASV.catalogue = {};                                              // column -> {source:'built'|'store', rev, kind, categories}
  DASV.column = (scene, name) => {
    const c = DASV.catalogue[name] || fail('unknown column ' + name);
    return c.source === 'built' ? DASV.load(`scenes/${scene}/col/${name}.r${c.rev}`) : DASV.store.values(scene, name, c.rev);
  };
  DASV.rowsOf = (cells, obsIds) => obsIds.map((id) => cells.obsToRow.get(String(id)) ?? fail('unknown obs id ' + id));

  // 3. SELECT. (scope, predicate) -> exact obs IDs + status per scene. 'empty'/'unavailable' never widen to all.
  // predicate: {column, op, value} | {and|or:[...]} | {obs:[ids]} | {polygon:[[x,y],...]} (scene pixels)
  DASV.select = async (scope, predicate, { cap = 1000 } = {}) => {
    const out = {};
    for (const scene of scope.scenes) {
      const cells = await DASV.cells(scene);
      const cols = await Promise.allSettled(columnsOf(predicate).map((c) => DASV.column(scene, c)));
      const r = evaluate(predicate, cells, cols);                  // {rows: Int32Array, status: ok|empty|unavailable}
      out[scene] = { status: r.status, count: r.rows.length, obs: [...r.rows.slice(0, cap)].map((i) => cells.obs[i]),
                     truncated: r.rows.length > cap };
    }
    return out;
  };

  // 4. VIEW. One serializable spec per instance. Changed only through commands (view.set / view.panel).
  // panel = {scene, region:[x0,y0,x1,y1]|null, slots:[{channel|null,color,on,lo,hi}],
  //          layers:[{kind, column?, values|range?, style}], camera:{zoom,cx,cy}, blind?:bool}
  // view  = {panels:[panel], layout:{kind:'single'|'grid'|'gallery',...}, seed?, requires:{column: rev}}
  let view = null; const listeners = new Set();
  DASV.view = () => structuredClone(view);
  DASV.onView = (f) => (listeners.add(f), () => listeners.delete(f));
  function setView(next) { view = checkView(next, DASV.index); listeners.forEach((f) => f(DASV.view())); return DASV.render(); }

  // 5. RENDER. view -> canvases. The same renderPanel draws on screen and off screen (capture).
  let seq = 0, rendering = Promise.resolve(null), summary = null, frames = [];
  DASV.render = () => {
    const mine = ++seq, spec = view;
    rendering = (async () => {
      const boxes = DASV.layout(spec.layout, spec.panels.length, DASV.host);      // DOM boxes + canvases
      const drawn = await Promise.all(spec.panels.map((p, i) => renderPanel(p, boxes[i], mine)));
      if (mine !== seq) return rendering;                                        // superseded: hand over to newer
      frames = drawn.map((d) => d.frame);
      return (summary = { spec, panels: drawn.map((d) => d.report), errors: errors.slice() });
    })();
    return rendering;
  };
  async function renderPanel(panel, box, mine) {                                 // mine === null: off-screen capture
    const scene = DASV.scene(panel.scene);
    const xf = DASV.transform(scene, panel.region, box, panel.camera);          // scene pixels <-> output pixels
    const level = DASV.pickLevel(scene, xf);                                    // level of detail from output size
    const [images, cells, ...cols] = await Promise.all([
      DASV.loadImages(scene, panel.slots, level), DASV.cells(panel.scene),
      ...panel.layers.map((l) => (l.column ? DASV.column(panel.scene, l.column) : null))]);
    if (mine !== null && mine !== seq) return { frame: null, report: null };    // don't paint stale frames
    DASV.drawChannels(box.ctx, images, panel.slots, xf);
    const layers = panel.layers.map((l, i) => DASV.get('layer', l.kind).draw(box.ctx, cells, cols[i], l, xf, panel.blind));
    const inView = DASV.cellsInView(cells, xf);                                 // {count, obs (capped), truncated}
    return { frame: { box, xf, cells },
             report: { scene: panel.scene, region: xf.region, scale: xf.scale, level, slots: panel.slots, layers, inView } };
  }

  // 6. COMMANDS. Every state change. Buttons, keys, pointer tools, agents and mail all call DASV.do.
  // command = {args: schema, help, run(args, DASV) -> result, undo?(entry, DASV), preview?(args, DASV)}
  const log = [];
  DASV.command = (name, def) => DASV.register('command', name, def);
  DASV.do = async (name, args = {}, { by = 'ui', dryRun = false } = {}) => {
    const cmd = DASV.get('command', name);
    checkArgs(cmd.args, args, name);                                            // unknown/missing args fail loud
    if (dryRun) return { name, args, ok: true, dryRun: true, preview: cmd.preview ? await cmd.preview(args, DASV) : null };
    const entry = { n: log.length, name, args: structuredClone(args), by, at: new Date().toISOString() };
    try { entry.result = await cmd.run(args, DASV); entry.ok = true; }
    catch (e) { entry.ok = false; entry.error = String(e.message || e); errors.push(entry.error); }
    log.push(entry); emit('log', entry);                                         // the UI shows failures; nothing is swallowed
    return entry;
  };
  DASV.history = (since = 0) => log.slice(since);                               // humans see what agents did, and back
  DASV.replay = async (entries) => { for (const e of entries) await DASV.do(e.name, e.args, { by: 'replay' }); };
  DASV.command('view.set', { args: { view: 'view' }, help: 'Replace the whole view spec.', run: (a) => setView(a.view) });
  DASV.command('view.panel', { args: { panel: 'int', change: 'object' }, help: 'Change one panel (region, slots, layers, camera).',
    run: (a) => setView({ ...view, panels: view.panels.map((p, j) => (j === a.panel ? { ...p, ...a.change } : p)) }) });
  DASV.command('cells.label', { args: { column: 'str', scene: 'str', obs: 'obs[]', value: 'any' },
    help: 'Assign a value to cells in the session (unsaved until store.save).',
    run: (a) => DASV.session.assign(a), undo: (e) => DASV.session.revert(e) });
  DASV.command('undo', { args: {}, help: 'Undo the last undoable command.', run: () => undoLast() });

  // 7. READ. Every on-screen element describes itself as data, and can capture itself as pixels.
  // element = {kind, describe(DASV) -> JSON of exactly what it shows, capture?(opts, DASV) -> image}
  const elements = new Map();
  DASV.element = (id, def) => (def ? elements.set(id, def) : elements.delete(id));   // apps add/remove as UI changes
  DASV.read = async (ids = '*', { images = false, ...opts } = {}) => {
    await DASV.ready();
    const out = {};
    for (const id of ids === '*' ? [...elements.keys()] : [].concat(ids)) {
      const el = elements.get(id) || fail('no element ' + id);
      out[id] = { kind: el.kind, data: await el.describe(DASV) };
      if (images && el.capture) out[id].image = await el.capture(opts, DASV);
    }
    return out;
  };

  // 8. CAPTURE. All tissue panels at once, at their current region/zoom (or an explicit view), at a requested resolution.
  // opts = {panels:'all'|[i], scale:'screen'|number (output px per scene px), umPerPx?, maxPx?, view?, blind?, montage?}
  DASV.capture = async (opts = {}) => {
    await DASV.ready();
    const spec = opts.view ? checkView(opts.view, DASV.index) : view;
    const which = !opts.panels || opts.panels === 'all' ? spec.panels.map((_, i) => i) : opts.panels;
    const shots = [];
    for (const i of which) {
      const p = { ...spec.panels[i], blind: opts.blind ?? spec.panels[i].blind };
      const box = DASV.offscreenBox(p, frames[i], opts);                         // same region as on screen, sized by opts
      const d = await renderPanel(p, box, null);
      shots.push({ panel: i, image: await DASV.encode(box.canvas), ...d.report });
    }
    return opts.montage ? DASV.montage(shots, opts) : shots;                    // montage = one labelled image
  };

  // 9. SESSION vs DISK. Edits live in the session until saved. Disk is truth; the session reads from it.
  // Disk = folders of write-once records (this viewer's store; the project mailbox). Same contract as DAS's Python store.
  // record = {contract:'dasv.rec', v, id, dataset, kind:'column', name, parent, scope, values:{obs: value}, by, at}
  // Reading = union of all records; same name + same parent + different content -> later one is name_2.
  DASV.session = null;                                                          // set at boot: pending edits, unsaved count
  DASV.store = null;                                                            // set at boot: folder grant or read-only
  DASV.pending = () => DASV.session.records();                                  // headless agents save these via Python
  DASV.command('store.save', { args: {}, help: 'Write unsaved edits to the store as new records.',
    run: async () => { const r = await DASV.store.save(DASV.session.records()); DASV.session.clear(r); return r; } });
  DASV.command('store.load', { args: {}, help: 'Re-read the store and the built index; redraw what changed.',
    run: async () => { DASV.catalogue = mergeCatalogue(DASV.index, await DASV.store.load()); return DASV.render(); } });
  DASV.command('mail.check', { args: {}, help: 'List new mail in the project mailbox (accept with mail.accept).',
    run: () => DASV.store.mail.check() });
  DASV.command('mail.accept', { args: { ids: 'str[]' }, help: 'Bring mailed records into the session.',
    run: async (a) => DASV.session.add(await DASV.store.mail.read(a.ids)) });
  DASV.command('mail.send', { args: { to: 'str', columns: 'str[]' }, help: 'Mail session or saved columns to DAS/another viewer.',
    run: (a) => DASV.store.mail.send(a.to, DASV.session.export(a.columns)) });

  // 10. INTERACT. Pointer -> panel -> scene pixels -> cell; the active tool turns gestures into commands.
  let tool = null;
  DASV.useTool = (name) => { tool?.stop?.(DASV); tool = name ? DASV.get('tool', name) : null; tool?.start?.(DASV); };
  DASV.hit = (panelIndex, sx, sy) => {                                          // internal: screen -> scene, for tools only
    const f = frames[panelIndex] || fail('no panel ' + panelIndex);
    const xy = f.xf.toScene(sx, sy), row = DASV.cellAt(f.cells, xy);
    return { panel: panelIndex, scene: f.cells.scene, xy, obs: row == null ? null : f.cells.obs[row] };
  };
  DASV.pointer = (evt, panelIndex, sx, sy) => tool?.pointer?.(evt, DASV.hit(panelIndex, sx, sy), DASV); // tool calls DASV.do

  // 11. EVENTS. Local listeners, plus hints between windows of one browser. Hints only; truth is re-read from disk.
  const handlers = {};
  DASV.on = (type, f) => (handlers[type] ||= []).push(f);
  function emit(type, payload) { (handlers[type] || []).forEach((f) => f(payload)); }
  DASV.broadcast = (type, payload) => DASV.channel?.post({ contract: 'dasv.msg', v: 1, dataset: DASV.index.dataset, type, payload });

  // 12. BOOT. The HTML shell boots one registered app by name.
  let booting = null;
  DASV.boot = (name, host) => (booting = (async () => {
    DASV.host = host; DASV.appName = name;
    await DASV.open();
    DASV.store = DASV.openStore(DASV.index);                                    // read-only until the user grants the folder
    DASV.session = DASV.newSession(DASV.index);
    DASV.channel = DASV.openChannel((m) => m.dataset === DASV.index.dataset && emit(m.type, m.payload));
    DASV.catalogue = mergeCatalogue(DASV.index, await DASV.store.load());
    const app = DASV.get('app', name);
    if (app.api !== DASV.API) fail(`app '${name}' targets API ${app.api}, engine is ${DASV.API}`);
    const hand = DASV.readHandoff(location.hash);                               // a view spec + optional command log
    await app.init(DASV, host, hand);
    await setView(hand.view || app.defaultView(DASV.index, hand));
    if (hand.commands) await DASV.replay(hand.commands);                        // agents: open, replay, read, capture
  })());

  // 13. AGENTS. Same operations as humans, plus discovery and readiness.
  DASV.ready = () => booting.then(() => rendering);                             // resolves to the render summary
  DASV.summary = () => summary;
  DASV.inspect = () => ({
    api: DASV.API, app: DASV.appName, dataset: DASV.index.dataset, scenes: Object.keys(DASV.index.scenes),
    columns: DASV.catalogue, view: DASV.view(), elements: [...elements.keys()],
    commands: Object.fromEntries(Object.entries(reg.command).map(([k, c]) => [k, { args: c.args, help: c.help }])),
    extensions: Object.fromEntries(Object.entries(reg).map(([k, v]) => [k, Object.keys(v)])),
    store: DASV.store.status(), unsaved: DASV.session.count(), history: log.length, errors: errors.slice() });

  // Stubs, one small file each:
  //   checkIndex checkView checkArgs decodeCells columnsOf evaluate mergeCatalogue undoLast
  //   DASV.layout DASV.transform DASV.pickLevel DASV.loadImages DASV.drawChannels DASV.cellAt DASV.cellsInView
  //   DASV.offscreenBox DASV.encode DASV.montage DASV.readHandoff DASV.openChannel
  //   DASV.openStore (store.js: FSA folder grant, write-once records, union read, mailbox) DASV.newSession
})(window);
