(function (root) {
  'use strict';
  const V = root.DASV, C = V.contracts;
  const copy = x => structuredClone(x);
  function freezeState(value) {
    // Materialized values/metadata are scalars; freeze containers once, not on each read.
    for (const column of value.columns) {Object.freeze(column.values); Object.freeze(column);}
    for (const error of value.errors) {Object.freeze(error.records); Object.freeze(error);}
    Object.freeze(value.columns); Object.freeze(value.aliases); Object.freeze(value.errors);
    return Object.freeze(value);
  }
  function parentFirst(records,known){
    const remaining=new Map(records.map(r=>[r.id,r])),ordered=[];
    while(remaining.size){let progressed=false;
      for(const [id,record]of remaining)if(record.parent===null||known.has(record.parent)){
        ordered.push(record);known.add(id);remaining.delete(id);progressed=true;
      }
      if(!progressed)throw new Error('record lineage could not be ordered');
    }return ordered;
  }
  function byID(records){
    const index=new Map();for(const record of records){const id=record?.id;if(!index.has(id))index.set(id,[]);index.get(id).push(record);}return index;
  }
  // Summaries keep transcripts readable: counts and identities, never full payloads.
  function summarize(entry) {
    const r = entry.result;
    if (!entry.ok || !r || typeof r !== 'object') return null;
    const pick = (...keys) => Object.fromEntries(keys.filter(k => C.own(r, k)).map(k => [k, copy(r[k])]));
    switch (entry.name) {
      case 'cells.select': return pick('selection', 'count', 'matched', 'per_scene');
      case 'cells.forget': return pick('selection', 'status');
      case 'columns.count': return {...pick('column', 'revision', 'total', 'assigned', 'unset', 'unassigned'), rows: (r.rows || []).slice(0, 50)};
      case 'columns.read': return pick('column', 'revision', 'count', 'next_offset');
      case 'columns.history': return pick('column', 'revision', 'count');
      case 'columns.histogram': return pick('column', 'total', 'counts', 'edges', 'at_or_above');
      case 'columns.scatter': return pick('scene', 'total', 'paired', 'default_threshold', 'bounds');
      case 'thresholds.apply': return pick('column', 'revision', 'affected', 'counts');
      case 'cells.label': case 'cells.patch': return pick('column', 'parent', 'revision', 'affected');
      case 'records.import': return pick('staged', 'duplicates');
      case 'store.save': return {...pick('status'), ids: (r.ids || []).length};
      case 'store.load': return pick('loaded', 'pending');
      case 'undo': return pick('record', 'status');
      case 'view.set': case 'view.refresh': case 'view.clear':
        return {token: r.token || null, panels: (r.panels || []).map(p => ({panel: p.panel, scene: p.scene, region: p.region, cells: p.cells, highlighted: p.highlighted,
          ...(Array.isArray(p.highlight) ? {highlights: p.highlights.map(h => h.highlighted)} : {}),
          legend: (p.legend || []).map(e => ({value: e.value, count: e.count}))}))};
      case 'view.capture': return {...pick('capture', 'token', 'size'), ...(typeof r.path === 'string' ? {sha256: r.path.split(/[\\/]/).pop().replace(/\.png$/, '')} : {})};
      case 'evidence.image': return pick('sha256', 'label');
      case 'review.start': return pick('task_id','counts','warnings','blocked_pairs','missing_value','no_call');
      case 'review.next': case 'review.previous': return {...pick('cases','remaining','capture','size'),...(typeof r.path==='string'?{sha256:r.path.split(/[\\/]/).pop().replace(/\.png$/,'')}:{})};
      case 'review.preview': return copy(r);
      case 'review.submit': return pick('receipts');
      default: return null;
    }
  }
  // Content identity of the bundle a transcript was recorded against (same rule as viewer/replay.py).
  function fingerprintText(context, scenes, columns) {
    const parts = [context.dataset, context.cell_index_rev];
    for (const scene of Object.keys(scenes).sort(C.compare)) {
      const s = scenes[scene];
      parts.push('scene', scene, s.geometry?.sha256 || '', ...Object.keys(s.channels || {}).sort(C.compare).flatMap(c => [c, s.channels[c]?.sha256 || '']));
    }
    for (const column of [...columns].sort((a, b) => C.compare(a.column, b.column))) parts.push('column', column.column, column.revision);
    return parts.join('\n');
  }
  function create(context, {records = [], snapshot = null, publish = null, readStore=null, errors = [], columns = [], columnRoot = document.baseURI, scenes = {}, session = null, app = 'core', parent = null} = {}) {
    C.context(context); context = copy(context);
    const rows = V.query.index(context);
    const built=V.columns.create(context,copy(columns),{baseURL:columnRoot});
    let committed = copy(records), pending = [], history = [], next = 0, queue = Promise.resolve(),storeErrors=[];
    const selections = new Map();
    let sessionID = session, baseline = committed.map(r => r?.id);
    if (snapshot !== null) {
      // session/baseline were added for transcripts; older snapshots start a new transcript identity.
      const tracked = C.own(snapshot, 'session');
      C.fields(snapshot, ['contract', 'version', 'dataset', 'cell_index_rev', 'committed', 'pending', 'history', 'next', 'selections','view', ...(tracked ? ['session', 'baseline'] : []),...(C.own(snapshot,'review')?['review']:[])], 'session');
      if (snapshot.contract !== 'dasv.session' || snapshot.version !== 3 || snapshot.dataset !== context.dataset ||
          typeof snapshot.cell_index_rev !== 'string') throw new Error('incompatible session snapshot');
      if (!Array.isArray(snapshot.committed) || !Array.isArray(snapshot.pending) || !Array.isArray(snapshot.history) ||
          !Number.isSafeInteger(snapshot.next) || snapshot.next < 0) throw new Error('invalid session snapshot');
      if (tracked) {
        C.text(snapshot.session, 'session', true);
        if (!Array.isArray(snapshot.baseline) || snapshot.baseline.some(id => typeof id !== 'string')) throw new Error('invalid session baseline');
        sessionID = snapshot.session; baseline = copy(snapshot.baseline);
      } else baseline = snapshot.committed.map(r => r?.id);
      committed = copy(snapshot.committed); pending = copy(snapshot.pending); history = copy(snapshot.history); next = snapshot.next;
      if (!Array.isArray(snapshot.selections)) throw new Error('invalid saved selections');
      for (const value of copy(snapshot.selections)) {
        V.query.validateSelection(value);
        if (selections.has(value.id)) throw new Error('duplicate saved selection');
        selections.set(value.id, value);
      }
      const seen = new Set();
      for (const entry of history) {
        if (!Number.isSafeInteger(entry.n) || entry.n < 0 || entry.n >= next || seen.has(entry.n) ||
            typeof entry.ok !== 'boolean' || typeof entry.name !== 'string') throw new Error('invalid session history');
        C.text(entry.operation, 'history operation', true); seen.add(entry.n);
      }
    }
    if (sessionID === null) sessionID = crypto.randomUUID().replaceAll('-', '');
    C.text(sessionID, 'session', true);
    if (parent !== null) C.text(parent, 'parent session', true);
    // Every record this session has seen, so a transcript can carry the exact inputs it used.
    const seenRecords = new Map(committed.concat(pending).map(r => [r?.id, r]));
    // Record/column IDs derive from (session, command number, ordinal): a replay reproduces them exactly.
    let idCommand = null, idOrdinal = 0;
    const newID = prefix => {
      if (idCommand === null) throw new Error('IDs are only issued inside a command');
      return prefix + sessionID + '_' + idCommand + '_' + (idOrdinal++);
    };
    let cachedState = freezeState(V.records.materialize(committed.concat(pending), context,{bases:built.bases}));
    const invalidateState = () => {cachedState = null;};
    const registry = new Map(), publicationRequested = new Set();
    const state = () => cachedState ?? (cachedState = freezeState(V.records.materialize(committed.concat(pending), context,{bases:built.bases})));
    const operations = new Map();
    for (const entry of history) if (entry.ok && !entry.dryRun && !entry.duplicate && !operations.has(entry.operation)) operations.set(entry.operation, entry);
    const getSelection=id=>{
      const pin=selections.get(id);if(!pin)throw new Error('unknown selection: '+id);
      const summary=V.query.selectionSummary(pin,rows,state().columns);
      if(summary.stale||summary.out_of_scope)throw new Error('selection is stale or outside loaded scope; select again');
      return pin;
    };
    const visual=V.view.create(context,copy(scenes),built,state,()=>committed.concat(pending),snapshot===null?null:snapshot.view,columnRoot,getSelection);
    const canRender=Object.values(scenes).some(scene=>scene.geometry&&typeof scene.geometry==='object'&&scene.channels);
    const api = {};let review=null;
    api.command = (name, def) => {
      C.text(name, 'command');
      if (registry.has(name)) throw new Error('command registered twice: ' + name);
      if (!Array.isArray(def.args) || typeof def.validate !== 'function' || typeof def.run !== 'function' || typeof def.preview !== 'function') {
        throw new Error('command requires args, validate, run and preview');
      }
      C.fields(def.schema, def.args, 'command schema');
      if (!C.dictionary(def.example) || Object.keys(def.example).some(k => !def.args.includes(k)) ||
          (def.required || def.args).some(k => !C.own(def.example, k))) throw new Error('invalid command example');
      C.text(def.help, 'command help');
      registry.set(name, def);
    };
    api.do = (name, args = {}, options = {}) => {
      const validOptions = C.dictionary(options);
      const operation = validOptions && C.own(options, 'operation') ? options.operation : crypto.randomUUID();
      const dryRun = validOptions && C.own(options, 'dryRun') ? options.dryRun : false;
      const note = validOptions && C.own(options, 'note') ? options.note : null;
      const n = next++, input = copy(args);
      const run = async () => {
        const entry = {n, operation, name, args: input, dryRun, ok: false};
        if (note !== null) entry.note = note;
        idCommand = n; idOrdinal = 0;
        try {
          if (!validOptions || Object.keys(options).some(k => !['operation', 'dryRun', 'note'].includes(k))) throw new Error('unknown command options');
          C.text(operation, 'operation', true);
          if (typeof dryRun !== 'boolean') throw new Error('dryRun must be boolean');
          if (note !== null && (typeof note !== 'string' || note.length > 500)) throw new Error('note must be text up to 500 characters');
          const def = registry.get(name);
          if (!def) throw new Error('unknown command: ' + name);
          if (!C.dictionary(input) || Object.keys(input).some(k => !def.args.includes(k)) ||
              (def.required || def.args).some(k => !C.own(input, k))) throw new Error('command arguments fields do not match');
          const prior = operations.get(operation);
          if (!dryRun && prior) {
            if (prior.name !== name || !C.equal(prior.args, input)) throw new Error('operation ID reused with different command');
            // Retries are part of what happened: record them, pointing at the original outcome.
            history.push({...entry, ok: true, duplicate: true, duplicate_of: prior.n});
            return {...copy(prior), duplicate: true};
          }
          const before = new Set(pending.map(r => r?.id));
          const validated = await def.validate(input, operation);
          entry.result = copy(await (dryRun ? def.preview(validated) : def.run(validated)));
          entry.ok = true;
          const created = pending.filter(r => !before.has(r?.id)).map(r => r.id);
          if (created.length) entry.created = created;
          if (name === 'store.load' && !dryRun) entry.loaded = copy(entry.result.ids);
          for (const r of pending) seenRecords.set(r.id, r);
        } catch (err) {
          entry.error = String(err.message || err);
          // A malformed operation identifier is logged without poisoning restore.
          try {C.text(entry.operation, 'operation', true);} catch (_) {
            entry.requested_operation = entry.operation; entry.operation = 'invalid-' + n;
          }
        } finally {idCommand = null;}
        history.push(entry);
        if (entry.ok && !entry.dryRun) operations.set(entry.operation, entry);
        return copy(entry);
      };
      queue = queue.then(run, run); return queue;
    };
    api.ready = () => queue;
    api.snapshot = () => copy({contract: 'dasv.session', version: 3, dataset: context.dataset,
      cell_index_rev: context.cell_index_rev, session: sessionID, baseline, committed, pending, history, next, selections:Array.from(selections.values()),view:visual.snapshot(),...(review?.snapshot()?{review:review.snapshot()}:{})});
    api.session = () => sessionID;
    // Transcript: header + compact entries + every record needed to re-execute them.
    // Callers that own extra records (e.g. the Python pilot's disk store) may add to `records`.
    api.transcript = async () => {
      const needed = new Set(baseline);
      for (const e of history) for (const id of [...(e.created || []), ...(e.loaded || [])]) needed.add(id);
      const records = {}, missing = [];
      for (const id of needed) seenRecords.has(id) ? records[id] = copy(seenRecords.get(id)) : missing.push(id);
      return {contract: 'dasv.transcript', version: 1,
        header: {session: sessionID, app, parent, dataset: context.dataset, cell_index_rev: context.cell_index_rev,
          fingerprint: await V.files.hash(fingerprintText(context, scenes, columns)), engine_api: 1,
          browser: typeof navigator === 'object' ? navigator.userAgent : null, baseline: copy(baseline)},
        entries: history.map(e => ({...Object.fromEntries(['n', 'operation', 'name', 'args', 'dryRun', 'note', 'ok', 'error', 'duplicate', 'duplicate_of', 'created', 'loaded']
          .filter(k => C.own(e, k)).map(k => [k, copy(e[k])])), summary: summarize(e)})),
        records, missing};
    };
    api.pending = () => copy(pending);
    api.pendingCount = () => pending.length;
    api.read = (args = {}) => {
      if (!C.dictionary(args) || Object.keys(args).some(k => !['offset', 'limit'].includes(k))) throw new Error('unknown read options');
      const {offset, limit} = V.query.page(args);
      const materialized = state();
      return {dataset: context.dataset, cell_index_rev: context.cell_index_rev, pending: pending.length,
        columns: materialized.columns.map(column => {
          const pairs = Object.keys(column.values).sort(C.compare).map(k => [k, column.values[k]]);
          return {...column, values: Object.fromEntries(pairs.slice(offset, offset + limit)),
            values_are:column.base===null?'column':'overrides',
            count: pairs.length, offset, limit, next_offset: offset + limit < pairs.length ? offset + limit : null};
        }), selections:Array.from(selections.values(), pin => copy(V.query.selectionSummary(pin, rows, materialized.columns, offset, limit))),
        built:built.stats(),view:visual.read(), history: copy(history.slice(-limit)), history_count: history.length,
        history_truncated: history.length > limit, errors: copy(errors.concat(storeErrors,materialized.errors))};
    };
    api.inspect = () => ({api: 1, capabilities: {records: true, session: true, select: true, column_queries: true, built_columns:true, render: canRender, capture: canRender, mail: false,
      publish: typeof publish === 'function',store_read:typeof readStore==='function'}, errors: copy(errors.concat(storeErrors,state().errors)),
      commands: Array.from(registry, ([name, def]) => ({name, args: copy(def.schema), required: copy(def.required || def.args), help: def.help, example: copy(def.example)}))});
    const firstScene = Object.keys(context.scenes)[0], firstObs = context.scenes[firstScene][0];
    const validateEdit = (a, operation) => {
      const record = {contract: 'dasv.record', version: 1, id: newID('r'), operation,
        dataset: context.dataset, cell_index_rev: context.cell_index_rev, ...copy(a), by: 'engine', at: new Date().toISOString()};
      C.record(record, context);
      const result = V.records.materialize(committed.concat(pending, [record]), context,{bases:built.bases});
      const failure = result.errors.find(e => e.records.includes(record.id));
      if (failure) throw new Error(failure.reason);
      return record;
    };
    const previewEdit = r => ({column:r.column, parent:r.parent, revision:r.id,
      affected:Object.keys(r.changes).length, scope:r.scope});
    const stageEdit = r => {pending.push(r); invalidateState(); return {status:'staged', ...previewEdit(r), record:r.id};};
    api.canvas=id=>visual.canvas(id);
    api.captures=()=>({...visual.captures(),...(review?.captures()||{})});
    // Verification only needs each capture's hash; releasing it keeps long sessions under the batch limit.
    api.releaseCapture=operation=>{visual.releaseCapture(operation);review?.release(operation);};
    api.preview=(panel,region)=>visual.preview(panel,region);
    api.command('view.clear',{args:[],schema:{},example:{},help:'Clear visible panels; an empty filter never keeps a previous view.',validate:()=>null,preview:()=>({panels:0}),run:()=>visual.clear()});
    api.command('view.set',{
      args:['panels','columns'],help:'Render explicit native regions, channel slots and categorical overlays. All panels must succeed before replacing the view.',
      schema:{panels:'1-64 {id,scene,region:full|[x,y,w,h],size:[w,h],slots:[{channel:null|name,color:#RRGGBB,gain:0..100}],overlay:null|{column,opacity,revision?,colors?:[{value,color}]}}',columns:'grid columns 1-8'},
      example:{panels:[{id:'main',scene:firstScene,region:'full',size:[256,256],slots:[],overlay:null}],columns:1},
      validate:a=>{if(!canRender) throw new Error('bundle has no packaged visual assets');return visual.validate(a);},
      preview:a=>({panels:a.panels.length,size:[a.width,a.height]}),run:a=>visual.render({panels:a.panels,columns:a.columns})
    });
    api.command('view.refresh',{
      args:[],schema:{},example:{},help:'Refresh the current view from its exact annotation branches; never retarget to an unrelated fork.',
      validate:()=>{const v=visual.snapshot();visual.validate(v);return v;},preview:v=>({panels:v.panels.length}),run:v=>visual.render(v)
    });
    api.command('view.capture',{
      args:['panel','token'],required:['panel'],schema:{panel:'panel ID or all for mosaic',token:'optional exact current render token'},
      example:{panel:'all'},help:'Capture the same panel canvases used on screen. Bitmap payload is separate from session/history.',
      validate:(a,operation)=>{if(!canRender) throw new Error('bundle has no packaged visual assets');return {args:a,operation};},
      preview:r=>{const read=visual.read();if(!read.ready||read.stale|| (C.own(r.args,'token')&&r.args.token!==read.token)) throw new Error('capture requires a current rendered view');
        if(r.args.panel!=='all'&&!read.panels.some(p=>p.panel===r.args.panel)) throw new Error('unknown capture panel');return {token:read.token};},
      run:r=>visual.capture(r.args,r.operation)
    });
    api.command('cells.select', {
      args:['scope', 'predicate', 'sample','polygon','obs'], required:['scope', 'predicate'],
      help:'Pin matching loaded IDs and source revisions. Predicate terms are ANDed. Empty matches never mean all. dryRun=true returns counts and a small ID preview without storing a pin; columns.count filters also store no pin.',
      schema:{scope:'distinct scene IDs or explicit all', predicate:'all or 1-32 AND terms {column,op,value}; op: eq | in | gt | gte | lt | lte | missing | present; missing/present omit value', sample:'optional {count,seed}; positive count and uint32 seed',polygon:'optional 3-512 native [x,y] vertices; one scene only; selects mask centroids including boundary',obs:'optional exact loaded IDs restricting eligibility; empty means no cells'},
      example:{scope:[firstScene],predicate:'all'},
      validate:async(a, operation) => {
        const columns=state().columns, scope=V.query.scope(rows,a.scope);
        let eligible=null;
        if(C.own(a,'obs')){if(!Array.isArray(a.obs)||new Set(a.obs).size!==a.obs.length||a.obs.some(id=>!rows.sceneFor.has(id)||!scope.scenes.includes(rows.sceneFor.get(id))))throw new Error('explicit IDs must belong to selected scenes');eligible=new Set(a.obs);}
        if(C.own(a,'polygon')){
          V.geometry.polygon(a.polygon);if(scope.scenes.length!==1)throw new Error('polygon selection needs exactly one scene');
          const scene=scope.scenes[0];if(!scenes[scene]?.geometry)throw new Error('polygon selection requires prepared geometry');
          const labels=V.geometry.polygonLabels(await visual.geometry(scene),a.polygon),mapping=scenes[scene].labels;
          if(!Array.isArray(mapping)||mapping.length!==context.scenes[scene].length)throw new Error('scene label mapping differs from loaded cells');
          eligible=new Set(context.scenes[scene].filter((id,i)=>labels.has(mapping[i])&&(eligible===null||eligible.has(id))));
        }
        await built.ensure(V.query.required(columns,a.predicate),scope.scenes);
        return V.query.select(context, rows, columns, a, operation,built.value,eligible);
      },
      preview:pin => V.query.selectionSummary(pin, rows, state().columns, 0, 10),
      run:pin => {
        if (selections.has(pin.id)) throw new Error('selection ID already exists');
        selections.set(pin.id, pin); return V.query.selectionSummary(pin, rows, state().columns, 0, 10);
      }
    });
    api.command('cells.forget', {
      args:['selection'], help:'Release an explicit pinned selection; records and edit history stay unchanged.',
      schema:{selection:'existing pinned selection ID'}, example:{selection:'pick'},
      validate:a => {
        C.text(a.selection, 'selection', true);
        if (!selections.has(a.selection)) throw new Error('unknown selection: ' + a.selection);
        return {selection:a.selection, count:selections.get(a.selection).obs.length};
      }, preview:r => r, run:r => {selections.delete(r.selection); return {...r,status:'forgotten'};}
    });
    for (const [name, counts] of [['columns.read', false], ['columns.count', true]]) {
      api.command(name, {
        args:['column', 'scope', 'offset', 'limit', 'selection', 'predicate'], required:['column', 'scope'],
        help:counts ? 'Count values/missingness within scenes, optionally intersected with a pinned selection and/or predicate. No new pin is stored.' : 'Read a bounded page within scenes and optional selection/predicate; no new pin is stored.',
        schema:{column:'stable ID or exact display alias', scope:'distinct scene IDs or explicit all', offset:'nonnegative page offset; default 0', limit:'1-1000 rows; default 100',selection:'optional healthy pinned selection; intersect with scope',predicate:'optional AND predicate, same syntax as cells.select; default all'},
        example:{column:'Review',scope:'all'},
        validate:async a => {
          const columns=state().columns,scope=V.query.scope(rows,a.scope);
          V.query.page(a);
          const predicate=C.own(a,'predicate')?a.predicate:'all',eligible=C.own(a,'selection')?new Set(getSelection(a.selection).obs):null;
          await built.ensure([V.query.resolve(columns,a.column),...V.query.required(columns,predicate)],scope.scenes);
          if(eligible!==null||C.own(a,'predicate'))scope.obs=V.query.select(context,rows,columns,{scope:a.scope,predicate},'query',built.value,eligible).obs;
          return {...V.query.readColumn(rows,columns,a,counts,built.value,scope),...(C.own(a,'selection')?{selection:a.selection}:{}),...(C.own(a,'predicate')?{predicate:copy(predicate)}:{})};
        }, preview:r => r, run:r => r
      });
    }
    api.command('columns.history', {
      args:['column', 'offset', 'limit'], required:['column'],
      help:'Read edit provenance along the selected tip, newest first; never replay commands.',
      schema:{column:'stable ID or exact display alias', offset:'nonnegative offset; default 0', limit:'1-1000 revisions; default 100'},
      example:{column:'Review'},
      validate:a => V.query.history(state(), committed.concat(pending), pending, a), preview:r => r, run:r => r
    });
    api.command('columns.histogram',{
      args:['column','scope','bins','threshold'],required:['column','scope'],
      schema:{column:'numeric column ID or exact alias',scope:'distinct scenes or all',bins:'1-512, default 32',threshold:'optional finite threshold; count values >= threshold'},
      example:{column:'Signal',scope:[firstScene],bins:32},help:'Read bounded numeric histogram/counts in measurement units, not normalized display-image units.',
      validate:async a=>{const source=V.query.resolve(state().columns,a.column),scope=V.query.scope(rows,a.scope);await built.ensure([source],scope.scenes);return V.query.histogram(rows,source,a,built.value);},
      preview:r=>r,run:r=>r
    });
    api.command('cells.patch', {
      args: ['column', 'name', 'value_type', 'parent', 'scope', 'changes'], help: 'Preview or stage an exact-ID partial column edit.',
      schema: {column:'opaque stable column ID', name:'nonempty display name', value_type:'text | number | boolean',
        parent:'exact parent record ID or null for a new column', scope:'nonempty distinct scene IDs',
        changes:'object mapping exact obs IDs to typed scalar values; null explicitly unsets'},
      example: {column:'manual',name:'Review',value_type:'text',parent:null,scope:[firstScene],changes:{[firstObs]:'label'}},
      validate: validateEdit, preview: previewEdit, run: stageEdit
    });
    api.command('records.import',{
      args:['records'],schema:{records:'native SHA-verified envelope strings; stage healthy lineages, never claim disk publication'},example:{records:[]},
      help:'Explicitly reopen native annotation exports without rebuilding images. Existing local edits remain; bad entries are reported and not staged.',
      validate:async a=>{
        if(!Array.isArray(a.records))throw new Error('records must be an envelope array');
        const decoded=[],failures=[],existing=new Map(committed.concat(pending).map(r=>[r.id,r]));let duplicates=0;
        for(let position=0;position<a.records.length;position++)try{
          const record=await V.records.decode(a.records[position],context);
          if(existing.has(record.id)){if(!C.equal(existing.get(record.id),record))throw new Error('record ID conflicts with local content');duplicates++;}
          else decoded.push(record);
        }catch(e){failures.push({position,error:e.message});}
        const combined=V.records.materialize(committed.concat(pending,decoded),context,{bases:built.bases});
        const valid=new Map(decoded.filter(r=>C.own(combined.aliases,r.id)).map(r=>[r.id,r]));
        for(const failure of combined.errors)if(failure.records.some(id=>decoded.some(r=>r.id===id)))failures.push(failure);
        // Parent-first staging keeps ordinary last-unsaved-edit undo valid after a reversed export.
        const ordered=parentFirst(Array.from(valid.values()),new Set([...existing.keys(),...built.bases.map(b=>b.revision)]));
        return {records:ordered,duplicates,errors:failures};
      },
      preview:r=>({staged:0,eligible:r.records.length,duplicates:r.duplicates,errors:r.errors}),
      run:r=>{if(r.records.length){pending.push(...r.records);invalidateState();}return {staged:r.records.length,duplicates:r.duplicates,errors:r.errors};}
    });
    api.command('cells.label', {
      args:['column', 'changes', 'obs', 'value', 'value_type', 'selection'], required:['column'],
      help:'Continue the current column tip by name or stable ID. New columns require value_type. Ambiguous forks require cells.patch.',
      schema:{column:'display name or stable ID', changes:'exact-ID assignments; exclusive with obs/value',
        obs:'distinct loaded obs IDs; requires value', value:'one typed scalar or null', value_type:'required for new columns only', selection:'pinned selection ID; requires value, exclusive with obs/changes'},
      example:{column:'Review',changes:{[firstObs]:'label'},value_type:'text'},
      validate:(a, operation) => {
        C.text(a.column, 'column');
        const columns = state().columns;
        const exists = columns.some(c => c.column === a.column || c.name === a.column);
        const existing = exists ? V.query.resolve(columns, a.column) : null;
        if (!existing && errors.concat(state().errors).some(e => e.column === a.column)) throw new Error('column is quarantined');
        let changes, selection = null;
        if (C.own(a, 'selection')) {
          C.text(a.selection, 'selection', true);
          if (C.own(a, 'changes') || C.own(a, 'obs') || !C.own(a, 'value')) throw new Error('selection requires value and excludes changes/obs');
          const pin = selections.get(a.selection);
          if (!pin) throw new Error('unknown selection: ' + a.selection);
          const summary = V.query.selectionSummary(pin, rows, columns);
          if (summary.stale || summary.out_of_scope) throw new Error('selection is stale or outside loaded scope; select again');
          if (!pin.obs.length) throw new Error('selection has no matching cells');
          changes = Object.fromEntries(pin.obs.map(id => [id, a.value])); selection = pin.id;
        } else if (C.own(a, 'changes')) {
          if (C.own(a, 'obs') || C.own(a, 'value')) throw new Error('use changes or obs/value, not both');
          changes = a.changes;
        } else {
          if (!Array.isArray(a.obs) || !a.obs.length || new Set(a.obs).size !== a.obs.length || !C.own(a, 'value')) throw new Error('label requires distinct obs and a value');
          for (const id of a.obs) C.text(id, 'obs ID');
          changes = Object.fromEntries(a.obs.map(id => [id, a.value]));
        }
        if (!C.dictionary(changes) || !Object.keys(changes).length) throw new Error('label needs changes');
        const sceneFor = rows.sceneFor;
        const scope = new Set();
        for (const id of Object.keys(changes)) {
          if (!sceneFor.has(id)) throw new Error('unknown/out-of-scope obs ID: ' + id);
          scope.add(sceneFor.get(id));
        }
        if (existing && C.own(a, 'value_type') && a.value_type !== existing.value_type) throw new Error('column type mismatch');
        const record = validateEdit({column:existing?.column || newID('c'), name:existing?.base_name || a.column,
          value_type:existing?.value_type || a.value_type, parent:existing?.revision || null,
          scope:Array.from(scope).sort(C.compare), changes}, operation);
        return {record, selection};
      }, preview:r => ({...previewEdit(r.record),selection:r.selection}),
      run:r => ({...stageEdit(r.record),selection:r.selection})
    });
    api.command('evidence.image',{
      args:['sha256','label'],schema:{sha256:'SHA-256 of requested PNG',label:'image source/caption'},
      example:{sha256:'0'.repeat(64),label:'Threshold screenshot'},
      help:'Log a requested image, not a scientific edit or proof of inspection. Python attaches exact pixels.',
      validate:a=>{
        if(typeof a.sha256!=='string'||!/^[a-f0-9]{64}$/.test(a.sha256))throw new Error('invalid image hash');
        C.text(a.label,'image label');if(a.label.length>500)throw new Error('image label too long');
        return copy(a);
      },preview:r=>r,run:r=>r
    });
    api.command('columns.scatter',{
      args:['scene','x','y','log','limit','bins','density_bins'],required:['scene','x','y'],
      schema:{scene:'one exact slide_scene',x:'numeric X column',y:'numeric context column',log:'optional ln(1000*x+1), default false',limit:'1-10000 sampled points, default 6000',bins:'X histogram, 8-512, default 48',density_bins:'scatter density grid per axis, 8-128, default 48'},
      example:{scene:firstScene,x:'Signal',y:'Signal'},help:'Joined numeric scatter sample, full X histogram and 75th-percentile default threshold in measurement units.',
      validate:async a=>{
        if(!C.own(context.scenes,a.scene))throw new Error('unknown scatter scene');
        const log=C.own(a,'log')?a.log:false,limit=C.own(a,'limit')?a.limit:6000,bins=C.own(a,'bins')?a.bins:48,grid=C.own(a,'density_bins')?a.density_bins:48;
        if(typeof log!=='boolean'||!Number.isInteger(limit)||limit<1||limit>10000||!Number.isInteger(bins)||bins<8||bins>512||!Number.isInteger(grid)||grid<8||grid>128)throw new Error('invalid scatter options');
        const sources=state().columns,x=V.query.resolve(sources,a.x),y=V.query.resolve(sources,a.y);
        if(x.value_type!=='number'||y.value_type!=='number')throw new Error('scatter needs numeric measurements');await built.ensure([x,y],[a.scene]);
        const pairs=[],xs=[];for(const obs of context.scenes[a.scene]){
          const xv=built.value(x,obs).value,yv=built.value(y,obs).value;if(xv!==null)xs.push(xv);
          if(xv===null||yv===null||(log&&(xv<0||yv<0)))continue;
          pairs.push({obs,x:log?Math.log1p(1000*xv):xv,y:log?Math.log1p(1000*yv):yv});
        }
        xs.sort((a,b)=>a-b);let xmin=Infinity,xmax=-Infinity,ymin=Infinity,ymax=-Infinity;
        const shownX=xs.filter(v=>!log||v>=0).map(v=>log?Math.log1p(1000*v):v);
        for(const x of shownX){xmin=Math.min(xmin,x);xmax=Math.max(xmax,x);}
        for(const p of pairs){ymin=Math.min(ymin,p.y);ymax=Math.max(ymax,p.y);}
        const counts=new Array(bins).fill(0),density=new Array(grid*grid).fill(0);
        const bin=(value,min,max,n)=>max===min?0:Math.max(0,Math.min(n-1,Math.floor((value-min)/(max-min)*n)));
        for(const x of shownX)counts[bin(x,xmin,xmax,bins)]++;
        for(const p of pairs)density[bin(p.y,ymin,ymax,grid)*grid+bin(p.x,xmin,xmax,grid)]++;
        const points=pairs.length>limit?Array.from({length:limit},(_,i)=>pairs[Math.floor(i*pairs.length/limit)]):pairs;
        return {scene:a.scene,x:{column:x.column,name:x.name,revision:x.revision},y:{column:y.column,name:y.name,revision:y.revision},log,
          total:context.scenes[a.scene].length,paired:pairs.length,histogram_total:shownX.length,points,bins,counts,density_bins:grid,density,
          bounds:shownX.length?[xmin,xmax,pairs.length?ymin:0,pairs.length?ymax:1]:null,default_threshold:xs.length?Math.round(xs[Math.min(xs.length-1,Math.floor(xs.length*.75))]*1000)/1000:null};
      },preview:r=>r,run:r=>r
    });
    api.command('thresholds.apply',{
      args:['column','thresholds','target'],schema:{column:'numeric measurement column',thresholds:'object of exact slide_scene to finite threshold',target:'text annotation column, e.g. thresh_CD45'},
      example:{column:'Signal',thresholds:{[firstScene]:1},target:'thresh_Signal'},help:'Positive when value >= cutoff (the DAS SAM / SS_Autothresh rule); label every targeted cell +/-; missing measurements are negative.',
      validate:async(a,operation)=>{
        const source=V.query.resolve(state().columns,a.column);if(source.value_type!=='number'||!C.dictionary(a.thresholds)||!Object.keys(a.thresholds).length)throw new Error('thresholds need a numeric source and explicit scene values');
        const changes={},counts={};for(const [scene,threshold]of Object.entries(a.thresholds)){
          if(!C.own(context.scenes,scene)||!Number.isFinite(threshold))throw new Error('invalid threshold scene/value');await built.ensure([source],[scene]);
          let positive=0;for(const obs of context.scenes[scene]){const value=built.value(source,obs).value,label=value!==null&&value>=threshold?'+':'-';changes[obs]=label;if(label==='+')positive++;}
          counts[scene]={positive,negative:context.scenes[scene].length-positive,total:context.scenes[scene].length};
        }
        return {edit:registry.get('cells.label').validate({column:a.target,changes,value_type:'text'},operation),counts,source:{column:source.column,revision:source.revision}};
      },preview:r=>({...previewEdit(r.edit.record),counts:r.counts,source:r.source}),run:r=>({...stageEdit(r.edit.record),counts:r.counts,source:r.source})
    });
    api.command('store.load',{
      args:[],schema:{},example:{},help:'Explicitly read the configured physical store. Only verified disk records become committed; unsaved work is retained.',
      validate:()=>{if(typeof readStore!=='function')throw new Error('no store reader configured');return null;},
      preview:()=>({status:'would_read_store'}),run:async()=>{
        const result=await readStore();C.fields(result,['records','errors','pending'],'store read');
        if(!Array.isArray(result.records)||!Array.isArray(result.errors)||!Array.isArray(result.pending))throw new Error('invalid store read result');
        for(const record of result.records)C.record(record,context,{allowExternal:true});
        const disk=byID(result.records),same=r=>(disk.get(r?.id)||[]).some(saved=>C.equal(saved,r)),lost=committed.filter(r=>!same(r));
        const retained=pending.concat(lost).filter(r=>!same(r));
        const seen=new Map();pending=retained.filter(r=>{const matches=seen.get(r?.id)||[];if(matches.some(other=>C.equal(other,r)))return false;matches.push(r);seen.set(r?.id,matches);return true;});committed=copy(result.records);
        invalidateState();
        storeErrors=copy(result.errors);if(lost.length)storeErrors.push({error:'previously saved records missing/changed; retained as pending',records:lost.map(r=>r?.id)});
        for(const record of committed)seenRecords.set(record.id,record);
        return {loaded:committed.length,pending:pending.length,incomplete:result.pending,errors:copy(storeErrors.concat(state().errors)),ids:committed.map(r=>r.id)};
      }
    });
    api.command('store.save', {
      args: [], help: 'Ask the configured writer to publish pending records; not replayed on restore.',
      schema: {}, example: {},
      validate: () => {
        if (typeof publish !== 'function') throw new Error('no publisher configured');
        const valid = state().aliases;
        return copy(parentFirst(pending.filter(r => C.own(valid, r.id)),new Set([...committed.map(r=>r?.id),...built.bases.map(b=>b.revision)])));
      },
      preview: records => ({records: records.length}),
      run: async records => {
        if (!records.length) return {status: 'unchanged', ids: []};
        const receipt = await publish(copy(records));
        if (!receipt || !Array.isArray(receipt.ids) || !C.equal(receipt.ids.slice().sort(C.compare), records.map(r => r.id).sort(C.compare))) {
          throw new Error('writer receipt does not match requested record IDs');
        }
        if (receipt.status === 'written') {
          committed.push(...records); const saved = new Set(records.map(r => r.id));
          pending = pending.filter(r => !saved.has(r.id));
          invalidateState();
        } else if (receipt.status === 'publication_requested') {
          for (const r of records) publicationRequested.add(r.id);
        } else throw new Error('writer did not acknowledge publication');
        return receipt;
      }
    });
    api.command('undo', {
      args: [], help: 'Remove the last unsaved edit. Durable records are not undone.',
      schema: {}, example: {},
      validate: () => {
        if (!pending.length) throw new Error('no unsaved edit to undo');
        if(committed.concat(pending).some(r=>r?.parent===pending.at(-1).id))throw new Error('cannot undo a parent revision while descendants remain');
        if (publicationRequested.has(pending.at(-1).id)) throw new Error('save already requested; await writer before undo');
        return pending.at(-1);
      },
      preview: r => ({record: r.id}), run: r => {pending.pop(); invalidateState(); return {record: r.id, status: 'undone'};}
    });
    if(V.cellReview)review=V.cellReview.install(api,{context,built,state,records:()=>committed.concat(pending),
      label:(args,op)=>registry.get('cells.label').validate(args,op),stage:stageEdit,baseURL:columnRoot,scenes},snapshot?.review||null);
    return api;
  }
  V.createSession = create;
  V.transcripts = {summarize, fingerprintText};
})(window);
