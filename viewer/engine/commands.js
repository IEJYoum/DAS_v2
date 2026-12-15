(function (root) {
  'use strict';
  const V = root.DASV, C = V.contracts;
  const copy = x => structuredClone(x);
  function create(context, {records = [], snapshot = null, publish = null, errors = []} = {}) {
    C.context(context); context = copy(context);
    let committed = copy(records), pending = [], history = [], next = 0, queue = Promise.resolve();
    if (snapshot !== null) {
      C.fields(snapshot, ['contract', 'version', 'dataset', 'cell_index_rev', 'committed', 'pending', 'history', 'next'], 'session');
      if (snapshot.contract !== 'dasv.session' || snapshot.version !== 1 || snapshot.dataset !== context.dataset ||
          typeof snapshot.cell_index_rev !== 'string') throw new Error('incompatible session snapshot');
      if (!Array.isArray(snapshot.committed) || !Array.isArray(snapshot.pending) || !Array.isArray(snapshot.history) ||
          !Number.isSafeInteger(snapshot.next) || snapshot.next < 0) throw new Error('invalid session snapshot');
      committed = copy(snapshot.committed); pending = copy(snapshot.pending); history = copy(snapshot.history); next = snapshot.next;
      const seen = new Set();
      for (const entry of history) {
        if (!Number.isSafeInteger(entry.n) || entry.n < 0 || entry.n >= next || seen.has(entry.n) ||
            typeof entry.ok !== 'boolean' || typeof entry.name !== 'string') throw new Error('invalid session history');
        C.text(entry.operation, 'history operation', true); seen.add(entry.n);
      }
    }
    V.records.materialize(committed.concat(pending), context);
    const registry = new Map(), publicationRequested = new Set();
    const state = () => V.records.materialize(committed.concat(pending), context);
    const api = {};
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
      const n = next++, input = copy(args);
      const run = async () => {
        const entry = {n, operation, name, args: input, dryRun, ok: false};
        try {
          if (!validOptions || Object.keys(options).some(k => !['operation', 'dryRun'].includes(k))) throw new Error('unknown command options');
          C.text(operation, 'operation', true);
          if (typeof dryRun !== 'boolean') throw new Error('dryRun must be boolean');
          const def = registry.get(name);
          if (!def) throw new Error('unknown command: ' + name);
          if (!C.dictionary(input) || Object.keys(input).some(k => !def.args.includes(k)) ||
              (def.required || def.args).some(k => !C.own(input, k))) throw new Error('command arguments fields do not match');
          const prior = history.find(e => e.operation === operation && !e.dryRun && e.ok);
          if (!dryRun && prior) {
            if (prior.name !== name || !C.equal(prior.args, input)) throw new Error('operation ID reused with different command');
            return {...copy(prior), duplicate: true};
          }
          const validated = def.validate(input, operation);
          entry.result = copy(await (dryRun ? def.preview(validated) : def.run(validated)));
          entry.ok = true;
        } catch (err) {
          entry.error = String(err.message || err);
          // A malformed operation identifier is logged without poisoning restore.
          try {C.text(entry.operation, 'operation', true);} catch (_) {
            entry.requested_operation = entry.operation; entry.operation = 'invalid-' + n;
          }
        }
        history.push(entry); return copy(entry);
      };
      queue = queue.then(run, run); return queue;
    };
    api.ready = () => queue;
    api.snapshot = () => copy({contract: 'dasv.session', version: 1, dataset: context.dataset,
      cell_index_rev: context.cell_index_rev, committed, pending, history, next});
    api.pending = () => copy(pending);
    api.read = ({offset = 0, limit = 100} = {}) => {
      if (!Number.isSafeInteger(offset) || offset < 0 || !Number.isSafeInteger(limit) || limit < 1 || limit > 1000) throw new Error('invalid read page');
      const materialized = state();
      return {dataset: context.dataset, cell_index_rev: context.cell_index_rev, pending: pending.length,
        columns: materialized.columns.map(column => {
          const pairs = Object.keys(column.values).sort(C.compare).map(k => [k, column.values[k]]);
          return {...column, values: Object.fromEntries(pairs.slice(offset, offset + limit)),
            count: pairs.length, offset, limit, next_offset: offset + limit < pairs.length ? offset + limit : null};
        }), history: copy(history.slice(-limit)), history_count: history.length,
        history_truncated: history.length > limit, errors: copy(errors.concat(materialized.errors))};
    };
    api.inspect = () => ({api: 1, capabilities: {records: true, session: true, render: false, capture: false, mail: false,
      publish: typeof publish === 'function'}, errors: copy(errors.concat(state().errors)),
      commands: Array.from(registry, ([name, def]) => ({name, args: copy(def.schema), required: def.required || def.args, help: def.help, example: copy(def.example)}))});
    const firstScene = Object.keys(context.scenes)[0], firstObs = context.scenes[firstScene][0];
    const validateEdit = (a, operation) => {
      const record = {contract: 'dasv.record', version: 1, id: crypto.randomUUID(), operation,
        dataset: context.dataset, cell_index_rev: context.cell_index_rev, ...copy(a), by: 'engine', at: new Date().toISOString()};
      C.record(record, context);
      const result = V.records.materialize(committed.concat(pending, [record]), context);
      const failure = result.errors.find(e => e.records.includes(record.id));
      if (failure) throw new Error(failure.reason);
      return record;
    };
    const previewEdit = r => ({column:r.column, parent:r.parent, revision:r.id,
      affected:Object.keys(r.changes).length, scope:r.scope});
    const stageEdit = r => {pending.push(r); return {status:'staged', ...previewEdit(r), record:r.id};};
    api.command('cells.patch', {
      args: ['column', 'name', 'value_type', 'parent', 'scope', 'changes'], help: 'Preview or stage an exact-ID partial column edit.',
      schema: {column:'opaque stable column ID', name:'nonempty display name', value_type:'text | number | boolean',
        parent:'exact parent record ID or null for a new column', scope:'nonempty distinct scene IDs',
        changes:'object mapping exact obs IDs to typed scalar values; null explicitly unsets'},
      example: {column:'manual',name:'Review',value_type:'text',parent:null,scope:[firstScene],changes:{[firstObs]:'label'}},
      validate: validateEdit, preview: previewEdit, run: stageEdit
    });
    api.command('cells.label', {
      args:['column', 'changes', 'obs', 'value', 'value_type'], required:['column'],
      help:'Continue the current column tip by name or stable ID. New columns require value_type. Ambiguous forks require cells.patch.',
      schema:{column:'display name or stable ID', changes:'exact-ID assignments; exclusive with obs/value',
        obs:'distinct loaded obs IDs; requires value', value:'one typed scalar or null', value_type:'required for new columns only'},
      example:{column:'Review',changes:{[firstObs]:'label'},value_type:'text'},
      validate:(a, operation) => {
        C.text(a.column, 'column');
        const columns = state().columns;
        const byID = columns.filter(c => c.column === a.column);
        const matches = byID.length ? byID : columns.filter(c => c.name === a.column);
        if (matches.length > 1) throw new Error('ambiguous column fork; use cells.patch with an explicit parent');
        const existing = matches[0];
        if (!existing && errors.concat(state().errors).some(e => e.column === a.column)) throw new Error('column is quarantined');
        let changes;
        if (C.own(a, 'changes')) {
          if (C.own(a, 'obs') || C.own(a, 'value')) throw new Error('use changes or obs/value, not both');
          changes = a.changes;
        } else {
          if (!Array.isArray(a.obs) || !a.obs.length || new Set(a.obs).size !== a.obs.length || !C.own(a, 'value')) throw new Error('label requires distinct obs and a value');
          for (const id of a.obs) C.text(id, 'obs ID');
          changes = Object.fromEntries(a.obs.map(id => [id, a.value]));
        }
        if (!C.dictionary(changes) || !Object.keys(changes).length) throw new Error('label needs changes');
        const sceneFor = new Map(Object.entries(context.scenes).flatMap(([s, ids]) => ids.map(id => [id, s])));
        const scope = new Set();
        for (const id of Object.keys(changes)) {
          if (!sceneFor.has(id)) throw new Error('unknown/out-of-scope obs ID: ' + id);
          scope.add(sceneFor.get(id));
        }
        if (existing && C.own(a, 'value_type') && a.value_type !== existing.value_type) throw new Error('column type mismatch');
        return validateEdit({column:existing?.column || crypto.randomUUID(), name:existing?.base_name || a.column,
          value_type:existing?.value_type || a.value_type, parent:existing?.revision || null,
          scope:Array.from(scope).sort(C.compare), changes}, operation);
      }, preview:previewEdit, run:stageEdit
    });
    api.command('store.save', {
      args: [], help: 'Ask the configured writer to publish pending records; not replayed on restore.',
      schema: {}, example: {},
      validate: () => {
        if (typeof publish !== 'function') throw new Error('no publisher configured');
        const valid = state().aliases;
        return copy(pending.filter(r => C.own(valid, r.id)));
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
        if (publicationRequested.has(pending.at(-1).id)) throw new Error('save already requested; await writer before undo');
        return pending.at(-1);
      },
      preview: r => ({record: r.id}), run: r => {pending.pop(); return {record: r.id, status: 'undone'};}
    });
    return api;
  }
  V.createSession = create;
})(window);
