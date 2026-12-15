(function (root) {
  'use strict';
  const V = root.DASV, C = V.contracts;
  const copy = x => structuredClone(x);
  function create(context, {records = [], snapshot = null, publish = null} = {}) {
    C.context(context); context = copy(context);
    let committed = copy(records), pending = [], history = [], next = 0, queue = Promise.resolve();
    if (snapshot !== null) {
      C.fields(snapshot, ['contract', 'version', 'dataset', 'cell_index_rev', 'committed', 'pending', 'history', 'next'], 'session');
      if (snapshot.contract !== 'dasv.session' || snapshot.version !== 1 || snapshot.dataset !== context.dataset ||
          snapshot.cell_index_rev !== context.cell_index_rev) throw new Error('incompatible session snapshot');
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
    const registry = new Map();
    const state = () => V.records.materialize(committed.concat(pending), context);
    const api = {};
    api.command = (name, def) => {
      C.text(name, 'command');
      if (registry.has(name)) throw new Error('command registered twice: ' + name);
      if (!Array.isArray(def.args) || typeof def.validate !== 'function' || typeof def.run !== 'function' || typeof def.preview !== 'function') {
        throw new Error('command requires args, validate, run and preview');
      }
      C.fields(def.schema, def.args, 'command schema'); C.fields(def.example, def.args, 'command example');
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
          C.fields(input, def.args, 'command arguments');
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
            count: pairs.length, offset, truncated: offset > 0 || offset + limit < pairs.length};
        }), history: copy(history.slice(-limit)), history_count: history.length,
        history_truncated: history.length > limit};
    };
    api.inspect = () => ({api: 1, capabilities: {records: true, session: true, render: false, capture: false, mail: false,
      publish: typeof publish === 'function'}, commands: Array.from(registry, ([name, def]) => ({name, args: copy(def.schema), help: def.help, example: copy(def.example)}))});
    const firstScene = Object.keys(context.scenes)[0], firstObs = context.scenes[firstScene][0];
    api.command('cells.label', {
      args: ['column', 'name', 'value_type', 'parent', 'scope', 'changes'], help: 'Preview or stage an exact-ID partial column edit.',
      schema: {column:'opaque stable column ID', name:'nonempty display name', value_type:'text | number | boolean',
        parent:'exact parent record ID or null for a new column', scope:'nonempty distinct scene IDs',
        changes:'object mapping exact obs IDs to typed scalar values; null explicitly unsets'},
      example: {column:'manual',name:'Review',value_type:'text',parent:null,scope:[firstScene],changes:{[firstObs]:'label'}},
      validate: (a, operation) => {
        const record = {contract: 'dasv.record', version: 1, id: crypto.randomUUID(), operation,
          dataset: context.dataset, cell_index_rev: context.cell_index_rev, ...copy(a), by: 'engine', at: new Date().toISOString()};
        C.record(record, context); V.records.materialize(committed.concat(pending, [record]), context); return record;
      },
      preview: r => ({affected: Object.keys(r.changes).length, scope: r.scope}),
      run: r => {pending.push(r); return {status: 'staged', record: r.id, affected: Object.keys(r.changes).length};}
    });
    api.command('store.save', {
      args: [], help: 'Ask the configured writer to publish pending records; not replayed on restore.',
      schema: {}, example: {},
      validate: () => {
        if (typeof publish !== 'function') throw new Error('no publisher configured');
        state(); return copy(pending);
      },
      preview: records => ({records: records.length}),
      run: async records => {
        if (!records.length) return {status: 'unchanged', ids: []};
        const receipt = await publish(copy(records));
        if (!receipt || !Array.isArray(receipt.ids) || !C.equal(receipt.ids.slice().sort(C.compare), records.map(r => r.id).sort(C.compare))) {
          throw new Error('writer receipt does not match requested record IDs');
        }
        if (receipt.status === 'written') {committed.push(...records); pending = [];}
        else if (receipt.status !== 'publication_requested') throw new Error('writer did not acknowledge publication');
        return receipt;
      }
    });
    api.command('undo', {
      args: [], help: 'Remove the last unsaved edit. Durable records are not undone.',
      schema: {}, example: {},
      validate: () => {if (!pending.length) throw new Error('no unsaved edit to undo'); return pending.at(-1);},
      preview: r => ({record: r.id}), run: r => {pending.pop(); return {record: r.id, status: 'undone'};}
    });
    return api;
  }
  V.createSession = create;
})(window);
