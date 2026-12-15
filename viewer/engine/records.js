(function (root) {
  'use strict';
  const V = root.DASV, C = V.contracts;
  function semanticKey(record, parent) {
    const number = value => {
      if (typeof value !== 'number') return value;
      const bytes = new Uint8Array(8);
      new DataView(bytes.buffer).setFloat64(0, value === 0 ? 0 : value, false);
      return {number: Array.from(bytes, x => x.toString(16).padStart(2, '0')).join('')};
    };
    return JSON.stringify([record.dataset, record.cell_index_rev, record.column, record.name,
      record.value_type, parent, record.scope.slice().sort(C.compare),
      Object.keys(record.changes).sort(C.compare).map(k => [k, number(record.changes[k])])]);
  }
  function materialize(records, context) {
    C.context(context);
    const pending = new Map(), definitions = new Map();
    for (const record of records) {
      C.record(record, context);
      const definition = [record.name, record.value_type];
      if (definitions.has(record.column) && !C.equal(definitions.get(record.column), definition)) throw new Error('column ID reused with different name/type: ' + record.column);
      definitions.set(record.column, definition);
      if (pending.has(record.id) && !C.equal(pending.get(record.id), record)) throw new Error('record ID reused with different content: ' + record.id);
      pending.set(record.id, record);
    }
    const aliases = new Map(), nodes = new Map(), signatures = new Map(), operations = new Map();
    while (pending.size) {
      let progressed = false;
      for (const id of Array.from(pending.keys()).sort(C.compare)) {
        const record = pending.get(id);
        if (record.parent !== null && !aliases.has(record.parent)) continue;
        const parent = record.parent === null ? null : aliases.get(record.parent);
        if (parent !== null) {
          const prior = nodes.get(parent).record;
          if (['column', 'name', 'value_type'].some(k => record[k] !== prior[k])) throw new Error('parent column/name/type mismatch: ' + id);
        }
        const signature = semanticKey(record, parent);
        if (operations.has(record.operation) && operations.get(record.operation) !== signature) {
          throw new Error('operation ID reused with different edit: ' + record.operation);
        }
        operations.set(record.operation, signature);
        let canonical = signatures.get(signature);
        if (canonical === undefined) {
          canonical = id;
          const values = {...(parent === null ? {} : nodes.get(parent).values), ...record.changes};
          nodes.set(id, {record, parent, values}); signatures.set(signature, id);
        }
        aliases.set(id, canonical); pending.delete(id); progressed = true;
      }
      if (!progressed) throw new Error('missing parent or cycle: ' + Array.from(pending.keys()).sort(C.compare).join(', '));
    }
    const parents = new Set(Array.from(nodes.values(), n => n.parent));
    const lineage = node => {
      const path = [node.record.id];
      while (node.parent !== null) {node = nodes.get(node.parent); path.push(node.record.id);}
      return path.reverse();
    };
    const comparePath = (a, b) => {
      const x = lineage(a), y = lineage(b);
      for (let i = 0; i < Math.min(x.length, y.length); i++) {const n = C.compare(x[i], y[i]); if (n) return n;}
      return x.length - y.length;
    };
    const tips = Array.from(nodes).filter(([id]) => !parents.has(id)).map(([, n]) => n)
      .sort((a, b) => C.compare(a.record.column, b.record.column) || comparePath(a, b));
    const reserved = new Set(tips.map(n => n.record.name)), used = new Set();
    const columns = tips.map(node => {
      const record = node.record; let name = record.name, suffix = 2;
      if (used.has(name)) {
        while (used.has(record.name + '_' + suffix) || reserved.has(record.name + '_' + suffix)) suffix++;
        name = record.name + '_' + suffix;
      }
      used.add(name);
      return {column: record.column, revision: record.id, name, base_name: record.name,
        value_type: record.value_type,
        values: Object.fromEntries(Object.keys(node.values).sort(C.compare).map(k => [k, node.values[k]]))};
    });
    return {columns, aliases: Object.fromEntries(Array.from(aliases).sort((a, b) => C.compare(a[0], b[0])))};
  }
  async function decode(text, context) {
    const envelope = JSON.parse(text);
    C.fields(envelope, ['contract', 'version', 'payload', 'sha256'], 'envelope');
    if (envelope.contract !== 'dasv.file' || envelope.version !== 1 || typeof envelope.payload !== 'string') {
      throw new Error('unsupported record envelope');
    }
    const digest = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(envelope.payload));
    const hash = Array.from(new Uint8Array(digest), x => x.toString(16).padStart(2, '0')).join('');
    if (hash !== envelope.sha256) throw new Error('record integrity check failed');
    return C.record(JSON.parse(envelope.payload), context);
  }
  V.records = {semanticKey, materialize, decode};
})(window);
