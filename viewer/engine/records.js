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
    return JSON.stringify([record.dataset, record.column, record.name,
      record.value_type, parent, record.scope.slice().sort(C.compare),
      Object.keys(record.changes).sort(C.compare).map(k => [k, number(record.changes[k])])]);
  }
  function materialize(records, context, {strict = false, bases = []} = {}) {
    C.context(context);
    C.bases(bases);
    const baseIDs=new Set(bases.map(base=>base.revision));
    const pending = new Map(), definitions = new Map(), errors = [], rejected = new Set();
    for (const base of bases) {
      if (!definitions.has(base.column)) definitions.set(base.column, new Set());
      definitions.get(base.column).add(JSON.stringify([base.name, base.value_type]));
    }
    const reject = (id, column, reason) => {
      if(baseIDs.has(id)){errors.push({column,records:[id],reason}); return;}
      if (id === null || !rejected.has(id)) {
        if (id !== null) rejected.add(id);
        errors.push({column, records:[id], reason});
      }
    };
    for (const record of records) {
      try {C.record(record, context, {allowExternal:true});} catch (err) {
        reject(typeof record?.id === 'string' ? record.id : null, record?.column ?? null, String(err.message)); continue;
      }
      if (!definitions.has(record.column)) definitions.set(record.column, new Set());
      definitions.get(record.column).add(JSON.stringify([record.name, record.value_type]));
      if (record.parent === null && bases.some(b => b.column === record.column)) reject(record.id, record.column, 'built column edit needs a base parent');
      if (pending.has(record.id) && !C.equal(pending.get(record.id), record)) reject(record.id, null, 'record ID reused with different content');
      pending.set(record.id, record);
    }
    for (const record of pending.values()) {
      if (definitions.get(record.column).size > 1) reject(record.id, record.column, 'column ID reused with different name/type');
    }
    const allRecords = new Map(pending);
    for (const id of rejected) pending.delete(id);
    const aliases = new Map(), nodes = new Map(), signatures = new Map(), operations = new Map();
    for (const base of bases) {
      aliases.set(base.revision, base.revision);
      nodes.set(base.revision, {record:{...base,id:base.revision,at:'0001-01-01T00:00:00Z',changes:{}},parent:null,base:base.revision});
    }
    while (pending.size) {
      let progressed = false;
      for (const id of Array.from(pending.keys()).sort((a, b) => C.publicationTime(pending.get(a).at) - C.publicationTime(pending.get(b).at) || C.compare(a, b))) {
        const record = pending.get(id);
        if (rejected.has(record.parent)) {
          reject(id, record.column, 'quarantined ancestor'); pending.delete(id); progressed = true; continue;
        }
        if (record.parent !== null && !aliases.has(record.parent)) continue;
        const parent = record.parent === null ? null : aliases.get(record.parent);
        if (parent !== null) {
          const prior = nodes.get(parent).record;
          if (['column', 'name', 'value_type'].some(k => record[k] !== prior[k])) {
            reject(id, record.column, 'parent column/name/type mismatch'); pending.delete(id); progressed = true; continue;
          }
        }
        const signature = semanticKey(record, parent);
        if (!operations.has(record.operation)) operations.set(record.operation, []);
        operations.get(record.operation).push([id, signature]);
        let canonical = signatures.get(signature);
        if (canonical === undefined) {
          canonical = id;
          nodes.set(id, {record, parent, base:parent === null ? null : nodes.get(parent).base}); signatures.set(signature, id);
        }
        aliases.set(id, canonical); pending.delete(id); progressed = true;
      }
      if (!progressed) {
        for (const [id, record] of pending) reject(id, record.column,
          record.parent?.startsWith('built_') ? 'missing built source revision: '+record.parent : 'missing parent or cycle');
        break;
      }
    }
    for (const edits of operations.values()) {
      if (new Set(edits.map(([, signature]) => signature)).size > 1) {
        for (const [id] of edits) reject(id, allRecords.get(id).column, 'operation ID reused with different edit');
      }
    }
    let changed = true;
    while (changed) {
      changed = false;
      for (const [id, record] of allRecords) {
        if (!rejected.has(id) && (rejected.has(record.parent) || rejected.has(aliases.get(id)))) {
          reject(id, record.column, 'quarantined ancestor or alias'); changed = true;
        }
      }
    }
    for (const id of rejected) {nodes.delete(id); aliases.delete(id);}
    const parents = new Set(Array.from(nodes.values(), n => n.parent));
    const lineage = node => {
      const path = [[C.publicationTime(node.record.at), node.record.id]];
      while (node.parent !== null) {node = nodes.get(node.parent); path.push([C.publicationTime(node.record.at), node.record.id]);}
      return path.reverse();
    };
    const comparePath = (a, b) => {
      const x = lineage(a), y = lineage(b);
      for (let i = 0; i < Math.min(x.length, y.length); i++) {const n = x[i][0] - y[i][0] || C.compare(x[i][1], y[i][1]); if (n) return n;}
      return x.length - y.length;
    };
    const tips = Array.from(nodes).filter(([id]) => !parents.has(id)).map(([, n]) => n)
      .sort(comparePath);
    const reserved = new Set(tips.map(n => n.record.name)), used = new Set();
    const loaded = new Set(Object.values(context.scenes).flat());
    const columns = tips.map(node => {
      const record = node.record; let name = record.name, suffix = 2;
      const values = new Map(); let ancestor = node;
      while (ancestor !== null) {
        for (const [key, value] of Object.entries(ancestor.record.changes)) if (!values.has(key)) values.set(key, value);
        ancestor = ancestor.parent === null ? null : nodes.get(ancestor.parent);
      }
      if (used.has(name)) {
        while (used.has(record.name + '_' + suffix) || reserved.has(record.name + '_' + suffix)) suffix++;
        name = record.name + '_' + suffix;
      }
      used.add(name);
      return {column: record.column, revision: record.id, name, base_name: record.name,
        value_type: record.value_type, base:node.base,
        values: Object.fromEntries(Array.from(values).filter(([k]) => loaded.has(k)).sort((a,b)=>C.compare(a[0],b[0]))),
        out_of_scope: Array.from(values.keys()).filter(k => !loaded.has(k)).length};
    });
    errors.sort((a, b) => C.compare(a.records[0] || '', b.records[0] || '') || C.compare(a.reason, b.reason));
    if (strict && errors.length) throw new Error(errors.map(e => e.reason + ': ' + e.records[0]).join('; '));
    return {columns, aliases: Object.fromEntries(Array.from(aliases).sort((a, b) => C.compare(a[0], b[0]))), errors};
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
    return C.record(JSON.parse(envelope.payload), context, {allowExternal:true});
  }
  async function encode(record,context){
    C.record(record,context,{allowExternal:true});
    const payload=JSON.stringify(record);
    return JSON.stringify({contract:'dasv.file',version:1,payload,sha256:await V.files.hash(payload)});
  }
  V.records = {semanticKey, materialize, decode,encode};
})(window);
