(function (root) {
  'use strict';
  const V = root.DASV = root.DASV || {};
  const dictionary = x => x !== null && typeof x === 'object' && !Array.isArray(x);
  const own = (x, key) => Object.prototype.hasOwnProperty.call(x, key);
  const compare = (a, b) => {
    const x = Array.from(a), y = Array.from(b);
    for (let i = 0; i < Math.min(x.length, y.length); i++) {
      if (x[i] !== y[i]) return x[i].codePointAt(0) - y[i].codePointAt(0);
    }
    return x.length - y.length;
  };
  function text(value, label, opaque = false, allowBlank = false) {
    if (typeof value !== 'string' || (!allowBlank && !value.trim())) throw new Error(label + ' must be nonempty text');
    for (const ch of value) {
      const n = ch.codePointAt(0);
      if (n >= 0xd800 && n <= 0xdfff) throw new Error(label + ' contains an invalid Unicode surrogate');
    }
    if (opaque && !/^[A-Za-z0-9_-]{1,128}$/.test(value)) throw new Error(label + ' must be an opaque safe identifier');
    return value;
  }
  function fields(value, names, label) {
    if (!dictionary(value) || JSON.stringify(Object.keys(value).sort()) !== JSON.stringify(names.slice().sort())) {
      throw new Error(label + ' fields do not match');
    }
  }
  function context(value) {
    fields(value, ['contract', 'version', 'dataset', 'cell_index_rev', 'scenes'], 'context');
    if (value.contract !== 'dasv.context' || value.version !== 1) throw new Error('unsupported context contract/version');
    text(value.dataset, 'dataset'); text(value.cell_index_rev, 'cell_index_rev');
    if (!dictionary(value.scenes) || !Object.keys(value.scenes).length) throw new Error('context needs explicit scenes');
    const seen = new Set();
    for (const [scene, ids] of Object.entries(value.scenes)) {
      text(scene, 'scene');
      if (!Array.isArray(ids) || !ids.length) throw new Error('scene needs a nonempty obs-ID array');
      for (const id of ids) {
        text(id, 'obs ID');
        if (seen.has(id)) throw new Error('duplicate obs ID: ' + id);
        seen.add(id);
      }
    }
    return value;
  }
  function publicationTime(value) {
    text(value, 'at');
    if (!/^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d{1,3})?Z$/.test(value)) throw new Error('at must be an ISO UTC timestamp with at most milliseconds');
    const time = Date.parse(value);
    if (value.startsWith('0000-') || !Number.isFinite(time) || new Date(time).toISOString().slice(0, 19) !== value.slice(0, 19)) throw new Error('invalid at timestamp');
    return time;
  }
  function record(value, ctx, {allowExternal = false} = {}) {
    context(ctx);
    fields(value, ['contract', 'version', 'id', 'operation', 'dataset', 'cell_index_rev',
      'column', 'name', 'value_type', 'parent', 'scope', 'changes', 'by', 'at'], 'record');
    if (value.contract !== 'dasv.record' || value.version !== 1) throw new Error('unsupported record contract/version');
    for (const key of ['id', 'operation', 'column']) text(value[key], key, true);
    if (value.id.startsWith('built_')) throw new Error('built_ record IDs are reserved for source revisions');
    for (const key of ['name', 'by', 'at']) text(value[key], key);
    if (value.dataset !== ctx.dataset) throw new Error('record has incompatible dataset');
    text(value.cell_index_rev, 'cell_index_rev'); publicationTime(value.at);
    if (value.parent !== null) text(value.parent, 'parent', true);
    if (value.parent === value.id) throw new Error('record cannot parent itself');
    if (!['text', 'number', 'boolean'].includes(value.value_type)) throw new Error('unsupported value_type');
    if (!Array.isArray(value.scope) || !value.scope.length || new Set(value.scope).size !== value.scope.length) {
      throw new Error('scope must contain distinct scenes');
    }
    const allowed = new Set();
    for (const scene of value.scope) {
      text(scene, 'scope scene');
      if (!allowExternal && !own(ctx.scenes, scene)) throw new Error('unknown scope scene: ' + scene);
      for (const id of own(ctx.scenes, scene) ? ctx.scenes[scene] : []) allowed.add(id);
    }
    const loaded = new Set(Object.values(ctx.scenes).flat());
    if (!dictionary(value.changes) || !Object.keys(value.changes).length) throw new Error('record needs explicit changes');
    for (const [id, v] of Object.entries(value.changes)) {
      text(id, 'obs ID');
      if (!allowed.has(id) && (!allowExternal || loaded.has(id))) throw new Error('unknown/out-of-scope obs ID: ' + id);
      if (v === null) continue;
      const valid = (value.value_type === 'text' && typeof v === 'string') ||
        (value.value_type === 'boolean' && typeof v === 'boolean') ||
        (value.value_type === 'number' && typeof v === 'number' && Number.isFinite(v) && Math.abs(v) <= Number.MAX_SAFE_INTEGER);
      if (!valid) throw new Error('invalid ' + value.value_type + ' value for ' + id);
      if (typeof v === 'string') text(v, 'value', false, true);
    }
    return value;
  }
  function equal(a, b) {
    if (a === b) return true;
    if (!a || !b || typeof a !== typeof b) return false;
    if (Array.isArray(a)) return Array.isArray(b) && a.length === b.length && a.every((x, i) => equal(x, b[i]));
    return dictionary(a) && dictionary(b) && Object.keys(a).length === Object.keys(b).length &&
      Object.keys(a).every(k => own(b, k) && equal(a[k], b[k]));
  }
  function bases(value) {
    if (!Array.isArray(value)) throw new Error('built bases must be an array');
    const seen = new Set(), definitions=new Map();
    for (const base of value) {
      fields(base, ['column', 'name', 'value_type', 'revision'], 'built base');
      text(base.column, 'column', true); text(base.name, 'name');
      if (!['text', 'number', 'boolean'].includes(base.value_type)) throw new Error('unsupported value_type');
      if (typeof base.revision !== 'string' || !/^built_[0-9a-f]{64}$/.test(base.revision)) throw new Error('invalid built revision');
      if (seen.has(base.revision)) throw new Error('duplicate built revision');
      seen.add(base.revision);
      const definition=[base.name,base.value_type];
      if(definitions.has(base.column) && !equal(definitions.get(base.column),definition)) throw new Error('inconsistent built column definition');
      definitions.set(base.column,definition);
    }
    return value;
  }
  V.contracts = {dictionary, own, compare, text, fields, context, record, equal, publicationTime, bases};
})(window);
