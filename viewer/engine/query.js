(function (root) {
  'use strict';
  const V = root.DASV, C = V.contracts;
  function resolve(columns, name) {
    C.text(name, 'column');
    const byID = columns.filter(c => c.column === name);
    const matches = byID.length ? byID : columns.filter(c => c.name === name);
    if (matches.length > 1) throw new Error('ambiguous column fork; use an exact display alias');
    if (!matches.length) throw new Error('unknown or quarantined column: ' + name);
    return matches[0];
  }
  function index(context) {
    const scenes = new Map(Object.entries(context.scenes).map(([scene, ids]) => [scene, ids.slice().sort(C.compare)]));
    return {scenes, all:Array.from(scenes.values()).flat().sort(C.compare),
      sceneFor:new Map(Array.from(scenes, ([scene, ids]) => ids.map(id => [id, scene])).flat())};
  }
  function scope(rows, value) {
    const scenes = value === 'all' ? Array.from(rows.scenes.keys()) : value;
    if (!Array.isArray(scenes) || !scenes.length || new Set(scenes).size !== scenes.length) throw new Error('scope requires distinct scenes or explicit all');
    for (const scene of scenes) {
      C.text(scene, 'scope scene');
      if (!rows.scenes.has(scene)) throw new Error('unknown scope scene: ' + scene);
    }
    const sorted = scenes.slice().sort(C.compare);
    const obs = sorted.length === rows.scenes.size ? rows.all : sorted.length === 1 ? rows.scenes.get(sorted[0]) : sorted.flatMap(s => rows.scenes.get(s)).sort(C.compare);
    return {scenes:sorted, obs};
  }
  function scalar(value, type) {
    if (value === null) return;
    if (type === 'text') {C.text(value, 'predicate value', false, true); return;}
    if (type === 'boolean' && typeof value === 'boolean') return;
    if (type === 'number' && typeof value === 'number' && Number.isFinite(value) && Math.abs(value) <= Number.MAX_SAFE_INTEGER) return;
    throw new Error('predicate value must match column type: ' + type);
  }
  function predicateTerms(predicate) {
    if (predicate === 'all') return [];
    if (!Array.isArray(predicate) || !predicate.length || predicate.length > 32) throw new Error('predicate requires 1-32 AND terms or explicit all');
    for (const term of predicate) {
      if (!C.dictionary(term)) throw new Error('invalid predicate term');
      const unary = ['missing', 'present'].includes(term.op);
      C.fields(term, unary ? ['column', 'op'] : ['column', 'op', 'value'], 'predicate');
      C.text(term.column, 'predicate column');
      if (!['eq', 'in', 'gt', 'gte', 'lt', 'lte', 'missing', 'present'].includes(term.op)) throw new Error('unknown predicate operator: ' + term.op);
      if (term.op === 'in') {
        if (!Array.isArray(term.value) || !term.value.length || term.value.length > 1000) throw new Error('in requires 1-1000 typed values');
      }
      for (const value of unary ? [] : term.op === 'in' ? term.value : [term.value]) {
        scalar(value, typeof value === 'string' ? 'text' : typeof value);
      }
    }
    return predicate;
  }
  function predicates(columns, predicate) {
    return predicateTerms(predicate).map(term => {
      const column = resolve(columns, term.column), op = term.op;
      for (const value of ['missing', 'present'].includes(op) ? [] : op === 'in' ? term.value : [term.value]) scalar(value, column.value_type);
      if (['gt', 'gte', 'lt', 'lte'].includes(op) && (column.value_type !== 'number' || term.value === null)) throw new Error('ordered comparisons require a numeric column and value');
      return {column, op, value:term.value};
    });
  }
  function matches(id, term, readValue) {
    const {present:has,value}=readValue(term.column,id);
    if (term.op === 'missing') return !has || value === null;
    if (term.op === 'present') return has && value !== null;
    if (!has) return false;
    if (term.op === 'eq') return value === term.value;
    if (term.op === 'in') return term.value.includes(value);
    if (value === null) return false;
    if (term.op === 'gt') return value > term.value;
    if (term.op === 'gte') return value >= term.value;
    if (term.op === 'lt') return value < term.value;
    return value <= term.value;
  }
  function sampleOptions(value) {
    if (value === null) return;
    C.fields(value, ['count', 'seed'], 'sample');
    if (!Number.isSafeInteger(value.count) || value.count < 1 || !Number.isInteger(value.seed) || value.seed < 0 || value.seed > 0xffffffff) throw new Error('sample requires positive count and uint32 seed');
  }
  function select(context, rows, columns, args, id, readValue,eligible=null) {
    const selected = scope(rows, args.scope), terms = predicates(columns, args.predicate);
    const sample = C.own(args, 'sample') ? args.sample : null;
    sampleOptions(sample);
    let obs = selected.obs.filter(obs => (eligible===null||eligible.has(obs))&&terms.every(term => matches(obs, term, readValue)));
    const matched = obs.length;
    if (sample !== null) {
      if (sample.count > matched) throw new Error('sample count exceeds matching cells');
      let seed = sample.seed;
      // Seeded partial Fisher-Yates over sorted exact IDs; independent of input order.
      for (let i = 0; i < sample.count; i++) {
        seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
        const j = i + Math.floor((seed / 0x100000000) * (obs.length - i));
        [obs[i], obs[j]] = [obs[j], obs[i]];
      }
      obs = obs.slice(0, sample.count).sort(C.compare);
    }
    const dependencies = new Map(terms.map(t => [t.column.revision, {column:t.column.column, revision:t.column.revision}]));
    return {id, cell_index_rev:context.cell_index_rev, scope:selected.scenes, predicate:structuredClone(args.predicate),
      columns:Array.from(dependencies.values()).sort((a, b) => C.compare(a.revision, b.revision)), sample,
      matched, obs,...(C.own(args,'polygon')?{polygon:structuredClone(args.polygon)}:{})};
  }
  function validateSelection(pin) {
    C.fields(pin, ['id', 'cell_index_rev', 'scope', 'predicate', 'columns', 'sample', 'matched', 'obs',...(C.own(pin,'polygon')?['polygon']:[])], 'selection');
    C.text(pin.id, 'selection', true); C.text(pin.cell_index_rev, 'selection revision');
    for (const field of ['scope', 'obs']) {
      if (!Array.isArray(pin[field]) || new Set(pin[field]).size !== pin[field].length) throw new Error('invalid selection ' + field);
      for (const value of pin[field]) C.text(value, 'selection ' + field);
    }
    if (!pin.scope.length || !Number.isSafeInteger(pin.matched) || pin.matched < pin.obs.length) throw new Error('invalid selection counts/scope');
    if(C.own(pin,'polygon')){V.geometry.polygon(pin.polygon);if(pin.scope.length!==1)throw new Error('polygon selection needs exactly one scene');}
    if (!Array.isArray(pin.columns)) throw new Error('invalid selection columns');
    for (const column of pin.columns) {
      C.fields(column, ['column', 'revision'], 'selection column');
      C.text(column.column, 'column', true); C.text(column.revision, 'revision', true);
    }
    sampleOptions(pin.sample);
    if ((pin.sample === null && pin.matched !== pin.obs.length) || (pin.sample !== null && pin.sample.count !== pin.obs.length)) throw new Error('invalid saved sample count');
    const terms = predicateTerms(pin.predicate);
    if ((!terms.length && pin.columns.length) || (terms.length && !pin.columns.length) ||
        pin.columns.length > terms.length || new Set(pin.columns.map(c => c.revision)).size !== pin.columns.length) throw new Error('invalid selection dependencies');
    return pin;
  }
  function selectionSummary(pin, rows, columns, offset = 0, limit = 100) {
    const revisions = new Set(columns.map(c => c.revision));
    const per_scene=Object.fromEntries(pin.scope.map(scene=>[scene,0]));for(const id of pin.obs){const scene=rows.sceneFor.get(id);if(C.own(per_scene,scene))per_scene[scene]++;}
    return {selection:pin.id, cell_index_rev:pin.cell_index_rev, scope:pin.scope, predicate:pin.predicate,
      per_scene,
      columns:pin.columns, sample:pin.sample, matched:pin.matched, count:pin.obs.length,
      out_of_scope:pin.obs.filter(id => !rows.sceneFor.has(id)).length,
      stale:pin.columns.some(c => !revisions.has(c.revision)),
      obs:pin.obs.slice(offset, offset + limit), offset, limit,
      next_offset:offset + limit < pin.obs.length ? offset + limit : null,...(C.own(pin,'polygon')?{polygon:structuredClone(pin.polygon),rule:'mask-centroid'}:{})};
  }
  function page(args) {
    const offset = C.own(args, 'offset') ? args.offset : 0, limit = C.own(args, 'limit') ? args.limit : 100;
    if (!Number.isSafeInteger(offset) || offset < 0 || !Number.isSafeInteger(limit) || limit < 1 || limit > 1000) throw new Error('invalid query page');
    return {offset, limit};
  }
  function readColumn(index, columns, args, counts, readValue) {
    const column = resolve(columns, args.column), selected = scope(index, args.scope), paging = page(args);
    const header = {column:column.column, revision:column.revision, name:column.name, value_type:column.value_type, scope:selected.scenes};
    let rows;
    if (counts) {
      const values = new Map(); let unset = 0, unassigned = 0;
      for (const id of selected.obs) {
        const {present,value}=readValue(column,id);
        if (!present) unassigned++;
        else if (value === null) unset++;
        else values.set(value, (values.get(value) || 0) + 1);
      }
      rows = Array.from(values, ([value, count]) => ({value, count})).sort((a, b) =>
        column.value_type === 'text' ? C.compare(a.value, b.value) : Number(a.value) - Number(b.value));
      Object.assign(header, {total:selected.obs.length, assigned:selected.obs.length - unset - unassigned, unset, unassigned});
    } else return {...header,
      rows:selected.obs.slice(paging.offset, paging.offset + paging.limit).map(obs =>
        ({obs,...readValue(column,obs)})),
      count:selected.obs.length, ...paging,
      next_offset:paging.offset + paging.limit < selected.obs.length ? paging.offset + paging.limit : null};
    return {...header, rows:rows.slice(paging.offset, paging.offset + paging.limit), count:rows.length, ...paging,
      next_offset:paging.offset + paging.limit < rows.length ? paging.offset + paging.limit : null};
  }
  function history(materialized, records, pending, args) {
    const column = resolve(materialized.columns, args.column), paging = page(args);
    const byID = new Map(records.map(r => [r?.id, r])), unsaved = new Set(pending.map(r => r?.id)), rows = [];
    let revision = column.revision;
    while (revision !== null) {
      if(revision.startsWith('built_') && C.own(materialized.aliases,revision)) {
        rows.push({revision,parent:null,by:'DAS source',at:null,scope:null,affected:null,pending:false,source:'built'});
        break;
      }
      const record = byID.get(revision);
      if (!record) throw new Error('column history is missing revision: ' + revision);
      rows.push({revision, operation:record.operation, parent:record.parent, by:record.by, at:record.at,
        scope:record.scope, affected:Object.keys(record.changes).length, pending:unsaved.has(revision)});
      revision = record.parent === null ? null : materialized.aliases[record.parent];
    }
    return {column:column.column, revision:column.revision, name:column.name,
      rows:rows.slice(paging.offset, paging.offset + paging.limit), count:rows.length, ...paging,
      next_offset:paging.offset + paging.limit < rows.length ? paging.offset + paging.limit : null};
  }
  function histogram(rows,column,args,readValue){
    if(column.value_type!=='number')throw new Error('histogram requires a numeric column');
    const selected=scope(rows,args.scope),bins=C.own(args,'bins')?args.bins:32;
    if(!Number.isInteger(bins)||bins<1||bins>128)throw new Error('histogram bins must be in 1-128');
    if(C.own(args,'threshold')&&(!Number.isFinite(args.threshold)||Math.abs(args.threshold)>Number.MAX_SAFE_INTEGER))throw new Error('threshold must be a finite safe number');
    let min=Infinity,max=-Infinity,missing=0,above=0;
    for(const id of selected.obs){const {present,value}=readValue(column,id);if(!present||value===null){missing++;continue;}min=Math.min(min,value);max=Math.max(max,value);if(C.own(args,'threshold')&&value>=args.threshold)above++;}
    const counts=new Array(bins).fill(0),range=max-min;
    for(const id of selected.obs){const {present,value}=readValue(column,id);if(present&&value!==null)counts[range===0?0:Math.min(bins-1,Math.floor((value-min)/range*bins))]++;}
    return {column:column.column,revision:column.revision,name:column.name,scope:selected.scenes,total:selected.obs.length,missing,
      min:min===Infinity?null:min,max:max===-Infinity?null:max,counts,...(C.own(args,'threshold')?{threshold:args.threshold,above,rule:'>='}:{})};
  }
  V.query = {index, resolve, scope, select, validateSelection, selectionSummary, readColumn, history, page,
    histogram,required:(columns,predicate)=>predicates(columns,predicate).map(term=>term.column)};
})(window);
