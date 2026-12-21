"""Count full materializations, rather than relying on noisy wall-clock timings."""
from pathlib import Path
import tempfile
import unittest

import test_viewer_engine_browser as browsers
from test_viewer_engine_cell_review import settings, source_records
from test_viewer_engine_core import vectors
from test_viewer_engine_render import fixture


COUNT_MATERIALIZATIONS = r"""
const originalMaterialize = DASV.records.materialize;
let materializations = 0;
const materializedSizes = [];
DASV.records.materialize = (records, ...args) => {
  materializations++;
  materializedSizes.push(records.length);
  return originalMaterialize(records, ...args);
};
const calls = (expected, message) => check(materializations === expected,
  message + ': expected ' + expected + ', got ' + materializations);
const run = async (engine, name, args = {}, options = {}) => {
  const entry = await engine.do(name, args, options);
  check(entry.ok, name + ': ' + entry.error);
  return entry;
};
"""


@unittest.skipUnless(browsers.BROWSER, "Chromium required")
class StateCacheTests(unittest.TestCase):
    def probe(self, data, script):
        return browsers.BrowserCoreTests().probe(data, COUNT_MATERIALIZATIONS + script)

    def test_warm_queries_and_public_reads_do_not_expose_cached_state(self):
        data, records = vectors()
        data["records"] = [records[0], {**records[1], "parent": "missing"}, records[5]]
        result = self.probe(data, r"""
let getState;
const originalView = DASV.view.create;
DASV.view.create = (...args) => {getState = args[3]; return originalView(...args);};
const engine = DASV.createSession(INPUT.context, {records:INPUT.records});
calls(1, 'create must seed the cache');
const cached = getState();
check(Object.isFrozen(cached) && Object.isFrozen(cached.columns) &&
  cached.columns.every(c => Object.isFrozen(c) && Object.isFrozen(c.values)) &&
  Object.isFrozen(cached.aliases) && Object.isFrozen(cached.errors) &&
  cached.errors.every(e => Object.isFrozen(e) && Object.isFrozen(e.records)), 'Cache is mutable');
check(!Reflect.set(cached.columns[0].values, 'A_2', 'poison'), 'Cached values accepted writes');
const pin = await run(engine, 'cells.select', {scope:'all',predicate:[{column:'Score',op:'gte',value:0}]});
const before = engine.read();
const expected = structuredClone(before);
before.columns[0].name = 'poison';
before.columns[0].values[' A_1 '] = 'poison';
before.columns.splice(0, 1);
before.errors[0].records.push('poison'); before.errors[0].reason = 'poison';
before.selections[0].columns[0].revision = 'poison'; before.selections[0].scope.push('poison');
before.selections[0].predicate[0].value = 999; before.selections[0].obs.length = 0;
before.history[0].result.obs.length = 0;
check(DASV.contracts.equal(engine.read(), expected), 'read leaked cached/session state');
const snapshot = engine.snapshot(); snapshot.committed[0].changes['A_2'] = 'poison';
const inspect = engine.inspect(); inspect.errors[0].records.length = 0;
for (let i = 0; i < 5; i++) {
  engine.read({limit:1}); engine.inspect(); engine.snapshot();
  await run(engine, 'columns.read', {column:'Score',scope:'all'});
  await run(engine, 'columns.count', {column:'Score',scope:'all',selection:pin.result.selection});
  await run(engine, 'columns.history', {column:'Score'});
  await run(engine, 'columns.histogram', {column:'Score',scope:'all',bins:8});
  await run(engine, 'columns.scatter', {scene:'B',x:'Score',y:'Score',bins:8});
}
await run(engine, 'cells.forget', {selection:pin.result.selection});
await run(engine, 'view.clear');
check(getState() === cached, 'Warm queries replaced the cache');
calls(1, 'Read-only and selection/view operations materialized records');
output.textContent = JSON.stringify({materializations});
""")
        self.assertEqual(result["materializations"], 1)

    def test_all_edit_paths_invalidate_lazily_but_candidate_validation_stays_full(self):
        data, records = vectors()
        data["records"] = [records[5]]
        self.probe(data, r"""
const engine = DASV.createSession(INPUT.context, {records:INPUT.records});
const patch = {column:'manual',name:'Manual',value_type:'text',parent:null,scope:['A'],changes:{A_2:'first'}};
const edit = async (name, args) => {
  const before = materializations, total = engine.pendingCount() + INPUT.records.length;
  const entry = await run(engine, name, args);
  calls(before + 1, name + ' must still fully validate its candidate');
  check(materializedSizes.at(-1) === total + 1, 'Candidate did not include all records');
  check(engine.pendingCount() === total + 1 - INPUT.records.length, 'Wrong pending count');
  engine.read(); calls(before + 2, name + ' did not invalidate state');
  engine.read(); engine.inspect(); calls(before + 2, name + ' did not retain warm state');
  return entry;
};
await edit('cells.patch', patch);
const label = await edit('cells.label', {column:'Manual',changes:{A_2:'second'}});
check(engine.read().columns.find(c => c.name === 'Manual').revision === label.result.revision, 'Stale label tip');
await edit('thresholds.apply', {column:'Score',thresholds:{B:0.5},target:'Threshold'});
check(engine.read().columns.find(c => c.name === 'Threshold').values.B_1 === '-', 'Stale threshold values');
const pin = await run(engine, 'cells.select', {scope:['B'],predicate:'all'});
await edit('cells.label', {column:'Manual',selection:pin.result.selection,value:'selected'});
check(engine.read().columns.find(c => c.name === 'Manual').values.B_1 === 'selected', 'Selection label not cached');
let before = materializations;
const dry = await run(engine, 'cells.patch', {...patch,column:'dry',name:'Dry'}, {dryRun:true});
calls(before + 1, 'Dry-run candidate validation was skipped');
check(engine.pendingCount() === 4 && dry.result.affected === 1, 'Dry run staged an edit');
engine.read(); calls(before + 1, 'Dry run invalidated the cache');
before = materializations;
const invalid = await engine.do('cells.patch', {...patch,parent:'missing'});
check(!invalid.ok && invalid.error.includes('missing parent'), 'Invalid lineage was accepted');
calls(before + 1, 'Invalid candidate was not fully materialized');
engine.read(); calls(before + 1, 'Rejected candidate invalidated the cache');
before = materializations;
await run(engine, 'undo', {}, {dryRun:true});
engine.read(); calls(before, 'Dry undo invalidated the cache');
const clone = window.structuredClone;
window.structuredClone = () => {throw new Error('pendingCount copied records');};
try {check(engine.pendingCount() === 4, 'pendingCount incorrect');} finally {window.structuredClone = clone;}
const pending = engine.pending(); pending[0].changes.A_2 = 'poison'; pending.pop();
check(engine.pendingCount() === 4 && engine.pending()[0].changes.A_2 === 'first', 'pending leaked mutable records');
for (let count = 3; count >= 0; count--) {
  before = materializations;
  await run(engine, 'undo'); calls(before, 'Undo materialized eagerly');
  check(engine.pendingCount() === count, 'Undo did not update pendingCount');
  engine.read(); calls(before + 1, 'Undo failed to invalidate');
  engine.read(); calls(before + 1, 'Undo cache was not reused');
}
check(engine.read().columns.length === 1, 'Undo left stale columns');
before = materializations;
check(!(await engine.do('undo')).ok, 'Empty undo succeeded');
engine.read(); calls(before, 'Failed undo invalidated cache');
output.textContent = JSON.stringify({passed:true});
""")

    def test_import_invalidation_duplicates_dry_runs_and_quarantine(self):
        data, records = vectors()
        data["records"] = records[:2]
        self.probe(data, r"""
const engine = DASV.createSession(INPUT.context);
const envelopes = await Promise.all(INPUT.records.map(r => DASV.records.encode(r, INPUT.context)));
let before = materializations;
await run(engine, 'records.import', {records:envelopes}, {dryRun:true});
calls(before + 1, 'Import dry run must validate combined lineage');
engine.read(); calls(before + 1, 'Import dry run invalidated cache');
check(engine.pendingCount() === 0, 'Dry import staged records');
before = materializations;
const imported = await run(engine, 'records.import', {records:envelopes.slice().reverse()}, {operation:'import'});
calls(before + 1, 'Import must materialize combined candidates');
check(imported.result.staged === 2 && engine.pendingCount() === 2, 'Import did not stage lineage');
const read = engine.read(); calls(before + 2, 'Import did not invalidate');
check(read.columns[0].revision === 'r1' && read.columns[0].values.A_2 === 'IMMUNE', 'Imported lineage stale');
check(engine.pending()[0].id === 'r0', 'Reversed import lost parent-first undo order');
before = materializations;
await run(engine, 'records.import', {records:envelopes.slice().reverse()}, {operation:'import'});
calls(before, 'Duplicate operation reran import validation');
const duplicate = await run(engine, 'records.import', {records:envelopes});
check(duplicate.result.staged === 0 && duplicate.result.duplicates === 2, 'Record duplicates were staged');
engine.read(); calls(before + 1, 'Duplicate-only import invalidated cache');
before = materializations;
const bad = {...INPUT.records[1],id:'orphan',parent:'missing',operation:'orphan'};
const rejected = await run(engine, 'records.import', {records:[await DASV.records.encode(bad, INPUT.context),'broken']});
check(rejected.result.staged === 0 && rejected.result.errors.length === 2, 'Quarantine/import errors changed');
engine.read(); calls(before + 1, 'Rejected import invalidated cache');
before = materializations;
await run(engine, 'undo'); engine.read(); calls(before + 1, 'Imported child undo did not invalidate');
check(engine.read().columns[0].revision === 'r0', 'Undo retained imported child');
output.textContent = JSON.stringify({passed:true});
""")

    def test_store_load_replacements_and_failures(self):
        data, records = vectors()
        data["records"] = records[:2]
        self.probe(data, r"""
let disk = {records:[],errors:[],pending:[]}, fail = false;
const engine = DASV.createSession(INPUT.context, {records:[INPUT.records[0]],readStore:async () => {
  if (fail) throw new Error('offline'); return structuredClone(disk);
}});
engine.read(); let before = materializations;
await run(engine, 'store.load', {}, {dryRun:true}); engine.read(); calls(before, 'Dry load invalidated');
fail = true;
check(!(await engine.do('store.load')).ok, 'Failed load succeeded');
engine.read(); calls(before, 'Failed load invalidated'); fail = false;
disk.records = INPUT.records;
await run(engine, 'store.load'); calls(before + 1, 'Load did not rebuild replaced state');
engine.read(); calls(before + 1, 'Load result cache was not retained');
check(engine.read().columns[0].revision === 'r1' && engine.pendingCount() === 0, 'Loaded tip stale');
before = materializations;
await run(engine, 'store.load'); engine.read(); calls(before + 1, 'Repeated replacement did not invalidate');
disk = {records:[],errors:[{error:'disk warning'}],pending:['unfinished.json']};
before = materializations;
const lost = await run(engine, 'store.load'); engine.read(); calls(before + 1, 'Lost-record retention did not invalidate');
check(engine.pendingCount() === 2 && engine.read().columns[0].revision === 'r1', 'Load lost local work');
check(lost.result.incomplete[0] === 'unfinished.json' && engine.read().errors.length === 2, 'Load errors changed');
const history = await run(engine, 'columns.history', {column:'Celltype'});
check(history.result.rows.every(r => r.pending), 'Load did not move missing durable records to pending');
disk = {records:INPUT.records,errors:[],pending:[]}; before = materializations;
await run(engine, 'store.load'); engine.read(); calls(before + 1, 'Disk acknowledgement did not invalidate');
check(engine.pendingCount() === 0 && engine.read().errors.length === 0, 'Acknowledged work remains pending');
const snapshot = engine.snapshot(); before = materializations;
const restored = DASV.createSession(INPUT.context, {snapshot});
calls(before + 1, 'Restore did not seed its own cache');
restored.read(); restored.inspect(); calls(before + 1, 'Restored cache not reused');
check(restored.read().columns[0].revision === 'r1', 'Restored tip stale');
output.textContent = JSON.stringify({passed:true});
""")

    def test_failed_save_retains_pending_and_cache_until_written_receipt(self):
        data, _ = vectors()
        self.probe(data, r"""
let mode = 'throw', writes = 0;
const engine = DASV.createSession(INPUT.context, {publish:async records => {
  writes++;
  if (mode === 'throw') throw new Error('offline');
  if (mode === 'wrong_ids') return {status:'written',ids:[]};
  records[0].changes.A_2 = 'publisher mutation';
  return {status:mode,ids:records.map(r => r.id)};
}});
await run(engine, 'cells.label', {column:'Manual',changes:{A_2:'kept'},value_type:'text'});
engine.read();
const pending = engine.pending();
let before = materializations;
await run(engine, 'store.save', {}, {dryRun:true}); engine.read();
calls(before, 'Dry save invalidated'); check(writes === 0, 'Dry save called publisher');
for (mode of ['throw','wrong_ids','unacknowledged']) {
  const entry = await engine.do('store.save', {}, {operation:'save'});
  check(!entry.ok, 'Invalid writer acknowledgement accepted');
  check(DASV.contracts.equal(engine.pending(), pending), 'Failed save lost or changed pending records');
  check(engine.pendingCount() === 1 && engine.read().columns[0].values.A_2 === 'kept', 'Failed save lost cached work');
  calls(before, 'Failed save invalidated state');
}
mode = 'publication_requested';
await run(engine, 'store.save', {}, {operation:'request'}); engine.read();
calls(before, 'Publication request invalidated state');
check(engine.pendingCount() === 1, 'Publication request claimed durable save');
check(!(await engine.do('undo')).ok, 'Publication guard bypassed');
engine.read(); calls(before, 'Refused undo invalidated state');
mode = 'written';
await run(engine, 'store.save', {}, {operation:'save'});
calls(before, 'Written save rebuilt state eagerly');
check(engine.pendingCount() === 0 && engine.snapshot().committed.length === 1, 'Written save did not commit');
engine.read(); calls(before + 1, 'Written save did not invalidate');
check(engine.read().columns[0].values.A_2 === 'kept', 'Publisher mutated committed/cache data');
const history = await run(engine, 'columns.history', {column:'Manual'});
check(history.result.rows[0].pending === false, 'Saved provenance stale');
before = materializations;
const count = writes;
await run(engine, 'store.save', {}, {operation:'save'});
await run(engine, 'store.save'); engine.read();
calls(before, 'Duplicate/empty save invalidated'); check(writes === count, 'Duplicate/empty save wrote again');
output.textContent = JSON.stringify({passed:true});
""")

    def test_operation_index_matches_retry_dry_run_and_restore_history_order(self):
        data, _ = vectors()
        self.probe(data, r"""
const engine = DASV.createSession(INPUT.context);
const args = {column:'manual',name:'Manual',value_type:'text',parent:null,scope:['A'],changes:{A_2:'value'}};
await run(engine, 'cells.patch', args, {operation:'edit',dryRun:true});
check(!(await engine.do('cells.patch', {...args,parent:'missing'}, {operation:'edit'})).ok, 'Bad candidate accepted');
const first = await run(engine, 'cells.patch', args, {operation:'edit'});
engine.read(); let before = materializations;
const retries = await Promise.all(Array.from({length:4}, () => engine.do('cells.patch', args, {operation:'edit'})));
check(retries.every(e => e.ok && e.duplicate && e.n === first.n), 'Retry lost original outcome');
check(engine.pendingCount() === 1, 'Retries staged records');
const conflict = await engine.do('cells.patch', {...args,changes:{A_2:'different'}}, {operation:'edit'});
check(!conflict.ok && conflict.error.includes('reused'), 'Conflicting operation ID accepted');
calls(before, 'Retries/conflict reran candidate validation');
await run(engine, 'cells.patch', args, {operation:'edit',dryRun:true});
engine.read(); calls(before + 1, 'Dry run after success should still fully validate');
const snapshot = engine.snapshot();
check(snapshot.history.filter(e => e.duplicate).every(e => e.duplicate_of === first.n), 'Retry history changed');
// Restore must use the first eligible entry in array order, just as history.find did.
snapshot.history.push({...structuredClone(first),n:snapshot.next++,result:{unexpected:true}});
const restored = DASV.createSession(INPUT.context, {snapshot});
before = materializations;
const duplicate = await run(restored, 'cells.patch', args, {operation:'edit'});
check(duplicate.duplicate && DASV.contracts.equal(duplicate.result, first.result), 'Restore did not preserve first outcome');
check(restored.pendingCount() === 1 && restored.read().columns[0].values.A_2 === 'value', 'Restore duplicated edit');
calls(before, 'Restored retry materialized');
output.textContent = JSON.stringify({passed:true});
""")

    def test_warm_review_preview_does_not_materialize_and_staging_invalidates(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle, _ = fixture(Path(tmp))
            index = bundle["index"]
            index["scenes"]["A"]["channels"]["Nuclear"] = index["scenes"]["A"]["channels"]["Red"]
            data = {"index": index, "records": source_records(index["context"]),
                    "settings": settings(), "base": Path(bundle["out"]).as_uri() + "/"}
            result = self.probe(data, r"""
const index = INPUT.index;
const engine = DASV.createSession(index.context, {records:INPUT.records,columns:index.columns || [],
  scenes:index.scenes,columnRoot:INPUT.base});
calls(1, 'Review creation must seed state');
await run(engine, 'review.start', {settings:INPUT.settings});
calls(3, 'Review start must fully validate both output candidates');
check(engine.pendingCount() === 2, 'Review start did not stage outputs');
const batch = await run(engine, 'review.next', {count:1,capture:false});
calls(4, 'Review output staging did not invalidate');
const presentation = batch.result.cases[0]; check(presentation.ready, presentation.missing_evidence);
const warm = materializations;
for (let i = 0; i < 12; i++) {
  const preview = await run(engine, 'review.preview', {presentation_id:presentation.presentation_id,
    choice:i % 2 ? 'no_call' : presentation.candidates[0]});
  check(preview.result.ready && preview.result.presentation_id === presentation.presentation_id, 'Warm preview changed presentation');
  engine.read(); engine.inspect();
}
calls(warm, 'Warm review.preview performed full materialization');
await run(engine, 'review.preview', {presentation_id:presentation.presentation_id,
  base_layers:{nuclear:false,target:true,neighbors:true}});
calls(warm, 'Preview layer rerender materialized records');
await run(engine, 'review.submit', {decisions:[{presentation_id:presentation.presentation_id,choice:'no_call'}]});
calls(warm + 1, 'Review submit must fully validate candidate');
check(engine.pendingCount() === 3, 'Review submit did not stage edit');
engine.read(); calls(warm + 2, 'Review submit did not invalidate state');
const previous = await run(engine, 'review.previous', {capture:false});
await run(engine, 'review.preview', {presentation_id:previous.result.cases[0].presentation_id,choice:'no_call'});
calls(warm + 2, 'Previous/preview invalidated unchanged records');
await run(engine, 'cells.label', {column:'Source 0',changes:{A_1:'changed'}});
const refused = await engine.do('review.preview', {presentation_id:previous.result.cases[0].presentation_id});
check(!refused.ok && refused.error.includes('inputs changed'), 'Source-revision guard bypassed by cache');
calls(warm + 4, 'Source edit must validate candidate and invalidate preview state');
output.textContent = JSON.stringify({warm_preview_materializations:materializations - warm - 4});
""")
            self.assertEqual(result["warm_preview_materializations"], 0)


if __name__ == "__main__":
    unittest.main()
