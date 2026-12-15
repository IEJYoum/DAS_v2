import html
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import unittest
from unittest import mock

import numpy as np

from viewer.geometry import encode_mask
from viewer.pilot import execute, find_browser
from viewer.records import encode_record, load_store, materialize, semantic_key, write_record
from test_viewer_engine_core import vectors

try:
    BROWSER = find_browser()
except ValueError:
    BROWSER = None
ENGINE = Path(__file__).resolve().parents[1] / "viewer/engine"


@unittest.skipUnless(BROWSER, "Chromium is required for JS core parity tests")
class BrowserCoreTests(unittest.TestCase):
    def probe(self, data, script):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sources = "".join('<script src="' + (ENGINE / name).as_uri() + '"></script>'
                              for name in ("contracts.js", "records.js", "geometry.js", "query.js", "commands.js"))
            payload = json.dumps(data, ensure_ascii=False, allow_nan=False)
            input_script = "const INPUT = JSON.parse(" + json.dumps(payload, ensure_ascii=False).replace("</", "<\\/") + ");\n"
            (root / "probe.js").write_text(input_script + """
(async function() {
 const output = document.createElement('pre'); output.id = 'RESULT'; document.body.appendChild(output);
 const check = (ok, message) => {if (!ok) throw new Error(message);};
 try {
""" + script + """
 } catch (err) {output.textContent = JSON.stringify({error:String(err), stack:err.stack});}
})();
""", encoding="utf-8")
            (root / "index.html").write_text('<!doctype html><meta charset="utf-8"><body>' + sources + '<script src="probe.js"></script>', encoding="utf-8")
            result = subprocess.run([BROWSER, "--headless", "--disable-gpu", "--no-first-run",
                                     "--user-data-dir=" + str(root / "profile"),
                                     "--dump-dom", "--virtual-time-budget=10000", (root / "index.html").as_uri()],
                                    capture_output=True, encoding="utf-8", errors="replace", timeout=45,
                                    creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
            match = re.search(r'<pre id="RESULT">(.*?)</pre>', result.stdout, re.S)
            self.assertIsNotNone(match, result.stderr[-1000:] + result.stdout[-1000:])
            report = json.loads(html.unescape(match.group(1)))
            self.assertNotIn("error", report, report)
            return report

    def test_python_javascript_records_geometry_and_errors_agree(self):
        fixture, records = vectors()
        geometries = [encode_mask(np.asarray(mask, dtype=np.uint32)) for mask in fixture["masks"]]
        data = {"context": fixture["context"], "records": records, "geometries": geometries,
                "envelopes": [encode_record(r, fixture["context"]) for r in records]}
        result = self.probe(data, """
 const materialized = DASV.records.materialize(INPUT.records, INPUT.context);
 check(JSON.stringify(materialized) === JSON.stringify(DASV.records.materialize(INPUT.records.slice().reverse(), INPUT.context)), 'Record arrival order changed results');
 for (const envelope of INPUT.envelopes) await DASV.records.decode(envelope, INPUT.context);
 const engine = DASV.createSession(INPUT.context, {records:INPUT.records});
 const lineage = await engine.do('columns.history',{column:'Celltype'},{operation:'lineage'});
 check(lineage.ok && DASV.contracts.equal(lineage.result.rows.map(r=>r.revision),['r3','r1','r0']), 'History did not normalize a semantic parent alias');
 let corrupt = JSON.parse(INPUT.envelopes[0]); corrupt.payload += ' ';
 let failed = false; try {await DASV.records.decode(JSON.stringify(corrupt), INPUT.context);} catch(e) {failed = true;}
 check(failed, 'Corrupt envelope accepted');
 const masks = [];
 for (const geometry of INPUT.geometries) masks.push(Array.from((await DASV.geometry.decode(geometry)).mask));
 const invalid = [{version:2}, {scope:[]}, {changes:{A_1:'trimmed'}}, {changes:{A_2:1}}, {extra:1}];
 for (const change of invalid) {
   failed = false; try {DASV.contracts.record({...INPUT.records[0], ...change}, INPUT.context);} catch(e) {failed = true;}
   check(failed, 'Invalid record accepted: ' + JSON.stringify(change));
 }
 const reordered = structuredClone(INPUT.records[0]); reordered.changes = Object.fromEntries(Object.entries(reordered.changes).reverse());
 DASV.records.materialize([INPUT.records[0], reordered], INPUT.context);
 output.textContent = JSON.stringify({materialized, masks, keys: INPUT.records.map(r => DASV.records.semanticKey(r, r.parent))});
""")
        self.assertEqual(result["materialized"], materialize(records, fixture["context"]))
        self.assertEqual(result["masks"], [np.asarray(mask).ravel().tolist() for mask in fixture["masks"]])
        self.assertEqual(result["keys"], [semantic_key(r, r["parent"]) for r in records])

    def test_command_queue_dry_run_restore_and_failed_operations(self):
        fixture, _ = vectors()
        result = self.probe({"context": fixture["context"]}, """
 let saves = 0;
 const engine = DASV.createSession(INPUT.context, {publish:async records => {saves++; return {status:'written',ids:records.map(r=>r.id)};}});
 const args = {column:'celltype', name:'Celltype', value_type:'text', parent:null, scope:['A'], changes:{' A_1 ':'EPI'}};
 const dry = await engine.do('cells.patch', args, {operation:'dry',dryRun:true});
 check(dry.ok && dry.result.affected === 1 && engine.pending().length === 0, 'Dry-run mutated state');
 const invalid = await engine.do('cells.patch', {...args, misspelled:true}, {operation:'bad'});
 check(!invalid.ok && engine.pending().length === 0, 'Unknown argument accepted');
 const typo = await engine.do('cells.patch', args, {operation:'typo',dryrun:true});
 check(!typo.ok && engine.pending().length === 0, 'Misspelled dryRun option performed an edit');
 const results = await Promise.all([
   engine.do('cells.patch', args, {operation:'label'}),
   engine.do('store.save', {}, {operation:'save'})
 ]);
 check(results.every(r => r.ok) && results[0].n !== results[1].n, 'Command queue/sequences failed');
 check(saves === 1 && engine.pending().length === 0, 'Save raced ahead of label');
 await engine.do('store.save', {}, {operation:'save'});
 check(saves === 1, 'Duplicate external action repeated');
 const restored = DASV.createSession(INPUT.context, {snapshot:engine.snapshot(),publish:async () => {throw new Error('Restore replayed save');}});
 check(restored.read().columns[0].values[' A_1 '] === 'EPI', 'Restore lost exact identity');
 const undo = await restored.do('undo', {}, {operation:'undo'});
 check(!undo.ok, 'Undo removed a durable record');
 const fail = await restored.do('unknown', {}, {operation:'unknown'});
 check(!fail.ok && restored.read().history_count === engine.read().history_count + 2, 'Failure not recorded');
 const unchanged = await restored.do('cells.patch', {...args,changes:{A_2:'OTHER'}}, {operation:'label'});
 check(!unchanged.ok, 'Reused operation mutated a different selection');
 const malformed = await restored.do('undo', {}, {operation:'invalid/id'});
 check(!malformed.ok, 'Unsafe operation ID accepted');
 DASV.createSession(INPUT.context, {snapshot:restored.snapshot()});
 const wrongReceipt = DASV.createSession(INPUT.context, {publish:async () => ({status:'written',ids:[]})});
 await wrongReceipt.do('cells.patch', args, {operation:'label2'});
 check(!(await wrongReceipt.do('store.save', {}, {operation:'save2'})).ok && wrongReceipt.pending().length === 1, 'Incomplete receipt lost pending edit');
 output.textContent = JSON.stringify({passed:true,saves,read:restored.read()});
""")
        self.assertTrue(result["passed"])
        self.assertEqual(result["saves"], 1)

    def test_record_quarantine_scope_and_publication_order_match_python(self):
        fixture, records = vectors()
        early = {**records[0], "id":"zzz", "operation":"early", "column":"zzz", "name":"roi", "at":"2026-12-14T00:00:00.123Z"}
        late = {**early, "id":"aaa", "operation":"late", "column":"aaa", "at":"2026-12-15T00:00:00Z"}
        extension = {**early, "id":"extension", "parent":"zzz", "operation":"extension", "at":"2026-12-16T00:00:00Z"}
        orphan = {**records[0], "parent":"missing"}
        bad = {**records[2], "changes":{"A_2":123}}
        operation_conflict = [{**records[0], "operation":"same"}, {**records[5], "operation":"same"}, records[1]]
        external = {**records[0], "scope":["__proto__"], "changes":{"remote_1":"outside"}}
        cases = [[records[5], orphan, records[1]], [None, records[5]],
                 [records[5], bad, records[3]], [late, early, extension], operation_conflict, [external]]
        subset = {**fixture["context"], "cell_index_rev":"subset", "scenes":{"A":[" A_1 "]}}
        contexts = [fixture["context"]] * len(cases) + [subset]
        cases.append(records)
        result = self.probe({"cases":cases, "contexts":contexts}, """
 const results = INPUT.cases.map((records, i) => {
   const context = INPUT.contexts[i];
   const result = DASV.records.materialize(records, context);
   check(DASV.contracts.equal(result, DASV.records.materialize(records.slice().reverse(), context)), 'Reversed damaged records changed result');
   let failed = false; try {DASV.records.materialize(records, context, {strict:true});} catch(e) {failed = true;}
   check(failed === (result.errors.length > 0), 'Strict mismatch');
   return result;
 });
 output.textContent = JSON.stringify({results});
""")
        self.assertEqual(result["results"], [materialize(case, context) for case, context in zip(cases, contexts)])

    def test_high_level_labels_continue_tips_and_keep_errors_visible(self):
        fixture, records = vectors()
        result = self.probe({"context":fixture["context"], "records":[records[1]]}, """
 const engine = DASV.createSession(INPUT.context, {records:INPUT.records,
   publish:async records => ({status:'publication_requested',ids:records.map(r=>r.id)})});
 check(engine.read().errors.length === 1 && engine.inspect().errors.length === 1, 'Orphan error hidden');
 const invalid = await engine.do('cells.label', {column:'roi',changes:{' A_1 ':'yes'}}, {operation:'missing-type'});
 check(!invalid.ok && engine.pending().length === 0, 'Untyped new column accepted');
 const dry = await engine.do('cells.label', {column:'roi',obs:[' A_1 '],value:'yes',value_type:'text'}, {operation:'dry',dryRun:true});
 check(dry.ok && engine.pending().length === 0, 'High-level dry run failed');
 const first = await engine.do('cells.label', {column:'roi',obs:[' A_1 ','A_2'],value:'yes',value_type:'text'}, {operation:'first'});
 const second = await engine.do('cells.label', {column:'roi',changes:{' A_1 ':null}}, {operation:'second'});
 check(first.ok && second.ok && second.result.parent === first.result.revision && second.result.column === first.result.column, 'Sequential high-level label forked');
 const invalidScope = await engine.do('cells.label', {column:'roi',obs:['no-cell'],value:'yes'}, {operation:'invalid-scope'});
 check(!invalidScope.ok, 'High-level scope broadened');
 const page = engine.read({offset:1,limit:1}).columns[0];
 check(page.count === 2 && page.limit === 1 && page.next_offset === null, 'Read page metadata incorrect');
 const snapshot = engine.snapshot();
 const subset = {...INPUT.context,cell_index_rev:'new-bundle',scenes:{A:[' A_1 ']}};
 const restored = DASV.createSession(subset, {snapshot});
 check(restored.read().columns[0].out_of_scope === 1, 'Scope change lost external cell count');
 const save = await engine.do('store.save', {}, {operation:'save'});
 check(save.ok, 'Orphan blocked healthy save');
 check(!(await engine.do('undo', {}, {operation:'undo-requested'})).ok, 'Undo discarded an already requested publication');
 const patch = {column:first.result.column,name:'roi',value_type:'text',parent:first.result.revision,scope:['A'],changes:{A_2:'fork'}};
 check((await engine.do('cells.patch',patch,{operation:'fork'})).ok, 'Deliberate fork failed');
 const ambiguous = await engine.do('cells.label',{column:first.result.column,changes:{A_2:'new'}},{operation:'ambiguous'});
 check(!ambiguous.ok, 'Ambiguous stable ID silently chose a branch');
 const dirty = DASV.createSession(INPUT.context, {snapshot:{contract:'dasv.session',version:2,
   dataset:INPUT.context.dataset,cell_index_rev:INPUT.context.cell_index_rev,committed:[],pending:INPUT.records,history:[],next:0,selections:[]},
   publish:async records => ({status:'written',ids:records.map(r=>r.id)})});
 check((await dirty.do('cells.label',{column:'Healthy',value_type:'text',obs:['A_2'],value:'ok'},{operation:'healthy'})).ok, 'Quarantined pending blocked healthy edit');
 check((await dirty.do('store.save',{}, {operation:'save-healthy'})).ok && dirty.pending().length === 1, 'Save dropped quarantined pending');
 check(dirty.snapshot().committed.length === 1 && dirty.read().errors.length === 1, 'Save committed quarantined pending');
 output.textContent = JSON.stringify({passed:true});
""")
        self.assertTrue(result["passed"])

    def test_pilot_uses_bundle_and_reports_bad_files_without_blocking_healthy_columns(self):
        fixture, records = vectors()
        request = {"contract":"dasv.pilot", "version":1, "commands":[]}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bundle = self.bundle(root, fixture["context"])
            store = root / "store"
            write_record(store, records[5], fixture["context"])
            write_record(store, records[1], fixture["context"])
            (store / "r0").mkdir()
            (store / "r0/record.json").write_text("corrupt", encoding="utf-8")
            result = execute(request, store, bundle=bundle, browser=BROWSER)
            self.assertTrue(result["ok"], result)
            self.assertTrue(result["degraded"])
            self.assertEqual(result["error_count"], 2)
            self.assertEqual(len(result["read"]["errors"]), 2)
            self.assertEqual([c["column"] for c in result["saved_state"]["columns"]], [records[5]["column"]])
            with self.assertRaises(ValueError):
                execute(request, store, bundle=bundle, strict=True, browser=BROWSER)
            with self.assertRaisesRegex(ValueError, "pilot request"):
                execute({**request,"records":[records[0]]}, store, bundle=bundle, browser=BROWSER)

    def test_headless_pilot_saves_reopens_and_retries_without_permission(self):
        fixture, _ = vectors()
        request = {"contract": "dasv.pilot", "version": 1, "commands": [
            {"name": "cells.label", "operation": "label", "args": {"column": "Celltype", "value_type": "text", "changes": {" A_1 ": "EPI"}}},
            {"name": "store.save", "operation": "save", "args": {}}
        ]}
        with tempfile.TemporaryDirectory() as tmp:
            store, session = Path(tmp) / "store", Path(tmp) / "session.json"
            bundle = self.bundle(Path(tmp), fixture["context"])
            first = execute(request, store, bundle=bundle, session_path=session, browser=BROWSER)
            self.assertTrue(first["ok"], first)
            self.assertFalse(first["snapshot"]["pending"])
            self.assertEqual(first["commands"][-1]["result"]["status"], "written")
            self.assertEqual(first["read"]["pending"], 0)
            self.assertEqual(len(load_store(store, fixture["context"])["records"]), 1)
            retry = execute(request, store, bundle=bundle, session_path=session, browser=BROWSER)
            self.assertTrue(retry["ok"], retry)
            self.assertFalse(retry["receipts"])
            self.assertEqual(len(retry["snapshot"]["committed"]), 1)
            self.assertEqual(len(load_store(store, fixture["context"])["records"]), 1)
            reopened = execute({**request, "commands": []}, store, bundle=bundle, browser=BROWSER)
            self.assertTrue(reopened["ok"])
            self.assertEqual(reopened["saved_state"]["columns"][0]["values"], {" A_1 ": "EPI"})

    def test_failed_headless_publication_keeps_pending_edits_for_retry(self):
        request = json.loads((Path(__file__).parent / "fixtures/viewer_engine_request.json").read_text(encoding="utf-8"))
        bundle = Path(__file__).parent / "fixtures/viewer_engine_bundle"
        with tempfile.TemporaryDirectory() as tmp:
            store, session = Path(tmp) / "store", Path(tmp) / "session.json"
            with mock.patch("viewer.pilot.write_record", side_effect=OSError("offline")):
                failed = execute(request, store, bundle=bundle, session_path=session, browser=BROWSER)
            self.assertFalse(failed["ok"])
            self.assertFalse(failed["commands"][-1]["ok"])
            self.assertEqual(failed["commands"][-1]["result"]["status"], "partial_failure")
            self.assertEqual(len(failed["snapshot"]["pending"]), 1)
            self.assertFalse(store.exists())
            recovered = execute(request, store, bundle=bundle, session_path=session, browser=BROWSER)
            self.assertTrue(recovered["ok"], recovered)
            self.assertFalse(recovered["snapshot"]["pending"])
            context = json.loads((bundle / "index.json").read_text())["context"]
            self.assertEqual(len(load_store(store, context)["records"]), 1)

    def test_pilot_restores_against_new_scope_and_missing_disk_records_are_not_committed(self):
        fixture, _ = vectors()
        request = {"contract":"dasv.pilot", "version":1, "commands":[
            {"name":"cells.label", "operation":"label", "args":{"column":"Review", "value_type":"text", "changes":{" A_1 ":"yes", "B_1":"yes"}}},
            {"name":"store.save", "operation":"save", "args":{}}]}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bundle = self.bundle(root, fixture["context"])
            store, session = root / "store", root / "session.json"
            first = execute(request, store, bundle=bundle, session_path=session, browser=BROWSER)
            self.assertTrue(first["ok"], first)
            index = json.loads((bundle / "index.json").read_text())
            index["context"] = {**fixture["context"], "cell_index_rev":"new-scope", "scenes":{"A":[" A_1 "]}}
            index["scenes"] = {"A":{}}
            (bundle / "index.json").write_text(json.dumps(index), encoding="utf-8")
            restored = execute({**request,"commands":[]}, store, bundle=bundle, session_path=session, browser=BROWSER)
            self.assertTrue(restored["ok"], restored)
            self.assertEqual(restored["read"]["columns"][0]["out_of_scope"], 1)
            empty_store = root / "empty-store"
            missing = execute({**request,"commands":[]}, empty_store, bundle=bundle, session_path=session, browser=BROWSER)
            self.assertTrue(missing["ok"], missing)
            self.assertTrue(missing["degraded"])
            self.assertFalse(missing["snapshot"]["committed"])
            self.assertEqual(len(missing["snapshot"]["pending"]), 1)
            self.assertFalse(empty_store.exists())

    def bundle(self, root, context):
        bundle = root / "bundle"
        bundle.mkdir()
        (bundle / "index.json").write_text(json.dumps({"contract":"dasv.bundle", "version":1,
            "context":context, "scenes":{scene:{} for scene in context["scenes"]}, "capabilities":{}}), encoding="utf-8")
        return bundle


if __name__ == "__main__":
    unittest.main()
