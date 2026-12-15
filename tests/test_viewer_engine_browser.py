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
from viewer.records import encode_record, load_store, materialize, semantic_key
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
                              for name in ("contracts.js", "records.js", "geometry.js", "commands.js"))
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
                                     "--allow-file-access-from-files", "--user-data-dir=" + str(root / "profile"),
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
 const dry = await engine.do('cells.label', args, {operation:'dry',dryRun:true});
 check(dry.ok && dry.result.affected === 1 && engine.pending().length === 0, 'Dry-run mutated state');
 const invalid = await engine.do('cells.label', {...args, misspelled:true}, {operation:'bad'});
 check(!invalid.ok && engine.pending().length === 0, 'Unknown argument accepted');
 const typo = await engine.do('cells.label', args, {operation:'typo',dryrun:true});
 check(!typo.ok && engine.pending().length === 0, 'Misspelled dryRun option performed an edit');
 const results = await Promise.all([
   engine.do('cells.label', args, {operation:'label'}),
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
 const unchanged = await restored.do('cells.label', {...args,changes:{A_2:'OTHER'}}, {operation:'label'});
 check(!unchanged.ok, 'Reused operation mutated a different selection');
 const malformed = await restored.do('undo', {}, {operation:'invalid/id'});
 check(!malformed.ok, 'Unsafe operation ID accepted');
 DASV.createSession(INPUT.context, {snapshot:restored.snapshot()});
 const wrongReceipt = DASV.createSession(INPUT.context, {publish:async () => ({status:'written',ids:[]})});
 await wrongReceipt.do('cells.label', args, {operation:'label2'});
 check(!(await wrongReceipt.do('store.save', {}, {operation:'save2'})).ok && wrongReceipt.pending().length === 1, 'Incomplete receipt lost pending edit');
 output.textContent = JSON.stringify({passed:true,saves,read:restored.read()});
""")
        self.assertTrue(result["passed"])
        self.assertEqual(result["saves"], 1)

    def test_headless_pilot_saves_reopens_and_retries_without_permission(self):
        fixture, _ = vectors()
        request = {"contract": "dasv.pilot", "version": 1, "context": fixture["context"], "records": [], "commands": [
            {"name": "cells.label", "operation": "label", "args": {"column": "celltype", "name": "Celltype", "value_type": "text", "parent": None, "scope": ["A"], "changes": {" A_1 ": "EPI"}}},
            {"name": "store.save", "operation": "save", "args": {}}
        ]}
        with tempfile.TemporaryDirectory() as tmp:
            store, session = Path(tmp) / "store", Path(tmp) / "session.json"
            first = execute(request, store, session_path=session, browser=BROWSER)
            self.assertTrue(first["ok"], first)
            self.assertFalse(first["snapshot"]["pending"])
            self.assertEqual(first["commands"][-1]["result"]["status"], "written")
            self.assertEqual(first["read"]["pending"], 0)
            self.assertEqual(len(load_store(store, fixture["context"])["records"]), 1)
            retry = execute(request, store, session_path=session, browser=BROWSER)
            self.assertTrue(retry["ok"], retry)
            self.assertFalse(retry["receipts"])
            self.assertEqual(len(retry["snapshot"]["committed"]), 1)
            self.assertEqual(len(load_store(store, fixture["context"])["records"]), 1)
            reopened = execute({**request, "commands": []}, store, browser=BROWSER)
            self.assertTrue(reopened["ok"])
            self.assertEqual(reopened["saved_state"]["columns"][0]["values"], {" A_1 ": "EPI"})

    def test_failed_headless_publication_keeps_pending_edits_for_retry(self):
        request = json.loads((Path(__file__).parent / "fixtures/viewer_engine_request.json").read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as tmp:
            store, session = Path(tmp) / "store", Path(tmp) / "session.json"
            with mock.patch("viewer.pilot.write_record", side_effect=OSError("offline")):
                failed = execute(request, store, session_path=session, browser=BROWSER)
            self.assertFalse(failed["ok"])
            self.assertFalse(failed["commands"][-1]["ok"])
            self.assertEqual(failed["commands"][-1]["result"]["status"], "partial_failure")
            self.assertEqual(len(failed["snapshot"]["pending"]), 1)
            self.assertFalse(store.exists())
            recovered = execute(request, store, session_path=session, browser=BROWSER)
            self.assertTrue(recovered["ok"], recovered)
            self.assertFalse(recovered["snapshot"]["pending"])
            self.assertEqual(len(load_store(store, request["context"])["records"]), 1)


if __name__ == "__main__":
    unittest.main()
