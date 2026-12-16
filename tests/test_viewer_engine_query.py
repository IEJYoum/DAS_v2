import json
from pathlib import Path
import tempfile
import unittest

import test_viewer_engine_browser as browser_tests
from viewer.pilot import execute
from viewer.records import load_store, make_record, write_record


def fixture():
    data = json.loads((Path(__file__).parent / "fixtures/viewer_engine_query.json").read_text(encoding="utf-8"))
    records = []
    for column in data["columns"]:
        record = make_record(data["context"], **column, scope=["A", "B"],
                             operation="base-" + column["column"], record_id="base-" + column["column"], by="fixture")
        record["at"] = "2026-12-15T00:00:00Z"
        records.append(record)
    return {"context": data["context"], "records": records}


@unittest.skipUnless(browser_tests.BROWSER, "Chromium is required for query tests")
class QueryTests(unittest.TestCase):
    probe = browser_tests.BrowserCoreTests.probe
    bundle = browser_tests.BrowserCoreTests.bundle

    def test_count_and_read_intersect_selection_and_predicate_without_new_pins(self):
        result=self.probe(fixture(),"""
 const engine=DASV.createSession(INPUT.context,{records:INPUT.records});
 let r=await engine.do('cells.select',{scope:'all',predicate:[{column:'class',op:'eq',value:'EPI'}]},{operation:'epi'});check(r.ok,r.error);
 r=await engine.do('columns.count',{column:'class',scope:'all',selection:'epi',predicate:[{column:'Signal',op:'gt',value:1}]},{operation:'count'});check(r.ok,r.error);
 check(r.result.total===2&&r.result.rows[0].value==='EPI'&&r.result.rows[0].count===2,'Count did not intersect both filters');
 r=await engine.do('columns.read',{column:'Signal',scope:['A'],selection:'epi',limit:1},{operation:'read'});check(r.ok&&r.result.count===2&&r.result.next_offset===1,'Filtered read lost scope/pagination');
 r=await engine.do('columns.count',{column:'class',scope:'all',predicate:[{column:'class',op:'eq',value:'absent'}]},{operation:'empty'});check(r.ok&&r.result.total===0&&r.result.rows.length===0,'Empty filter broadened');
 check(engine.snapshot().selections.length===1,'Queries accumulated pins');
 r=await engine.do('columns.count',{column:'class',scope:'all',selection:'unknown'},{operation:'bad'});check(!r.ok,'Unknown selection accepted');
 await engine.do('cells.patch',{column:'class',name:'predicted_class',value_type:'text',parent:'base-class',scope:['A'],changes:{A_1:'changed'}},{operation:'change'});
 r=await engine.do('columns.count',{column:'class',scope:'all',selection:'epi'},{operation:'stale'});check(!r.ok,'Stale selection silently used');
 output.textContent=JSON.stringify({passed:true});
 """)
        self.assertTrue(result['passed'])

    def test_typed_filters_counts_and_missingness(self):
        result = self.probe(fixture(), """
 const engine = DASV.createSession(INPUT.context, {records:INPUT.records});
 let operation = 0;
 const select = async (predicate, scope = 'all') => {
   const result = await engine.do('cells.select', {scope,predicate}, {operation:'s-' + operation++});
   check(result.ok, result.error); return result.result.obs;
 };
 check(DASV.contracts.equal(await select([{column:'predicted_class',op:'eq',value:'EPI'}]), ['A_1','A_3','B_1']), 'Category equality failed');
 check(DASV.contracts.equal(await select([{column:'class',op:'in',value:['EPI','Immune']}], ['A']), ['A_1','A_2','A_3']), 'in/scene intersection failed');
 check(DASV.contracts.equal(await select([{column:'class',op:'eq',value:'EPI'},{column:'Signal',op:'gt',value:1}]), ['A_3','B_1']), 'AND comparison failed');
 check(DASV.contracts.equal(await select([{column:'Signal',op:'gte',value:0},{column:'Signal',op:'lte',value:2.5}]), ['A_1','A_2']), 'Numeric zero/bounds failed');
 check(DASV.contracts.equal(await select([{column:'Signal',op:'lt',value:2.5}]), ['A_1']), 'lt failed');
 check(DASV.contracts.equal(await select([{column:'Flag',op:'eq',value:false}]), ['A_1','B_1']), 'Boolean false lost');
 check(DASV.contracts.equal(await select([{column:'class',op:'eq',value:''}]), ['A_5']), 'Empty text lost');
 check(DASV.contracts.equal(await select([{column:'class',op:'eq',value:null}]), ['A_4']), 'Null equality must not match absent IDs');
 check(DASV.contracts.equal(await select([{column:'class',op:'missing'}]), ['A_4','B_2']), 'Missing must include unset and absent');
 check((await select([{column:'class',op:'present'}])).length === 5, 'Present must include empty text');
 const counts = await engine.do('columns.count', {column:'class',scope:'all'}, {operation:'counts'});
 check(counts.ok && counts.result.total === 7 && counts.result.assigned === 5 && counts.result.unset === 1 && counts.result.unassigned === 1, 'Value count missingness wrong');
 check(DASV.contracts.equal(counts.result.rows,[{value:'',count:1},{value:'EPI',count:3},{value:'Immune',count:1}]), 'Typed counts wrong');
 const flags = await engine.do('columns.count', {column:'Flag',scope:'all',offset:1,limit:1}, {operation:'flag-counts'});
 check(flags.ok && flags.result.rows[0].value === true && flags.result.next_offset === null, 'Boolean count pagination failed');
 const rows = await engine.do('columns.read', {column:'class',scope:['B'],limit:1}, {operation:'rows'});
 check(rows.ok && rows.result.count === 2 && rows.result.next_offset === 1 && rows.result.rows[0].obs === 'B_1', 'Column page failed');
 const absent = await engine.do('columns.read', {column:'class',scope:['B'],offset:1,limit:1}, {operation:'absent'});
 check(absent.ok && !absent.result.rows[0].present && absent.result.rows[0].value === null, 'Absent row misreported');
 const nochange = await engine.do('columns.read', {column:'class',scope:'all'}, {operation:'read-dry',dryRun:true});
 check(nochange.ok && engine.pending().length === 0, 'Read staged a record');
 output.textContent = JSON.stringify({passed:true});
""")
        self.assertTrue(result["passed"])

    def test_selections_are_pinned_bounded_and_strict(self):
        result = self.probe(fixture(), """
 const engine = DASV.createSession(INPUT.context, {records:INPUT.records});
 const args = {scope:'all',predicate:[{column:'class',op:'eq',value:'EPI'}],sample:{count:2,seed:12}};
 engine.inspect().commands.find(c=>c.name === 'cells.select').required.push('not-real');
 const dry = await engine.do('cells.select',args,{operation:'dry',dryRun:true});
 check(dry.ok && engine.snapshot().selections.length === 0, 'Dry-run saved selection');
 const picked = await engine.do('cells.select',args,{operation:'pick'});
 check(picked.ok && picked.result.count === 2 && picked.result.matched === 3, 'Sample counts incorrect');
 check(DASV.contracts.equal(dry.result.obs,picked.result.obs), 'Fixed seed not reproducible');
 const reversed = structuredClone(INPUT.context); reversed.scenes = {B:['B_2','B_1'],A:INPUT.context.scenes.A.slice().reverse()};
 const other = DASV.createSession(reversed,{records:INPUT.records.slice().reverse()});
 const same = await other.do('cells.select',args,{operation:'same'});
 check(DASV.contracts.equal(same.result.obs,picked.result.obs), 'Input ordering changed sample');
 const labelArgs = {column:'Review',selection:'pick',value:'manual',value_type:'text'};
 const labelDry = await engine.do('cells.label',labelArgs,{operation:'label-dry',dryRun:true});
 check(labelDry.ok && labelDry.result.affected === 2 && !engine.pending().length, 'Selection edit dry-run wrong');
 const labeled = await engine.do('cells.label',labelArgs,{operation:'label'});
 check(labeled.ok && Object.keys(engine.pending()[0].changes).length === 2, 'Edit used preview rather than pinned IDs');
 check((await engine.do('cells.select',args,{operation:'pick'})).duplicate, 'Selection retry not idempotent');
 const empty = await engine.do('cells.select',{scope:['A'],predicate:[{column:'class',op:'eq',value:'no-match'}]},{operation:'empty'});
 check(empty.ok && empty.result.count === 0, 'Empty selection failed to report zero');
 check(!(await engine.do('cells.label',{column:'Review',selection:'empty',value:'bad'},{operation:'empty-label'})).ok, 'Empty selection broadened');
 const invalid = [
   {scope:[],predicate:'all'}, {scope:['no-scene'],predicate:'all'}, {scope:'all',predicate:[]},
   {scope:'all',predicate:[{column:'wrong',op:'eq',value:'x'}]},
   {scope:'all',predicate:[{column:'Flag',op:'eq',value:0}]},
   {scope:'all',predicate:[{column:'Signal',op:'eq',value:'0'}]},
   {scope:'all',predicate:[{column:'class',op:'gt',value:'EPI'}]},
   {scope:'all',predicate:[{column:'class',op:'missing',value:null}]},
   {scope:'all',predicate:[{column:'class',op:'in',value:[]}]},
   {scope:'all',predicate:[{column:'class',op:'eval',value:'true'}]},
   {...args,sample:{count:4,seed:12}}, {...args,sample:{count:1,seed:-1}}, {...args,predicat:'all'}
 ];
 for (let i = 0; i < invalid.length; i++) check(!(await engine.do('cells.select',invalid[i],{operation:'bad-' + i})).ok, 'Invalid selection accepted ' + i);
 check(!(await engine.do('columns.read',{column:'class',scope:'all',limit:null},{operation:'null-page'})).ok, 'Null page silently defaulted');
 let badRead = false; try {engine.read({limt:1});} catch(e) {badRead = true;}
 check(badRead, 'Unknown read option ignored');
 const snapshot = engine.snapshot();
 const restored = DASV.createSession(INPUT.context,{snapshot});
 check(restored.read().selections.find(s=>s.selection === 'pick').count === 2, 'Restore lost pin');
 const narrowed = {...INPUT.context,cell_index_rev:'other',scenes:{B:INPUT.context.scenes.B}};
 const outside = DASV.createSession(narrowed,{snapshot});
 check(!(await outside.do('cells.label',labelArgs,{operation:'outside'})).ok, 'Scope change silently trimmed a pinned edit');
 const edit = await restored.do('cells.label',{column:'class',changes:{A_1:'Immune'}},{operation:'source-edit'});
 check(edit.ok && restored.read().selections.find(s=>s.selection === 'pick').stale, 'Source revision drift hidden');
 check(!(await restored.do('cells.label',labelArgs,{operation:'stale-label'})).ok, 'Stale selection silently recomputed or used');
 check((await restored.do('undo',{}, {operation:'undo-source'})).ok && !restored.read().selections.find(s=>s.selection === 'pick').stale, 'Undo did not restore source revision');
 const broken = structuredClone(snapshot); broken.selections[0].surprise = true;
 let failed = false; try {DASV.createSession(INPUT.context,{snapshot:broken});} catch(e) {failed = true;}
 check(failed, 'Unknown saved selection fields accepted');
 const forgetDry = await engine.do('cells.forget',{selection:'pick'},{operation:'forget-dry',dryRun:true});
 check(forgetDry.ok && engine.snapshot().selections.some(s=>s.id === 'pick'), 'Dry-run forgot a pin');
 const before = engine.pending().length;
 const forgotten = await engine.do('cells.forget',{selection:'pick'},{operation:'forget'});
 check(forgotten.ok && !engine.snapshot().selections.some(s=>s.id === 'pick') && engine.pending().length === before, 'Forget changed annotation state or retained pin');
 check((await engine.do('cells.forget',{selection:'pick'},{operation:'forget'})).duplicate, 'Forget retry not idempotent');
 check(!(await engine.do('cells.label',labelArgs,{operation:'forgotten-label'})).ok, 'Forgotten pin was reused');
 const reopened = DASV.createSession(INPUT.context,{snapshot:engine.snapshot()});
 check(!reopened.read().selections.some(s=>s.selection === 'pick'), 'Restore recreated forgotten pin');
 output.textContent = JSON.stringify({passed:true});
""")
        self.assertTrue(result["passed"])

    def test_scope_index_is_reused_and_history_reports_missing_ancestors(self):
        result = self.probe(fixture(), """
 const rows = DASV.query.index(INPUT.context);
 check(DASV.query.scope(rows,'all').obs === DASV.query.scope(rows,['B','A']).obs, 'All-scope order was rebuilt');
 check(DASV.query.scope(rows,['A']).obs === DASV.query.scope(rows,['A']).obs, 'Scene order was rebuilt');
 const materialized = DASV.records.materialize(INPUT.records,INPUT.context);
 let failed = false;
 try {DASV.query.history(materialized,[],[],{column:'class'});} catch(e) {failed = e.message.includes('missing revision');}
 check(failed, 'Missing history ancestor did not report the seam explicitly');
 output.textContent = JSON.stringify({passed:true});
""")
        self.assertTrue(result["passed"])

    def test_large_selection_labels_all_matches_not_just_the_preview(self):
        result = self.probe({}, """
 const ids = Array.from({length:1205},(_,i)=>'A_' + i.toString().padStart(4,'0'));
 const context = {contract:'dasv.context',version:1,dataset:'large-query',cell_index_rev:'v1',scenes:{A:ids}};
 const engine = DASV.createSession(context);
 const selected = await engine.do('cells.select',{scope:['A'],predicate:'all'},{operation:'all'});
 check(selected.ok && selected.result.count === 1205 && selected.result.obs.length === 10 && selected.result.next_offset === 10, 'Selection receipt is not bounded');
 const label = await engine.do('cells.label',{column:'Review',selection:'all',value:'yes',value_type:'text'},{operation:'label'});
 check(label.ok && label.result.affected === 1205, 'Label used truncated preview');
 const page = engine.read({offset:1200,limit:1000}).selections[0];
 check(page.obs.length === 5 && page.count === 1205 && page.next_offset === null, 'Selection page lost exact count');
 const counts = await engine.do('columns.count',{column:'Review',scope:'all'},{operation:'counts'});
 check(counts.ok && counts.result.rows[0].count === 1205, 'Count used paginated values');
 output.textContent = JSON.stringify({passed:true});
""")
        self.assertTrue(result["passed"])

    def test_pilot_agent_flow_survives_save_restore_and_sees_human_edits(self):
        data = fixture()
        request = {"contract":"dasv.pilot", "version":1, "commands":[
            {"name":"cells.select", "operation":"pick", "args":{"scope":["A"], "predicate":[{"column":"predicted_class", "op":"eq", "value":"EPI"}], "sample":{"count":1,"seed":5}}},
            {"name":"cells.label", "operation":"label", "args":{"column":"Review", "selection":"pick", "value":"agent_checked", "value_type":"text"}},
            {"name":"store.save", "operation":"save", "args":{}},
            {"name":"columns.count", "operation":"counts", "args":{"column":"Review", "scope":"all"}}]}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bundle = self.bundle(root, data["context"])
            store, session = root / "store", root / "session.json"
            for record in data["records"]:
                write_record(store, record, data["context"])
            first = execute(request, store, bundle=bundle, session_path=session, browser=browser_tests.BROWSER)
            self.assertTrue(first["ok"], first)
            self.assertEqual(first["commands"][-1]["result"]["rows"], [{"value":"agent_checked", "count":1}])
            self.assertEqual(first["snapshot"]["version"], 3)
            self.assertEqual(len(first["snapshot"]["selections"]), 1)
            loaded = load_store(store, data["context"])
            self.assertEqual(len(loaded["records"]), 4)
            review = next(r for r in loaded["records"] if r["name"] == "Review")
            write_record(store, make_record(data["context"], column=review["column"], name="Review",
                scope=["B"], changes={"B_1":"human_checked"}, parent=review["id"], by="human"), data["context"])
            request2 = {**request, "commands":[
                {"name":"columns.count", "operation":"after-human", "args":{"column":"Review", "scope":"all"}},
                {"name":"columns.history", "operation":"human-history", "args":{"column":"Review", "limit":1}}]}
            reopened = execute(request2, store, bundle=bundle, session_path=session, browser=browser_tests.BROWSER)
            self.assertTrue(reopened["ok"], reopened)
            self.assertEqual(reopened["commands"][0]["result"]["rows"], [{"value":"agent_checked","count":1},{"value":"human_checked","count":1}])
            self.assertFalse(reopened["receipts"], "Restore repeated an external save")
            self.assertTrue(any(r["by"] == "human" for r in reopened["snapshot"]["committed"]))
            self.assertEqual(reopened["read"]["history_count"], 6)
            history = reopened["commands"][1]["result"]
            self.assertEqual(history["rows"][0]["by"], "human")
            self.assertFalse(history["rows"][0]["pending"])
            self.assertEqual(history["count"], 2)
            self.assertEqual(history["next_offset"], 1)
            self.assertFalse(reopened["degraded"])


if __name__ == "__main__":
    unittest.main()
