import copy
import csv
import json
from pathlib import Path
import tempfile
import unittest

import test_viewer_engine_browser as browser_tests
from viewer.columns import bases, build_table_bundle, chunk_script, decode_chunk, encode_chunk, read_chunk, row_revision, validate_columns
from viewer.pilot import execute
from viewer.records import make_record, materialize


def triplet(root):
    rows = {
        "obs":[["", "slide_scene", "predicted_class", "flag"], ["A_1","A","EPI","false"], ["A_2","A","Immune","true"], ["A_3","A","",""], ["B_1","B","EPI","true"], ["B_2","B","__proto__","false"]],
        "df":[["","Signal"], ["A_1","0"], ["A_2","2.123456789012345"], ["A_3",""], ["B_1","8"], ["B_2","1"]],
        "dfxy":[["","X","Y"], ["A_1","0.125","1.5"], ["A_2","2","3"], ["A_3","3","4"], ["B_1","4","5"], ["B_2","5","6"]]
    }
    paths = {}
    for table, records in rows.items():
        paths[table] = root / (table + ".csv")
        with paths[table].open("w",encoding="utf-8",newline="") as stream:
            csv.writer(stream).writerows(records)
    return paths


REQUESTED = [{"table":"obs","name":"predicted_class","value_type":"text"},
             {"table":"df","name":"Signal","value_type":"number"},
             {"table":"obs","name":"flag","value_type":"boolean"}]


def build(root, paths, scenes, name):
    return build_table_bundle(paths, scenes, REQUESTED, dataset="tables-fixture", cache_root=root / "cache", out=root / name)


class ColumnTests(unittest.TestCase):
    def test_chunk_roundtrip_and_invalid_payloads(self):
        for kind, values in (("number",[0.0,2.123456789012345,None]), ("text",["",None,"__proto__","EPI"]), ("boolean",[False,True,None])):
            chunk = encode_chunk(values,kind,scene="A",row_rev=row_revision([str(i) for i in range(len(values))]))
            self.assertEqual(decode_chunk(chunk),values)
            with tempfile.TemporaryDirectory() as tmp:
                key, script = chunk_script(chunk)
                path = Path(tmp) / "chunk.js"
                path.write_text(script,encoding="utf-8",newline="\n")
                self.assertEqual(read_chunk(path,key),chunk)
                path.write_text(script.replace('dasv.column','dasv.broken'),encoding="utf-8")
                with self.assertRaisesRegex(ValueError,"integrity"):
                    read_chunk(path,key)
            with self.assertRaises(ValueError):
                decode_chunk({**chunk,"count":len(values)+1})

    def test_subset_superset_uses_stable_bases_and_only_sparse_edit_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); paths=triplet(root)
            first=build(root,paths,["A"],"subset")
            base=bases(first["index"]["columns"])[0]
            record=make_record(first["index"]["context"],column=base["column"],name=base["name"],parent=base["revision"],scope=["A"],changes={"A_1":"Manual"})
            second=build(root,paths,["A","B"],"superset")
            self.assertEqual(bases(second["index"]["columns"]),bases(first["index"]["columns"]))
            self.assertEqual(second["report"]["reused"],3)
            self.assertEqual(second["report"]["written"],3)
            state=materialize([record],second["index"]["context"],bases=bases(second["index"]["columns"]),strict=True)
            edited=next(c for c in state["columns"] if c["column"]==base["column"])
            self.assertEqual(edited["values"],{"A_1":"Manual"})
            self.assertEqual(edited["base"],base["revision"])
            self.assertEqual(len(state["columns"]),3)
            spoof={**record,"id":base["revision"]}
            protected=materialize([spoof],second["index"]["context"],bases=bases(second["index"]["columns"]))
            self.assertEqual(len(protected["columns"]),3)
            self.assertTrue(protected["errors"])
            source=paths["obs"].read_text(encoding="utf-8")
            paths["obs"].write_text(source.replace("B_1,B,EPI","B_1,B,Changed"),encoding="utf-8")
            updated=build(root,paths,["A"],"updated")
            self.assertEqual(updated["report"]["reused"],3,"remote row change should not rebuild unchanged scene chunks")
            damaged=materialize([record],updated["index"]["context"],bases=bases(updated["index"]["columns"]))
            self.assertTrue(damaged["errors"],"missing old base silently retargeted the edit")
            self.assertTrue(all(not c["values"] for c in damaged["columns"]))

    def test_bad_alignment_manifest_or_csv_fails_before_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); paths=triplet(root)
            result=build(root,paths,["A"],"good")
            broken=copy.deepcopy(result["index"]["columns"])
            broken[0]["scenes"]["A"]["row_rev"]="0"*64
            with self.assertRaisesRegex(ValueError,"alignment"):
                validate_columns(broken,result["index"]["context"])
            paths["df"].write_text(paths["df"].read_text().replace("A_1,0","A_bad,0"),encoding="utf-8")
            with self.assertRaisesRegex(ValueError,"index/row"):
                build(root,paths,["A"],"bad")
            self.assertFalse((root / "bad").exists())


@unittest.skipUnless(browser_tests.BROWSER,"Chromium is required for built-column tests")
class BrowserColumnTests(unittest.TestCase):
    probe=browser_tests.BrowserCoreTests.probe

    def test_binary_codecs_match_python_without_precision_loss(self):
        inputs=[("number",[0,2.123456789012345,1e-300,None]),("text",["",None,"__proto__"," spaced ","\U0001f9ec"]),("boolean",[False,True,None])]
        chunks=[encode_chunk(values,kind,scene="A",row_rev=row_revision([str(i) for i in range(len(values))])) for kind,values in inputs]
        data={"chunks":[{"key":chunk_script(c)[0],"text":json.dumps(c,ensure_ascii=False,separators=(",",":"))} for c in chunks]}
        result=self.probe(data,"""
 const rows=[];
 for(const item of INPUT.chunks) {
   const chunk=await DASV.columns.decode(item.text,item.key);
   check(chunk.values instanceof (chunk.value_type==='number'?Float64Array:Uint32Array),'Wrong numeric storage');
   rows.push(Array.from(chunk.values,v=>chunk.value_type==='number'?(Number.isNaN(v)?null:v):(v===0?null:chunk.categories[v-1])));
 }
 let failed=false;
 try {await DASV.columns.decode(INPUT.chunks[0].text+' ',INPUT.chunks[0].key);} catch(e) {failed=e.message.includes('integrity');}
 check(failed,'Column digest mismatch accepted');
 output.textContent=JSON.stringify({rows});
""")
        self.assertEqual(result["rows"],[values for _,values in inputs])

    def test_python_js_sparse_base_forks_agree(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); result=build(root,triplet(root),["A"],"bundle")
            context=result["index"]["context"]; base_refs=bases(result["index"]["columns"])
            base=base_refs[0]
            first=make_record(context,column=base["column"],name=base["name"],parent=base["revision"],scope=["A"],changes={"A_1":None},record_id="edit1",operation="edit1")
            second={**first,"id":"edit2","operation":"edit2","changes":{"A_2":"other"}}
            records=[first,second]
            report=self.probe({"context":context,"records":records,"bases":base_refs},"""
 const result=DASV.records.materialize(INPUT.records,INPUT.context,{bases:INPUT.bases,strict:true});
 check(DASV.contracts.equal(result,DASV.records.materialize(INPUT.records.slice().reverse(),INPUT.context,{bases:INPUT.bases,strict:true})), 'Built fork order changed');
 output.textContent=JSON.stringify({result});
""")
            self.assertEqual(report["result"],materialize(records,context,bases=base_refs,strict=True))

    def test_lazy_chunks_sparse_edits_null_and_save_reopen(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); bundle=build(root,triplet(root),["A"],"bundle")
            def request(commands):
                return execute({"contract":"dasv.pilot","version":1,"commands":commands},root / "store",bundle=bundle["out"],session_path=root / "session.json",browser=browser_tests.BROWSER)
            initial=request([])
            self.assertTrue(initial["ok"],initial)
            self.assertEqual(initial["read"]["built"]["loaded_chunks"],0)
            self.assertFalse(initial["snapshot"]["committed"])
            commands=[
                {"name":"columns.read","operation":"class","args":{"column":"predicted_class","scope":"all"}},
                {"name":"cells.label","operation":"edit","args":{"column":"predicted_class","changes":{"A_1":"Manual","A_2":None}}},
                {"name":"columns.count","operation":"counts","args":{"column":"predicted_class","scope":"all"}},
                {"name":"store.save","operation":"save","args":{}},
                {"name":"columns.read","operation":"numeric","args":{"column":"Signal","scope":"all"}},
                {"name":"cells.select","operation":"low","args":{"scope":"all","predicate":[{"column":"Signal","op":"eq","value":0}]}},
                {"name":"columns.read","operation":"flags","args":{"column":"flag","scope":"all"}}
            ]
            result=request(commands)
            self.assertTrue(result["ok"],result)
            self.assertEqual([r["value"] for r in result["commands"][0]["result"]["rows"]],["EPI","Immune",None])
            self.assertEqual(result["commands"][2]["result"]["rows"],[{"value":"Manual","count":1}])
            self.assertEqual(result["commands"][2]["result"]["unset"],2)
            self.assertEqual(result["commands"][4]["result"]["rows"][1]["value"],2.123456789012345)
            self.assertEqual(result["commands"][5]["result"]["obs"],["A_1"])
            self.assertIs(result["commands"][6]["result"]["rows"][0]["value"],False)
            self.assertEqual(result["read"]["built"]["bytes"],3*8+2*3*4)
            self.assertEqual(len(result["snapshot"]["committed"]),1)
            self.assertEqual(result["snapshot"]["committed"][0]["changes"],{"A_1":"Manual","A_2":None})
            self.assertNotIn("categories",json.dumps(result["snapshot"]))
            reopened=request([{"name":"columns.read","operation":"again","args":{"column":"predicted_class","scope":"all"}},
                              {"name":"columns.history","operation":"history","args":{"column":"predicted_class"}}])
            self.assertTrue(reopened["ok"],reopened)
            self.assertEqual([r["value"] for r in reopened["commands"][0]["result"]["rows"]],["Manual",None,None])
            self.assertEqual(reopened["commands"][1]["result"]["rows"][-1]["source"],"built")
            self.assertFalse(reopened["receipts"])
            source=bundle["index"]["columns"][0]
            fork=request([
                {"name":"cells.patch","operation":"fork","args":{"column":source["column"],"name":source["name"],"value_type":"text","parent":source["revision"],"scope":["A"],"changes":{"A_3":"Fork"}}},
                {"name":"columns.read","operation":"fork-values","args":{"column":"predicted_class_2","scope":"all"}}])
            self.assertTrue(fork["ok"],fork)
            self.assertEqual([r["value"] for r in fork["commands"][1]["result"]["rows"]],["EPI","Immune","Fork"])
            self.assertEqual(fork["read"]["built"]["loaded_chunks"],1)
            superset=build(root,{k:root/(k+".csv") for k in ("obs","df","dfxy")},["A","B"],"superset")
            carried=execute({"contract":"dasv.pilot","version":1,"commands":[
                {"name":"columns.read","operation":"superset","args":{"column":"predicted_class","scope":"all"}}]},
                root / "store",bundle=superset["out"],browser=browser_tests.BROWSER)
            self.assertTrue(carried["ok"],carried)
            self.assertFalse(carried["degraded"])
            self.assertEqual([r["value"] for r in carried["commands"][0]["result"]["rows"]],["Manual",None,None,"EPI","__proto__"])

    def test_unrequested_missing_chunk_does_not_block_other_columns(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); bundle=build(root,triplet(root),["A"],"bundle")
            ref=bundle["index"]["columns"][1]["scenes"]["A"]
            (Path(bundle["out"]) / ref["path"]).unlink()
            request={"contract":"dasv.pilot","version":1,"commands":[{"name":"columns.count","operation":"class","args":{"column":"predicted_class","scope":"all"}}]}
            good=execute(request,root / "store",bundle=bundle["out"],browser=browser_tests.BROWSER)
            self.assertTrue(good["ok"],good)
            self.assertEqual(good["read"]["built"]["loaded_chunks"],1)
            request["commands"][0]={"name":"columns.read","operation":"missing","args":{"column":"Signal","scope":"all"}}
            bad=execute(request,root / "store",bundle=bundle["out"],browser=browser_tests.BROWSER)
            self.assertFalse(bad["ok"])
            self.assertIn("sidecar unavailable",bad["commands"][0]["error"])


if __name__ == "__main__":
    unittest.main()
