import json
from pathlib import Path
import tempfile
import unittest

import test_viewer_engine_browser as browser_tests
from test_viewer_engine_render import fixture
from viewer.browser import run_html
from viewer.thresholds import save_thresholds


class ThresholdAdapterTests(unittest.TestCase):
    def test_sparse_zero_merges_and_validation_preserve_previous_file(self):
        import pandas as pd
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);bundle,_=fixture(root)
            index=bundle['index'];index['project']={'root':str(root),'measurements':{'CD45':'Signal'}}
            (Path(bundle['out'])/'index.json').write_text(json.dumps(index),encoding='utf-8')
            target=root/'resources/studythresholds.csv';target.parent.mkdir()
            target.write_text('Markers,A,Other\nCD45,9,8\nOtherMarker,7,6\n')
            result=save_thresholds(root,{'CD45':{'A':0}},bundle=bundle['out'])
            saved=pd.read_csv(target,index_col='Markers')
            self.assertEqual(result['updated'],1);self.assertEqual(saved.at['CD45','A'],0)
            self.assertEqual(saved.at['CD45','Other'],8);self.assertEqual(saved.at['OtherMarker','A'],7)
            original=target.read_bytes()
            for values in ({},{'Missing':{'A':1}},{'CD45':{'wrong_scene':1}},{'CD45':{'A':True}},{'CD45':{'A':float('nan')}},{'CD45':{'A':10**400}}):
                with self.subTest(values=values),self.assertRaises(ValueError):save_thresholds(root,values,bundle=bundle['out'])
                self.assertEqual(target.read_bytes(),original)


@unittest.skipUnless(browser_tests.BROWSER,'Chromium is required for threshold tests')
class ThresholdTests(unittest.TestCase):
    probe=browser_tests.BrowserCoreTests.probe

    def test_threshold_labels_use_greater_or_equal_like_das_sam(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle,_=fixture(Path(tmp))
            result=self.probe({'bundle':bundle['index'],'root':(Path(bundle['out'])/'index.json').as_uri()},"""
 const engine=DASV.createSession(INPUT.bundle.context,{columns:INPUT.bundle.columns,scenes:INPUT.bundle.scenes,columnRoot:INPUT.root});
 check((await engine.do('cells.label',{column:'Probe',changes:{A_1:1.99,A_2:2,A_3:2.01},value_type:'number'},{operation:'probe'})).ok,'probe column');
 const r=await engine.do('thresholds.apply',{column:'Probe',thresholds:{A:2},target:'thresh_Probe'},{operation:'apply'});check(r.ok,r.error);
 const labels=engine.read().columns.find(c=>c.name==='thresh_Probe').values;
 check(labels.A_1==='-'&&labels.A_2==='+'&&labels.A_3==='+','below/equal/above must be -/+/+: '+JSON.stringify(labels));
 output.textContent=JSON.stringify({passed:true});
""")
            self.assertTrue(result['passed'],result)

    def test_histogram_zero_missing_boundary_and_invalid_arguments(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle,_=fixture(Path(tmp))
            result=self.probe({'bundle':bundle['index'],'root':(Path(bundle['out'])/'index.json').as_uri()},"""
 const engine=DASV.createSession(INPUT.bundle.context,{columns:INPUT.bundle.columns,scenes:INPUT.bundle.scenes,columnRoot:INPUT.root});
 const args={column:'Signal',scope:['A'],threshold:0,bins:4},hist=await engine.do('columns.histogram',args,{operation:'hist'});check(hist.ok,hist.error);
 check(hist.result.total===3&&hist.result.missing===1&&hist.result.above===2&&hist.result.min===0,'Zero or missing measurement mishandled');
 check(hist.result.counts.reduce((a,b)=>a+b,0)===2,'Histogram count changed population');
 const pick=await engine.do('cells.select',{scope:['A'],predicate:[{column:'Signal',op:'gte',value:0}]},{operation:'positive'});check(pick.ok&&pick.result.count===hist.result.above,'Preview/count boundary mismatch');
 for(const args of [{column:'predicted_class',scope:['A']},{column:'Signal',scope:['A'],bins:0},{column:'Signal',scope:['A'],threshold:NaN}])check(!(await engine.do('columns.histogram',args,{operation:crypto.randomUUID()})).ok,'Bad histogram input accepted');
 output.textContent=JSON.stringify({passed:true});
""")
            self.assertTrue(result['passed'])

    def test_human_apply_all_unique_scene_values_reload_and_csv_are_consistent(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle,_=fixture(Path(tmp),scenes=['A','B']);root=Path(bundle['out'])
            (root/'threshold_test.js').write_text("""
(async()=>{
 const out=document.createElement('pre');out.id='THRESHOLD_TEST';document.body.append(out);
 try{
  const $=id=>document.getElementById(id),wait=async(test)=>{for(let i=0;i<300;i++){if(test())return;await new Promise(r=>setTimeout(r,20));}throw new Error('UI wait timed out');};
  const click=async(id)=>{$(id).click();await wait(()=>!$(id).disabled);if($('message').textContent.startsWith('Error:'))throw new Error($('message').textContent);};
  const open=async(i)=>{document.querySelectorAll('figcaption button')[i].click();await wait(()=>!$('apply').disabled);};
  await wait(()=>$('DASV_REVIEW_READY'));await open(0);
  $('numeric').selectedIndex=1;$('numeric').dispatchEvent(new Event('change'));
  $('threshold').value=0;await click('threshold-all');
  let entries=JSON.parse($('threshold-summary').textContent);if(entries[0].values.A!==0||entries[0].values.B!==0)throw new Error('Apply all lost a scene or zero threshold');
  $('threshold').value=2.1;await click('threshold-preview');await click('overview');await open(1);
  if($('threshold').value!=='0')throw new Error('Scene change retained previous scene threshold');
  $('threshold').value=3;await click('threshold-preview');
  await click('apply');if(DASV_SESSION.read().view.panels.length!==1||!$('roi-scene').textContent.includes('Scene: B'))throw new Error('Channel update lost threshold focus');
  entries=JSON.parse($('threshold-summary').textContent);if(entries[0].values.A!==2.1||entries[0].values.B!==3)throw new Error('Unique per-scene thresholds were overwritten');
  let blob;URL.createObjectURL=value=>{blob=value;return 'blob:test';};URL.revokeObjectURL=()=>{};HTMLAnchorElement.prototype.click=function(){};
  await click('threshold-csv');const csv=await blob.text();if(!csv.includes('"Markers","A","B"')||!csv.includes('"Signal","2.1","3"'))throw new Error('CSV differs from memory: '+csv);
  await click('threshold-export');const payload=JSON.parse(await blob.text());
  $('threshold').value=100;await click('threshold-all');
  const files=new DataTransfer();files.items.add(new File([JSON.stringify(payload)],'thresholds.json',{type:'application/json'}));$('threshold-file').files=files.files;$('threshold-file').dispatchEvent(new Event('change'));await wait(()=>!$('apply').disabled);
  entries=JSON.parse($('threshold-summary').textContent);if(entries[0].values.A!==2.1||entries[0].values.B!==3||$('threshold').value!=='3')throw new Error('Loaded values overwritten by a default');
  $('column').value='Signal positive';$('label').value='positive';await click('threshold-label');
  const changes=Object.assign({},...DASV_SESSION.pending().map(r=>r.changes));if(JSON.stringify(Object.keys(changes).sort())!==JSON.stringify(['A_2','B_1']))throw new Error('Threshold labels used wrong scenes, thresholds or missing values');
  out.textContent=JSON.stringify({passed:true});
 }catch(e){out.textContent=JSON.stringify({error:e.message});}
})();
""",encoding='utf-8')
            path=root/'index.html';path.write_text(path.read_text(encoding='utf-8')+'<script src="threshold_test.js"></script>',encoding='utf-8')
            result=run_html(path,'THRESHOLD_TEST',browser=browser_tests.BROWSER)
            self.assertTrue(result.get('passed'),result)
