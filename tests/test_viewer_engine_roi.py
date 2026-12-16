import json
from pathlib import Path
import tempfile
import unittest

import test_viewer_engine_browser as browser_tests
from test_viewer_engine_render import fixture, panel
from viewer.browser import run_html


@unittest.skipUnless(browser_tests.BROWSER, 'Chromium is required for ROI tests')
class RoiTests(unittest.TestCase):
    probe=browser_tests.BrowserCoreTests.probe

    def test_native_import_is_explicit_partial_idempotent_and_never_claims_publication(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle,_=fixture(Path(tmp))
            result=self.probe({'context':bundle['index']['context']},r"""
 const original=DASV.createSession(INPUT.context);
 const edit=await original.do('cells.label',{column:'ROI',obs:['A_1'],value:'a',value_type:'text'},{operation:'original'});check(edit.ok,edit.error);
 const record=original.pending()[0],envelope=await DASV.records.encode(record,INPUT.context),engine=DASV.createSession(INPUT.context);
 const orphan={...record,id:'orphan',column:'orphan-col',parent:'missing',operation:'orphan-op'};
 const envelopes=[envelope,'corrupt',await DASV.records.encode(orphan,INPUT.context)];
 const dry=await engine.do('records.import',{records:envelopes},{operation:'dry',dryRun:true});check(dry.ok&&dry.result.eligible===1&&engine.pending().length===0,'Import dry run staged records');
 const accepted=await engine.do('records.import',{records:envelopes},{operation:'accept'});check(accepted.ok&&accepted.result.staged===1&&accepted.result.errors.length===2,'Import lost healthy work or hid rejected records');
 check(!engine.snapshot().committed.length&&engine.pending().length===1,'Browser import falsely marked records committed');
 const again=await engine.do('records.import',{records:[envelope]},{operation:'again'});check(again.ok&&again.result.staged===0&&again.result.duplicates===1,'Reimport duplicated pending edits');
 const conflict=await DASV.records.encode({...record,changes:{A_1:'wrong'}},INPUT.context);
 const bad=await engine.do('records.import',{records:[conflict]},{operation:'conflict'});check(bad.ok&&bad.result.errors.length===1&&engine.read().columns[0].values.A_1==='a','Conflicting import damaged existing local edit');
 await original.do('cells.label',{column:'ROI',obs:['A_2'],value:'b'},{operation:'second'});
 const reversed=await Promise.all(original.pending().slice().reverse().map(r=>DASV.records.encode(r,INPUT.context))),reopened=DASV.createSession(INPUT.context);
 check((await reopened.do('records.import',{records:reversed},{operation:'reverse'})).ok,'Reversed lineage did not import');
 check((await reopened.do('undo',{}, {operation:'undo'})).ok,'Imported child was not undoable');
 check(reopened.read().columns[0].values.A_1==='a'&&!Object.hasOwn(reopened.read().columns[0].values,'A_2')&&!reopened.read().errors.length,'Undo removed imported parent rather than child');
 output.textContent=JSON.stringify({passed:true});
""")
            self.assertTrue(result['passed'])

    def test_mask_centroid_polygon_scope_filter_empty_and_restore(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle,_=fixture(Path(tmp))
            result=self.probe({'bundle':bundle['index'],'root':(Path(bundle['out'])/'index.json').as_uri()}, """
 const engine=DASV.createSession(INPUT.bundle.context,{columns:INPUT.bundle.columns,scenes:INPUT.bundle.scenes,columnRoot:INPUT.root});
 const args={scope:['A'],predicate:'all',polygon:[[-1,-1],[1,-1],[1,2],[-1,2]]};
 const dry=await engine.do('cells.select',args,{operation:'dry',dryRun:true});check(dry.ok&&dry.result.count===1,'Centroid on polygon edge excluded');
 check(!engine.read().selections.length,'Polygon dry run created a pin');
 const pick=await engine.do('cells.select',args,{operation:'pick'});check(pick.ok,pick.error);
 check(DASV.contracts.equal(pick.result.obs,['A_1'])&&pick.result.rule==='mask-centroid','Wrong polygon cells / rule');
 const subset=await engine.do('cells.select',{scope:['A'],predicate:[{column:'predicted_class',op:'eq',value:'Immune'}],polygon:[[-10,-10],[10,-10],[10,10],[-10,10]]},{operation:'subset'});
 check(subset.ok&&DASV.contracts.equal(subset.result.obs,['A_2']),'Polygon escaped annotation subset');
 const restored=DASV.createSession(INPUT.bundle.context,{columns:INPUT.bundle.columns,scenes:INPUT.bundle.scenes,columnRoot:INPUT.root,snapshot:engine.snapshot()});
 const edit=await restored.do('cells.label',{column:'ROI',selection:'pick',value:'edge',value_type:'text'},{operation:'label'});
 check(edit.ok&&DASV.contracts.equal(restored.pending()[0].changes,{A_1:'edge'}),'Restored polygon lost exact IDs');
 const empty=await engine.do('cells.select',{scope:['A'],predicate:'all',polygon:[[20,20],[30,20],[30,30]]},{operation:'empty'});check(empty.ok&&empty.result.count===0,'Background became all cells');
 check(!(await engine.do('cells.label',{column:'ROI',selection:'empty',value:'bad',value_type:'text'},{operation:'no-all'})).ok,'Empty polygon permitted annotation');
 for(const polygon of [[[0,0],[1,1]],[[0,0],[1,1],[2,2]],[[0,0],[Infinity,1],[0,2]]])check(!(await engine.do('cells.select',{scope:['A'],predicate:'all',polygon},{operation:crypto.randomUUID()})).ok,'Invalid polygon accepted');
 output.textContent=JSON.stringify({passed:true});
""")
            self.assertTrue(result['passed'])

    def test_selection_highlight_uses_same_mask_and_blocks_stale_dependencies(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle,_=fixture(Path(tmp))
            result=self.probe({'bundle':bundle['index'],'root':(Path(bundle['out'])/'index.json').as_uri(),'panel':panel()}, """
 const engine=DASV.createSession(INPUT.bundle.context,{columns:INPUT.bundle.columns,scenes:INPUT.bundle.scenes,columnRoot:INPUT.root});
 const select=await engine.do('cells.select',{scope:['A'],predicate:[{column:'predicted_class',op:'eq',value:'EPI'}]},{operation:'pick'});check(select.ok,select.error);
 const panel={...INPUT.panel,highlight:{selection:'pick',color:'#ffff00',opacity:1}};
 const view=await engine.do('view.set',{panels:[panel],columns:1},{operation:'view'});check(view.ok,view.error);
 check(view.result.panels[0].highlighted===1,'Highlight included cells outside pin');
 const ctx=engine.canvas('main').getContext('2d'),at=(x,y)=>Array.from(ctx.getImageData(x,y,1,1).data);
 check(DASV.contracts.equal(at(15,15),[255,255,0,255]),'Highlight did not fill selected segmentation');
 check(DASV.contracts.equal(at(45,45),[0,255,0,255]),'Highlight changed unselected cell');
 const capture=await engine.do('view.capture',{panel:'main',token:view.result.token},{operation:'capture'});check(capture.ok,capture.error);
 await engine.do('cells.label',{column:'predicted_class',obs:['A_1'],value:'Changed'},{operation:'changed'});
 check(engine.read().view.stale,'Stale pin remained falsely current');
 check(!(await engine.do('view.refresh',{}, {operation:'refresh'})).ok,'Stale highlight silently recomputed');
 output.textContent=JSON.stringify({passed:true});
""")
            self.assertTrue(result['passed'])

    def test_highlight_layers_combine_fill_and_separate_outlines(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle,_=fixture(Path(tmp))
            result=self.probe({'bundle':bundle['index'],'root':(Path(bundle['out'])/'index.json').as_uri(),'panel':panel()}, """
 const engine=DASV.createSession(INPUT.bundle.context,{columns:INPUT.bundle.columns,scenes:INPUT.bundle.scenes,columnRoot:INPUT.root});
 check((await engine.do('cells.select',{scope:['A'],predicate:[{column:'predicted_class',op:'eq',value:'EPI'}]},{operation:'pick'})).ok,'pick');
 check((await engine.do('cells.select',{scope:['A'],predicate:'all'},{operation:'every'})).ok,'every');
 const layers=[{selection:'pick',color:'#ffff00',opacity:1},{selection:'every',color:'#ffffff',opacity:1,style:'outline'}];
 const view=await engine.do('view.set',{panels:[{...INPUT.panel,highlight:layers}],columns:1},{operation:'view'});check(view.ok,view.error);
 const meta=view.result.panels[0];check(meta.highlighted===3&&DASV.contracts.equal(meta.highlights.map(h=>h.highlighted),[1,3]),'Layer counts wrong: '+JSON.stringify(meta.highlights));
 const ctx=engine.canvas('main').getContext('2d'),at=(x,y)=>Array.from(ctx.getImageData(x,y,1,1).data);
 // 4x4 mask at 10 px per native pixel, offset 10: A_1 fills [10,30)^2; A_3 (x 10-30, y 40-50) touches A_2 (x 30-50, y 30-50).
 check(DASV.contracts.equal(at(15,15),[255,255,0,255]),'Fill layer missing inside the outline');
 check(DASV.contracts.equal(at(10,15),[255,255,255,255])&&DASV.contracts.equal(at(29,20),[255,255,255,255]),'Outline missing at mask edges');
 check(DASV.contracts.equal(at(29,45),[255,255,255,255])&&DASV.contracts.equal(at(30,45),[255,255,255,255]),'Touching cells merged into one outline');
 check(DASV.contracts.equal(at(40,40),[0,255,0,255]),'Outline painted a cell interior');
 const legacy=await engine.do('view.set',{panels:[{...INPUT.panel,highlight:layers[0]}],columns:1},{operation:'legacy'});check(legacy.ok&&legacy.result.panels[0].highlighted===1&&legacy.result.panels[0].highlights.length===1,'Single highlight object changed meaning');
 for(const bad of [[],[{...layers[0],style:'glow'}],Array(17).fill(layers[0])])check(!(await engine.do('view.set',{panels:[{...INPUT.panel,highlight:bad}],columns:1},{operation:crypto.randomUUID()})).ok,'Invalid highlight layers accepted');
 output.textContent=JSON.stringify({passed:true});
""")
            self.assertTrue(result['passed'],result)

    def test_human_roi_clicks_include_css_border_preview_and_label(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle,_=fixture(Path(tmp));root=Path(bundle['out'])
            (root/'ui_test.js').write_text(r"""
(async()=>{
 const out=document.createElement('pre');out.id='ROI_TEST';document.body.append(out);
 try{
  const wait=async(test)=>{for(let i=0;i<200;i++){if(test())return;await new Promise(r=>setTimeout(r,20));}throw new Error('UI wait timed out');};
  const click=async(id)=>{document.getElementById(id).click();await wait(()=>!document.getElementById(id).disabled);if(document.getElementById('message').textContent.startsWith('Error:'))throw new Error(document.getElementById('message').textContent);};
  await wait(()=>document.getElementById('DASV_REVIEW_READY'));
  document.querySelector('figcaption button').click();await wait(()=>!document.getElementById('apply').disabled);
  await click('draw');
  const canvas=document.querySelector('#panels canvas'),box=canvas.getBoundingClientRect(),port=canvas.parentElement;
  // The first click is 9 CSS pixels outside the canvas, inside its fixed 10px border.
  for(const [x,y] of [[box.left-9,box.top-9],[box.right+9,box.top-9],[box.right+9,box.bottom+9],[box.left-9,box.bottom+9]])port.dispatchEvent(new PointerEvent('pointerdown',{clientX:x,clientY:y,button:0,bubbles:true}));
  await click('finish');const pin=DASV_SESSION.read().selections[0];
  if(!document.querySelector('#panels svg polygon'))throw new Error('Finished polygon did not close visually');
  if(pin.count!==3||pin.polygon[0][0]>=0)throw new Error('CSS border did not select all native edge cells');
  document.getElementById('column').value='ROI human';document.getElementById('label').value='all';await click('label-selection');
  if(Object.keys(DASV_SESSION.pending()[0].changes).length!==3)throw new Error('UI label missed selected cells');
  let blob;URL.createObjectURL=value=>{blob=value;return 'blob:test';};URL.revokeObjectURL=()=>{};HTMLAnchorElement.prototype.click=function(){};
  const mail=Array.from(document.querySelectorAll('button')).find(b=>b.textContent==='Download Annotation Mail CSV');mail.click();await wait(()=>!mail.disabled);
  const csv=await blob.text();if(!csv.includes('"ROI human","A_1","all"')||csv.split('\r\n').length!==5)throw new Error('Browser mailbox export lost exact IDs or rows');
  await click('export');const exported=await blob.text();await click('undo');if(DASV_SESSION.pending().length)throw new Error('Undo failed');
  const input=Array.from(document.querySelectorAll('input[type=file]')).find(n=>n.id!=='threshold-file'),files=new DataTransfer();files.items.add(new File([exported],'edits.json',{type:'application/json'}));input.files=files.files;input.dispatchEvent(new Event('change'));await wait(()=>!document.getElementById('apply').disabled);
  if(DASV_SESSION.pending().length!==1||Object.keys(DASV_SESSION.pending()[0].changes).length!==3)throw new Error('Native annotation reload lost staged edits');
  await click('overview');out.textContent=JSON.stringify({passed:true});
 }catch(e){out.textContent=JSON.stringify({error:e.message});}
})();
""",encoding='utf-8')
            path=root/'index.html';path.write_text(path.read_text(encoding='utf-8')+'<script src="ui_test.js"></script>',encoding='utf-8')
            result=run_html(path,'ROI_TEST',browser=browser_tests.BROWSER)
            self.assertTrue(result.get('passed'),result)
