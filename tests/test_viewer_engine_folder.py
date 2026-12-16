import json
from pathlib import Path
import tempfile
import unittest

import test_viewer_engine_browser as browser_tests
from test_viewer_engine_core import vectors
from viewer.records import load_store,materialize
from test_viewer_engine_render import fixture as render_fixture
from viewer.browser import run_html


FAKE_FOLDER=r"""
 function memory(){
   const files=new Map(),failClose=new Set();let writes=0;
   const handle={kind:'directory',name:'test annotations',isSameEntry:async other=>other===handle,
     getFileHandle:async(name,{create=false}={})=>{
       if(!files.has(name)){if(!create)throw new DOMException('missing','NotFoundError');files.set(name,'');}
       return {kind:'file',name,getFile:async()=>new File([files.get(name)],name),createWritable:async()=>{let staged='';return {
         write:async value=>{staged=value;},close:async()=>{if(failClose.has(name))throw new Error('disk offline during close');files.set(name,staged);writes++;},abort:async()=>{}
       };}};
     },async *values(){for(const name of Array.from(files.keys()))yield await handle.getFileHandle(name);}};
   return {handle,files,failClose,writes:()=>writes};
 }
"""


@unittest.skipUnless(browser_tests.BROWSER,'Chromium is required for folder adapter tests')
class FolderTests(unittest.TestCase):
    probe=browser_tests.BrowserCoreTests.probe

    def test_page_folder_buttons_use_the_physical_writer_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle,_=render_fixture(Path(tmp));root=Path(bundle['out'])
            (root/'folder_test.js').write_text(FAKE_FOLDER+r"""
 (async()=>{
   const out=document.createElement('pre');out.id='FOLDER_UI_TEST';document.body.append(out);
   try{
     const $=id=>document.getElementById(id),wait=async test=>{for(let i=0;i<300;i++){if(test())return;await new Promise(r=>setTimeout(r,20));}throw new Error('UI timed out');};
     const click=async id=>{$(id).click();await wait(()=>!$(id).disabled);if($('message').textContent.startsWith('Error:'))throw new Error($('message').textContent);};
     await wait(()=>$('DASV_REVIEW_READY'));const disk=memory();window.showDirectoryPicker=async()=>disk.handle;
     await click('choose-store');
     const edit=await DASV_SESSION.do('cells.label',{column:'Manual',obs:['A_1'],value:'saved',value_type:'text'},{operation:'manual'});if(!edit.ok)throw new Error(edit.error);
     await click('save-store');if(DASV_SESSION.pending().length||disk.files.size!==1)throw new Error('UI save did not publish');
     const filename=Array.from(disk.files.keys())[0];disk.files.delete(filename);
     await click('load-store');if(DASV_SESSION.pending().length!==1)throw new Error('Missing saved data was discarded');
     await click('save-store');if(DASV_SESSION.pending().length||!disk.files.has(filename))throw new Error('UI save could not restore missing file');
     out.textContent=JSON.stringify({passed:true});
   }catch(e){out.textContent=JSON.stringify({error:e.message});}
 })();
""",encoding='utf-8')
            page=root/'index.html';page.write_text(page.read_text(encoding='utf-8')+'<script src="folder_test.js"></script>',encoding='utf-8')
            result=run_html(page,'FOLDER_UI_TEST',browser=browser_tests.BROWSER)
            self.assertTrue(result.get('passed'),result)

    def test_browser_save_reopen_failure_retry_and_missing_disk_work(self):
        fixture,_=vectors()
        result=self.probe({'context':fixture['context']},FAKE_FOLDER+r"""
 const disk=memory(),folder=DASV.folder.create(INPUT.context),make=()=>DASV.createSession(INPUT.context,{publish:folder.publish,readStore:folder.read});
 const engine=make(),id=INPUT.context.scenes.A[0];
 check((await engine.do('cells.label',{column:'ROI',obs:[id],value:'first',value_type:'text'},{operation:'first'})).ok,'Could not stage');
 check(!(await engine.do('store.save',{}, {operation:'unselected'})).ok&&engine.pending().length===1,'Unselected save lost work or claimed success');
 await folder.choose(disk.handle);
 const saved=await engine.do('store.save',{}, {operation:'save'});check(saved.ok&&!engine.pending().length&&engine.snapshot().committed.length===1,'Save did not commit after close/readback');
 const original=disk.writes();await folder.publish(engine.snapshot().committed);check(disk.writes()===original,'Identical retry rewrote existing record');
 const reopened=make();check((await reopened.do('store.load',{}, {operation:'open'})).ok,'Reopen failed');
 check(reopened.read().columns[0].values[id]==='first'&&!reopened.pending().length,'Disk record not acknowledged as committed');
 await reopened.do('cells.label',{column:'ROI',obs:[id],value:'second'},{operation:'second'});
 const record=reopened.pending()[0],encoded=await DASV.records.encode(record,INPUT.context),name=DASV.folder.name(record,encoded);disk.failClose.add(name);
 check(!(await reopened.do('store.save',{}, {operation:'save2'})).ok&&reopened.pending().length===1,'Failed close discarded edit / falsely acknowledged');
 const partial=await folder.read();check(partial.records.length===1&&partial.pending.includes(name),'Incomplete file became committed');
 disk.failClose.clear();check((await reopened.do('store.save',{}, {operation:'save2'})).ok&&!reopened.pending().length,'Retry could not complete empty placeholder');
 disk.files.set('broken.json','broken');const refreshed=await reopened.do('store.load',{}, {operation:'refresh'});
 check(refreshed.ok&&refreshed.result.errors.length===1&&reopened.read().columns[0].values[id]==='second','Corrupt file blocked healthy saved annotations');
 disk.files.delete(name);await reopened.do('store.load',{}, {operation:'deleted'});
 check(reopened.pending().some(r=>r.id===record.id)&&reopened.read().columns[0].values[id]==='second','Missing disk record was lost / falsely committed');
 let refused=false;try{await folder.choose(memory().handle);}catch(e){refused=true;}check(refused,'Store switch silently changed commitment authority');
 output.textContent=JSON.stringify({passed:true,files:Object.fromEntries(disk.files)});
""")
        self.assertTrue(result['passed'])
        with tempfile.TemporaryDirectory() as tmp:
            for name,text in result['files'].items():Path(tmp,name).write_text(text,encoding='utf-8')
            loaded=load_store(tmp,fixture['context']);self.assertEqual(len(loaded['records']),1);self.assertEqual(len(loaded['errors']),1)
            self.assertFalse(materialize(loaded['records'],fixture['context'])['errors'])

    def test_same_id_different_content_is_preserved_and_reported_not_overwritten(self):
        fixture,records=vectors()
        result=self.probe({'context':fixture['context'],'record':records[0]},FAKE_FOLDER+r"""
 const disk=memory(),folder=DASV.folder.create(INPUT.context);await folder.choose(disk.handle);
 const other={...INPUT.record,changes:{[INPUT.context.scenes.A[0]]:'different'}};
 await Promise.all([folder.publish([INPUT.record]),folder.publish([other])]);
 const read=await folder.read();check(read.records.length===2&&disk.files.size===2,'ID conflict overwrote one payload');
 check(DASV.records.materialize(read.records,INPUT.context).errors.length>0,'ID conflict was silently accepted');
 output.textContent=JSON.stringify({files:Object.fromEntries(disk.files)});
""")
        with tempfile.TemporaryDirectory() as tmp:
            for name,text in result['files'].items():Path(tmp,name).write_text(text,encoding='utf-8')
            loaded=load_store(tmp,fixture['context']);self.assertEqual(len(loaded['records']),2)
            self.assertTrue(materialize(loaded['records'],fixture['context'])['errors'])
