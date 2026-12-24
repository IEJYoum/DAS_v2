"""Automatic project evidence, explicit continuation, and portable offline demos."""
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import test_viewer_engine_browser as browsers
from test_viewer_engine_render import fixture,panel
from viewer import pilot,sessions
from viewer.browser import run_html
from support.project_config import save_project_settings


@unittest.skipUnless(browsers.BROWSER,'Chromium required')
class ManagedSessionTests(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory();self.addCleanup(temp.cleanup)
        self.root=Path(temp.name);self.project=self.root/'project';self.project.mkdir()
        result,_=fixture(self.project);self.bundle=Path(result['out']);self.store=self.project/'_viewer_annotations'
        index=result['index'];index['project']={'root':str(self.project),'annotation_store':str(self.store)}
        (self.bundle/'index.json').write_text(json.dumps(index),encoding='utf-8')
        save_project_settings(self.project,{'viewer_last_html':str(self.bundle/'index.html'),'viewer_dataset_id':'render','viewer_annotation_store':str(self.store)})

    def call(self,commands,*options):
        request=self.root/'request.json';request.write_text(json.dumps({'contract':'dasv.pilot','version':1,'commands':commands}),encoding='utf-8-sig')
        output=io.StringIO()
        with patch('sys.stdout',output):status=pilot.main(['--project',str(self.project),'--request',str(request),*options])
        return status,json.loads(output.getvalue())

    def rows(self):
        return [json.loads(line) for line in (self.project/'viewer_sessions/index.jsonl').read_text().splitlines()]

    def test_local_captures_leave_canonical_evidence_and_replay_unchanged(self):
        local=self.root/'local'
        commands=[{'name':'view.set','args':{'panels':[panel()],'columns':1},'operation':'show'},
                  {'name':'view.capture','args':{'panel':'all'},'operation':'capture'}]
        status,out=self.call(commands,'--label','local-captures','--local-capture-dir',str(local))
        self.assertEqual(status,0,out);folder=Path(out['session_dir'])
        result=json.loads((folder/'results/0001.json').read_text())
        source=Path(result['captures']['capture']);copy=Path(result['local_captures']['capture'])
        self.assertEqual(source.parent,folder/'captures');self.assertEqual(copy.parent,local)
        self.assertEqual(source.read_bytes(),copy.read_bytes());self.assertEqual(source.name,copy.name)
        transcript=json.loads((folder/'transcript.json').read_text())
        self.assertEqual(transcript['entries'][-1]['summary']['sha256'],source.stem)
        self.assertNotIn(str(local),json.dumps(transcript));self.assertTrue((folder/'watch.html').is_file())
        for phase in ('store_read_seconds','restore_seconds','browser_seconds','engine_setup_seconds',
                      'engine_commands_seconds','engine_export_seconds','publication_seconds','capture_seconds',
                      'local_capture_seconds','snapshot_seconds','transcript_seconds','execute_seconds'):
            self.assertGreaterEqual(result['timings'][phase],0,phase)
        shutil.rmtree(local)
        checked=pilot.replay(folder/'transcript.json',bundle=self.bundle,browser=browsers.BROWSER)
        self.assertEqual(checked['status'],'CLEAN',checked)

    def test_failed_local_delivery_keeps_saved_records_and_canonical_capture(self):
        local=self.root/'local'
        commands=[{'name':'cells.label','args':{'column':'Saved','changes':{'A_1':'kept'},'value_type':'text'},'operation':'edit'},
                  {'name':'store.save','args':{},'operation':'save'},
                  {'name':'view.set','args':{'panels':[panel()],'columns':1},'operation':'show'},
                  {'name':'view.capture','args':{'panel':'all'},'operation':'capture'}]
        original=sessions.save_image
        def save(raw,directory):
            if Path(directory)==local:raise OSError('local scratch full')
            return original(raw,directory)
        with patch.object(sessions,'save_image',side_effect=save):
            status,out=self.call(commands,'--local-capture-dir',str(local))
        self.assertEqual(status,1,out);folder=Path(out['session_dir'])
        result=json.loads((folder/'results/0001.json').read_text())
        self.assertEqual(result['commands'][1]['result']['status'],'written')
        self.assertFalse(result['snapshot']['pending']);self.assertEqual(result['local_captures'],{})
        self.assertTrue(Path(result['captures']['capture']).is_file())
        self.assertTrue(result['commands'][-1]['ok'],'Local delivery must not change the recorded capture outcome')
        checked=pilot.replay(folder/'transcript.json',bundle=self.bundle,browser=browsers.BROWSER)
        self.assertEqual(checked['status'],'CLEAN',checked)

    def test_default_session_resume_and_portable_preloaded_watch(self):
        # watch.html carries its own player; it needs neither the viewer's player nor its engine.
        for path in (self.bundle/'player.html',self.bundle/'player.js',self.bundle/'engine/replay.js'):path.unlink()
        commands=[
            {'name':'cells.label','args':{'column':'Demo','changes':{'A_1':'chosen'},'value_type':'text'},'operation':'edit','note':'Highlight one exact-index cell'},
            {'name':'store.save','args':{},'operation':'save'},
            {'name':'view.set','args':{'panels':[panel({'column':'Demo','opacity':1})],'columns':1},'operation':'show'},
            {'name':'view.capture','args':{'panel':'all'},'operation':'capture'}]
        status,out=self.call(commands,'--label','demo with spaces')
        self.assertEqual(status,0,out);folder=Path(out['session_dir'])
        self.assertTrue(folder.name.endswith('_demo_with_spaces'))
        for name in ('transcript.json','session.json','requests/0001.json','results/0001.json','notes.md','watch.html'):self.assertTrue((folder/name).is_file(),name)
        transcript=json.loads((folder/'transcript.json').read_text())
        index,_=pilot.load_bundle(self.bundle)
        self.assertEqual(transcript['header']['fingerprint'],sessions.fingerprint(index))
        self.assertEqual(transcript['missing'],[])
        first=(folder/'results/0001.json').read_bytes();snapshot=json.loads((folder/'session.json').read_text())
        (folder/'notes.md').write_text('Human interpretation stays.\n'+(folder/'notes.md').read_text(),encoding='utf-8')
        status,out=self.call([{'name':'columns.count','args':{'column':'Demo','scope':'all'},'operation':'count'}],'--session-dir',folder.name)
        self.assertEqual(status,0,out);self.assertEqual(len(self.rows()),1)
        self.assertEqual((folder/'results/0001.json').read_bytes(),first)
        self.assertTrue((folder/'requests/0002.json').is_file())
        self.assertTrue((folder/'notes.md').read_text().startswith('Human interpretation stays.'))
        self.assertEqual(json.loads((folder/'session.json').read_text())['session'],snapshot['session'])
        self.assertEqual(self.rows()[0]['replay_status'],'NOT_CHECKED')
        status,_=self.call([],'--label','independent')
        self.assertEqual(status,0);self.assertEqual(len(self.rows()),2,'Default must not choose the latest existing session')
        # Move the project, not just the viewer. No drive/share path is needed by watch.html.
        moved=self.root/'moved project #1';shutil.copytree(self.project,moved)
        watch=moved/'viewer_sessions'/folder.name/'watch.html'
        page=watch.read_text(encoding='utf-8')
        # A recording page: no viewer <base>, no absolute paths, no embedded pixels or record payloads.
        self.assertNotIn('<base',page);self.assertNotIn(self.project.as_posix(),page);self.assertNotIn('data:image',page)
        self.assertIn('id="DASV_WATCH"',page);self.assertNotIn('engine/',page)
        harness=r"""<script>(async()=>{const result=document.createElement('pre');result.id='WATCH_TEST';document.body.append(result);
 const st=()=>DASV_PLAYER.state(),until=async t=>{for(let i=0;i<500;i++){if(t())return;await new Promise(r=>setTimeout(r,20));}throw new Error('timeout '+JSON.stringify(st()));};
 try{await until(()=>st().loaded);const first=st();DASV_PLAYER.show(st().total-1);await until(()=>st().image!=='loading');
 result.textContent=JSON.stringify({ok:true,first,last:st(),shown:document.querySelector('#frame img')?.naturalWidth||0});
 }catch(e){result.textContent=JSON.stringify({error:e.message});}})();</script>"""
        def watch_result():
            test=watch.with_name('watch_test.html');test.write_text(page.replace('</body>',harness+'</body>'),encoding='utf-8')
            return run_html(test,'WATCH_TEST',browser=browsers.BROWSER)
        result=watch_result()
        self.assertTrue(result.get('ok'),result);self.assertEqual(result['first']['total'],5)
        self.assertEqual(result['last']['image'],'ready');self.assertTrue(result['last']['src'].startswith('captures/'));self.assertGreater(result['shown'],0)
        for png in (watch.parent/'captures').glob('*.png'):png.unlink()
        result=watch_result()
        self.assertTrue(result.get('ok'),result);self.assertEqual(result['last']['image'],'missing','A missing PNG must show as missing, not hang')

    def test_narration_is_validated_presentation_only_and_shown(self):
        from viewer import narrate
        commands=[{'name':'view.set','args':{'panels':[panel()],'columns':1},'operation':'show','note':'recorded at the time'},
                  {'name':'view.capture','args':{'panel':'all'},'operation':'capture'},
                  {'name':'columns.count','args':{'column':'predicted_class','scope':'all'},'operation':'count'}]
        status,out=self.call(commands,'--label','narrated');self.assertEqual(status,0,out);folder=Path(out['session_dir'])
        session=json.loads((folder/'transcript.json').read_text())['header']['session']
        record={name:(folder/name).read_bytes() for name in ('transcript.json','session.json','run.json')}
        good={'contract':'dasv.narration','version':1,'session':session,'items':[
            {'n':0,'operation':'show','kind':'chapter','title':'Look first','text':'Why this view.'},
            {'n':1,'operation':'capture','kind':'finding','text':'What the image shows.'}]}
        bad=[{**good,'session':'other'},
             {**good,'items':[{'n':0,'operation':'capture','kind':'note','text':'wrong operation'}]},
             {**good,'items':[{'n':9,'operation':'show','kind':'note','text':'no such step'}]},
             {**good,'items':[{'n':0,'operation':'show','kind':'chapter','text':'chapter without title'}]},
             {**good,'items':[{'n':0,'operation':'show','kind':'rant','text':'unknown kind'}]}]
        for narration in bad:
            with self.subTest(narration=narration),self.assertRaises(ValueError):narrate.narrate(self.project,folder.name,narration)
        self.assertFalse((folder/'narration.json').exists(),'Rejected narration must not be written')
        path=self.root/'narration.json';path.write_text(json.dumps(good))
        with patch('sys.stdout',io.StringIO()):self.assertEqual(narrate.main(['--project',str(self.project),'--session-dir',folder.name,'--file',str(path)]),0)
        with patch('sys.stdout',io.StringIO()):self.assertEqual(narrate.main(['--project',str(self.project),'--all','--refresh']),0)
        self.assertEqual({name:(folder/name).read_bytes() for name in record},record,'Narration/refresh changed the scientific record')
        self.assertIn('Look first',(folder/'notes.md').read_text())
        self.assertNotIn('player',sessions.engine_digest.__code__.co_consts.__repr__(),'Player files must not gate session continuation')
        page=(folder/'watch.html').read_text(encoding='utf-8')
        harness=r"""<script>(async()=>{const result=document.createElement('pre');result.id='NARRATION_TEST';document.body.append(result);
 const st=()=>DASV_PLAYER.state();for(let i=0;i<500&&!st().loaded;i++)await new Promise(r=>setTimeout(r,20));
 result.textContent=JSON.stringify({state:st(),chapters:document.querySelectorAll('#log li.chapter').length,marks:document.querySelectorAll('#marks i').length,
  narration:document.querySelectorAll('#log .narration').length,recorded:document.querySelector('#log .note')?.textContent});})();</script>"""
        test=folder/'narration_test.html';test.write_text(page.replace('</body>',harness+'</body>'),encoding='utf-8')
        result=run_html(test,'NARRATION_TEST',browser=browsers.BROWSER)
        self.assertEqual(result['state']['narration'],2);self.assertEqual(result['state']['problems'],[])
        self.assertEqual((result['chapters'],result['marks'],result['narration']),(1,1,1))
        self.assertEqual(result['recorded'],'recorded at the time')

    def test_failed_call_has_evidence_and_replay_updates_single_index_row(self):
        status,out=self.call([{'name':'not_a_command','args':{},'operation':'fail'}])
        self.assertEqual(status,1,out);folder=Path(out['session_dir'])
        self.assertEqual(self.rows()[0]['status'],'failed')
        self.assertTrue((folder/'watch.html').is_file());self.assertIn('unknown command',(folder/'notes.md').read_text())
        before={p.name:p.read_bytes() for p in self.store.glob('*')} if self.store.exists() else {}
        output=io.StringIO()
        with patch('sys.stdout',output):status=pilot.main(['--project',str(self.project),'--replay',str(folder/'transcript.json')])
        self.assertEqual(status,0,output.getvalue());self.assertEqual(self.rows()[0]['replay_status'],'CLEAN')
        self.assertEqual(len(self.rows()),1);self.assertEqual({p.name:p.read_bytes() for p in self.store.glob('*')} if self.store.exists() else {},before)
        status,_=self.call([],'--session-dir',folder.name)
        self.assertEqual(status,0);self.assertEqual(self.rows()[0]['replay_status'],'NOT_CHECKED')

    def test_pending_edits_can_be_published_on_a_later_call(self):
        status,out=self.call([{'name':'cells.label','args':{'column':'Later','changes':{'A_1':'kept'},'value_type':'text'},'operation':'edit'}])
        self.assertEqual(status,0,out);folder=Path(out['session_dir'])
        snapshot=json.loads((folder/'session.json').read_text());self.assertEqual(len(snapshot['pending']),1)
        status,out=self.call([{'name':'store.save','args':{},'operation':'save'}],'--session-dir',folder.name)
        self.assertEqual(status,0,out)
        snapshot=json.loads((folder/'session.json').read_text());self.assertFalse(snapshot['pending']);self.assertEqual(len(snapshot['committed']),1)
        self.assertEqual(json.loads((folder/'transcript.json').read_text())['missing'],[])

    def test_resume_rejects_changed_data_without_losing_snapshot(self):
        status,out=self.call([]);self.assertEqual(status,0);folder=Path(out['session_dir']);before=(folder/'session.json').read_bytes()
        index=json.loads((self.bundle/'index.json').read_text());index['context']['cell_index_rev']='different'
        (self.bundle/'index.json').write_text(json.dumps(index))
        status,out=self.call([],'--session-dir',folder.name)
        self.assertEqual(status,1);self.assertIn('data changed',out['error']);self.assertEqual((folder/'session.json').read_bytes(),before)
        self.assertFalse((folder/'requests/0002.json').exists())

    def test_external_store_changes_cannot_silently_change_replay_baseline(self):
        from viewer.records import make_record,write_record
        status,out=self.call([]);self.assertEqual(status,0);folder=Path(out['session_dir']);before=(folder/'session.json').read_bytes()
        index,_=pilot.load_bundle(self.bundle)
        record=make_record(index['context'],column='external',name='External',value_type='text',scope=['A'],changes={'A_1':'outside'})
        write_record(self.store,record,index['context'])
        status,out=self.call([],'--session-dir',folder.name)
        self.assertEqual(status,1);self.assertIn('Native store changed',out['error'])
        self.assertEqual((folder/'session.json').read_bytes(),before)
        self.assertEqual(self.rows()[0]['status'],'failed')

    def test_numeric_baseline_does_not_mistake_float_integer_encoding_for_store_change(self):
        from viewer.records import make_record,write_record
        index,_=pilot.load_bundle(self.bundle)
        record=make_record(index['context'],column='value',name='Value',value_type='number',scope=['A'],changes={'A_1':0.0})
        write_record(self.store,record,index['context'])
        status,out=self.call([]);self.assertEqual(status,0)
        status,out=self.call([],'--session-dir',out['session_dir'])
        self.assertEqual(status,0,out)

    def test_failure_before_snapshot_produces_failure_page_not_a_fake_transcript(self):
        with patch.object(pilot,'browser_request',side_effect=RuntimeError('browser unavailable')):status,out=self.call([])
        self.assertEqual(status,1);folder=Path(out['session_dir'])
        self.assertFalse((folder/'transcript.json').exists());self.assertFalse((folder/'session.json').exists())
        self.assertIn('No transcript was produced',(folder/'watch.html').read_text())
        self.assertIn('browser unavailable',(folder/'notes.md').read_text())


class IndexTests(unittest.TestCase):
    def test_concurrent_index_writes_keep_both_sessions(self):
        with tempfile.TemporaryDirectory() as tmp:
            parent=Path(tmp)/'viewer_sessions';parent.mkdir()
            folders=[parent/name for name in ('a','b')]
            for p in folders:p.mkdir()
            def publish(folder):sessions.update_index(folder,{'label':folder.name,'dataset':'d','status':'ok','replay_status':'NOT_CHECKED','created_utc':'now','updated_utc':'now','viewer':'../../viewer/'})
            with ThreadPoolExecutor(2) as pool:list(pool.map(publish,folders))
            rows=[json.loads(s) for s in (parent/'index.jsonl').read_text().splitlines()]
            self.assertEqual({r['session'] for r in rows},{'a','b'})
