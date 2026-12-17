"""Requested pixels stay in the transcript, including separate app screenshots."""
import base64
import hashlib
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image
import test_viewer_engine_browser as browsers
from test_viewer_engine_render import fixture,panel
from support.project_config import save_project_settings
from viewer import app_pilot,pilot,sessions
from viewer.browser import run_html


def png(color='red'):
    output=io.BytesIO();Image.new('RGB',(20,10),color).save(output,format='PNG');return output.getvalue()


class ImageArtifactTests(unittest.TestCase):
    def test_missing_or_changed_pixels_are_not_silently_substituted(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);path=sessions.save_image(png(),root)
            entry={'name':'evidence.image','ok':True,'args':{'sha256':path.stem,'label':'Requested screenshot'}}
            transcript={'entries':[entry]}
            path.write_bytes(png('blue'))
            with self.assertRaisesRegex(ValueError,'hash mismatch'):sessions.transcript_images(transcript,root/'t.json',root)
            path.unlink()
            with self.assertRaisesRegex(ValueError,'missing'):sessions.transcript_images(transcript,root/'t.json',root)
            with self.assertRaises(OSError):sessions.image_bytes(b'not an image')


@unittest.skipUnless(browsers.BROWSER,'Chromium required')
class RequestedImageTests(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory();self.addCleanup(temp.cleanup)
        self.root=Path(temp.name);self.project=self.root/'project';self.project.mkdir()
        built,_=fixture(self.project);self.bundle=Path(built['out']);self.store=self.project/'store'
        index=built['index'];index['project']={'root':str(self.project),'annotation_store':str(self.store)}
        (self.bundle/'index.json').write_text(json.dumps(index),encoding='utf-8')
        save_project_settings(self.project,{'viewer_last_html':str(self.bundle/'index.html')})

    def call(self,*args):
        output={};status=pilot.main(['--project',str(self.project),*args],report=output.update)
        self.assertEqual(status,0,output);return output

    def test_requested_captures_and_external_images_are_self_contained_and_visible(self):
        request=self.root/'r.json'
        request.write_text(json.dumps({'contract':'dasv.pilot','version':1,'commands':[
            {'name':'view.set','operation':'render','args':{'panels':[panel()],'columns':1}},
            {'name':'view.capture','operation':'before_cutoff','args':{'panel':'all'}}]}))
        out=self.call('--request',str(request));folder=Path(out['session_dir'])
        external=self.root/'scatter.png';external.write_bytes(png())
        out=self.call('--image',str(external),'--session-dir',folder.name,'--note','Requested threshold scatterplot')
        transcript=json.loads((folder/'transcript.json').read_text())
        digest=hashlib.sha256(external.read_bytes()).hexdigest()
        self.assertEqual(len(transcript['images']),2)
        self.assertEqual(transcript['entries'][-1]['name'],'evidence.image')
        self.assertEqual(base64.b64decode(transcript['images'][digest].split(',')[1]),external.read_bytes())
        self.assertNotIn('reviewed',transcript['entries'][-1]['summary'])
        self.assertIn('Requested threshold scatterplot',(folder/'notes.md').read_text())
        self.assertFalse(self.store.exists(),'Evidence must not publish scientific records')
        result=pilot.replay(folder/'transcript.json',bundle=self.bundle,browser=browsers.BROWSER)
        self.assertEqual(result['status'],'CLEAN',result)
        # Original image files can disappear: watch.html then says so, while transcript.json still
        # carries the exact pixels and plays in the same player.
        external.unlink();shutil.rmtree(folder/'captures')
        html=(folder/'watch.html').read_text(encoding='utf-8')
        self.assertNotIn('data:image',html)
        harness=r"""<script>(async()=>{const output=document.createElement('pre');output.id='IMAGE_TEST';document.body.append(output);
 const st=()=>DASV_PLAYER.state(),until=async t=>{for(let i=0;i<500;i++){if(t())return;await new Promise(r=>setTimeout(r,20));}throw new Error('timeout');};
 try{await until(()=>st().loaded);DASV_PLAYER.show(2);await until(()=>st().image!=='loading');const page=st();
 DASV_PLAYER.load(DASV_PLAYER.fromTranscript(TRANSCRIPT));DASV_PLAYER.show(1);await until(()=>st().image==='ready');const capture=st();
 DASV_PLAYER.show(2);await until(()=>st().image==='ready'&&st().position===2);const image=document.querySelector('#frame img');
 output.textContent=JSON.stringify({ok:true,page,capture,width:image.naturalWidth,src:st().src.slice(0,22),total:st().total});
 }catch(e){output.textContent=JSON.stringify({error:e.message});}})();</script>"""
        embedded='<script>const TRANSCRIPT=JSON.parse('+json.dumps(json.dumps(transcript)).replace('</','<\\/')+');</script>'
        test=folder/'image_test.html';test.write_text(html.replace('</body>',embedded+harness+'</body>'),encoding='utf-8')
        result=run_html(test,'IMAGE_TEST',browser=browsers.BROWSER)
        self.assertTrue(result.get('ok'),result);self.assertEqual(result['page']['image'],'missing')
        self.assertEqual(result['total'],3);self.assertEqual(result['src'],'data:image/png;base64,')
        self.assertEqual(result['capture']['image'],'ready');self.assertEqual(result['width'],20)
        transcript['images'][digest]='data:image/png;base64,'+base64.b64encode(png('blue')).decode()
        (folder/'bad.json').write_text(json.dumps(transcript))
        bad=pilot.replay(folder/'bad.json',bundle=self.bundle,browser=browsers.BROWSER)
        self.assertFalse(bad['ok']);self.assertTrue(any('image' in p for p in bad['problems']))

    def test_app_capture_uses_the_same_session_and_preserves_its_receipt(self):
        def fake_capture(project,app,*,out,**kwargs):
            Path(out).mkdir(parents=True,exist_ok=True);(Path(out)/(app+'.png')).write_bytes(png())
            return {'ok':True,'scene':'A','diagnostic':'app-specific receipt'}
        output=io.StringIO()
        with patch.object(app_pilot,'capture_app',side_effect=fake_capture),patch('sys.stdout',output):
            status=app_pilot.main(['--project',str(self.project),'--app','threshold','--scene','A'])
        self.assertEqual(status,0,output.getvalue());result=json.loads(output.getvalue())
        folder=Path(result['session_dir']);transcript=json.loads((folder/'transcript.json').read_text())
        self.assertEqual(len(transcript['entries']),1)
        self.assertTrue(Path(result['image']).is_file())
        self.assertEqual(transcript['entries'][0]['args']['label'],'threshold app | scene: A')
        self.assertEqual(json.loads(Path(result['application_result']).read_text())['diagnostic'],'app-specific receipt')
        output=io.StringIO()
        with patch.object(app_pilot,'capture_app',side_effect=fake_capture),patch('sys.stdout',output):
            status=app_pilot.main(['--project',str(self.project),'--app','main','--session-dir',folder.name])
        self.assertEqual(status,0,output.getvalue());transcript=json.loads((folder/'transcript.json').read_text())
        self.assertEqual(len(transcript['entries']),2);self.assertEqual(len(transcript['images']),1,'Identical pixels stored once')

    def test_evidence_export_failure_keeps_pending_work_and_successful_save_receipts(self):
        request=self.root/'edit.json';request.write_text(json.dumps({'contract':'dasv.pilot','version':1,'commands':[
            {'name':'cells.label','operation':'first','args':{'column':'Review','obs':['A_1'],'value':'saved','value_type':'text'}},
            {'name':'store.save','operation':'save','args':{}},
            {'name':'cells.label','operation':'second','args':{'column':'Review','obs':['A_2'],'value':'pending'}}]}))
        output={}
        with patch.object(sessions,'transcript_images',side_effect=OSError('evidence disk offline')):
            status=pilot.main(['--project',str(self.project),'--request',str(request)],report=output.update)
        self.assertEqual(status,1,output);folder=Path(output['session_dir'])
        snapshot=json.loads((folder/'session.json').read_text());result=json.loads(Path(output['out']).read_text())
        self.assertEqual(len(snapshot['pending']),1);self.assertEqual(len(snapshot['committed']),1)
        self.assertEqual(result['receipts'][0]['status'],'written');self.assertIn('evidence disk offline',result['errors'][-1]['error'])
        request.write_text(json.dumps({'contract':'dasv.pilot','version':1,'commands':[]}))
        self.call('--request',str(request),'--session-dir',folder.name)
        self.assertEqual(len(json.loads((folder/'transcript.json').read_text())['entries']),3)
