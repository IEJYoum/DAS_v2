"""Focused regressions for the separate apps and project/browser I/O boundary."""
import hashlib
import csv
import json
from pathlib import Path
import tempfile
import unittest
import shutil
from unittest.mock import patch

import test_viewer_engine_browser as browsers
from test_viewer_engine_render import fixture
from viewer.browser import run_html, _rpc
from viewer.render_build import package_bundle
from viewer import project
from support.project_config import save_project_settings, load_project_settings, project_config_filename


ROOT = Path(__file__).resolve().parents[1]
HELPERS = r"""
const check=(test,message)=>{if(!test)throw new Error(message);};
const wait=async(test)=>{for(let i=0;i<500;i++){if(test())return;await new Promise(r=>setTimeout(r,20));}throw new Error('UI timeout');};
function memoryFS(){
 const files=new Map();
 const dir=prefix=>({kind:'directory',name:prefix||'project',queryPermission:async()=>'granted',
  getDirectoryHandle:async name=>dir(prefix+name+'/'),
  getFileHandle:async(name,options={})=>{
   const key=prefix+name;if(!files.has(key)){if(!options.create)throw new DOMException('missing','NotFoundError');files.set(key,'');}
   return {getFile:async()=>({text:async()=>files.get(key)}),createWritable:async options=>{
    check(options.mode==='exclusive','Writer did not request exclusive access');let text;
    return {write:async v=>{text=v;await new Promise(r=>setTimeout(r,5));},close:async()=>files.set(key,text),abort:async()=>{}};
   }};
  }});
 return {root:dir(''),files};
}
"""


class ProjectBuildTests(unittest.TestCase):
    def test_runtime_refresh_is_offline_backed_up_and_keeps_all_data_files(self):
        from viewer.refresh import refresh
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);built,_=fixture(root)
            index=built['index'];out=Path(built['out'])
            index['project']={'root':str(root),'annotation_store':str(root/'store'),'thresholds_relative':'study_thresholds.csv','measurements':{}}
            (out/'index.json').write_text(json.dumps(index))
            files={p:p.read_bytes() for folder in ('assets','columns') for p in (out/folder).iterdir()}
            for source in root.glob('*.tif'):source.unlink()
            report=refresh(root,root/'backup',bundle=out)
            self.assertEqual(report['source_images_read'],0)
            self.assertTrue((root/'backup/index.json').is_file())
            self.assertTrue((out/'threshold.html').is_file())
            self.assertTrue((out/'project_io.js').is_file())
            self.assertEqual(json.loads((out/'index.json').read_text())['project']['thresholds_relative'],'resources/studythresholds.csv')
            self.assertTrue(all(p.read_bytes()==data for p,data in files.items()))
            with self.assertRaisesRegex(ValueError,'fresh backup'):refresh(root,root/'backup',bundle=out)

    def test_explicit_old_bundle_keeps_its_dataset_and_store_after_defaults_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);old=root/'old';old.mkdir()
            (old/'index.json').write_text(json.dumps({'context':{'dataset':'old_dataset'},'project':{'root':str(root),'annotation_store':str(root/'old_store')}}))
            save_project_settings(root,{'viewer_last_html':str(root/'new/index.html'),'viewer_dataset_id':'new_dataset','viewer_annotation_store':str(root/'new_store')})
            locations=project.project_locations(root,bundle=old)
            self.assertEqual(locations['dataset'],'old_dataset');self.assertEqual(locations['store'],root/'old_store')

    def test_image_only_channels_and_ambiguous_measurements(self):
        from test_viewer_engine_columns import triplet
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for key,path in triplet(root).items():shutil.copyfile(path,root/('saved_'+key+'.csv'))
            mask=root/'mask.tif';image=root/'Red.tif';mask.touch();image.touch()
            save_project_settings(root,{'viewer_triplet_dir':str(root),'viewer_stem':'saved','viewer_dataset_id':'fixture',
                'viewer_label_column':'index_suffix','viewer_scenes':'["A"]','viewer_markers':'["Red"]',
                'viewer_mask_sources_json':json.dumps({'A':str(mask)}),'viewer_channel_sources_json':json.dumps({'A':{'Red':str(image)}})})
            p=project.project_inputs(root)
            self.assertEqual(p['measurements'],{})
            self.assertEqual(set(p['sources']['A']['channels']),{'Red'})
            self.assertFalse(any(c['table']=='df' for c in p['columns']))
            with (root/'saved_df.csv').open('w',newline='') as stream:csv.writer(stream).writerows([['','Red','Red_Cell_Intensity_Average']])
            with self.assertRaisesRegex(ValueError,'ambiguous measurement'):project.project_inputs(root)

    def test_build_preserves_legacy_root_and_uses_canonical_shared_destinations(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);save_project_settings(root,{'viewer_root':str(root/'legacy'),'study_thresholds_path':str(root/'wrong.csv')})
            metadata=[]
            for number in (1,2):
                settings,_=load_project_settings(root)
                p=dict(root=root,cache=root/'cache',out=root/('viewer'+str(number)),paths={k:root/(k+'.csv') for k in ('df','obs','dfxy')},
                    scenes=['A'],markers=['Red'],dataset='study'+str(number),sources={'A':{'mask':root/'mask.tif','channels':{'Red':root/'Red.tif'}}},
                    store=root/('store'+str(number)),settings=settings,columns=[],measurements={'Red':'Signal'},stem='saved',export={})
                def package(*args,**kwargs):
                    kwargs['out'].mkdir();metadata.append(kwargs['project']);return {'out':str(kwargs['out'])}
                with patch.object(project,'project_inputs',return_value=p), \
                     patch.object(project,'build_table_bundle',return_value={'out':'tables','index':{'context':{'scenes':{'A':['A_1']}}}}), \
                     patch.object(project,'build_bundle',return_value={'out':'images'}),patch.object(project,'package_bundle',side_effect=package):
                    project.build_project(root)
            settings,_=load_project_settings(root)
            self.assertEqual(settings['viewer_root'],str(root/'legacy'))
            self.assertEqual(settings['study_thresholds_path'],str(root/'resources/studythresholds.csv'))
            self.assertEqual(metadata[0]['project_id'],metadata[1]['project_id'])
            self.assertNotEqual(metadata[0]['annotation_store'],metadata[1]['annotation_store'])
            self.assertEqual(metadata[0]['thresholds_relative'],'resources/studythresholds.csv')
            self.assertEqual(metadata[0]['mailbox_relative'],'_roi_mailbox')
            p['out']=root/'failed';work=p['cache']/'builds'/'failed'
            with patch.object(project,'project_inputs',return_value=p),patch.object(project,'build_table_bundle',side_effect=ValueError('first write failed')):
                with self.assertRaisesRegex(ValueError,'first write failed'):project.build_project(root)
            self.assertFalse(work.exists(),'Failed build kept its empty workspace')
            def partial(*args,**kwargs):
                (work/'partial.txt').touch();raise ValueError('partial failure')
            with patch.object(project,'project_inputs',return_value=p),patch.object(project,'build_table_bundle',side_effect=partial):
                with self.assertRaisesRegex(ValueError,'partial failure'):project.build_project(root)
            self.assertTrue((work/'partial.txt').is_file(),'Cleanup deleted partial work')


@unittest.skipUnless(browsers.BROWSER,'Chromium required')
class AppTests(unittest.TestCase):
    probe=browsers.BrowserCoreTests.probe

    def app(self,root,app,script,child_script=None):
        fixture(root,scenes=['A','B'])
        project_id=hashlib.sha256(str(root).encode()).hexdigest()
        meta={'root':str(root),'project_id':project_id,'config_file':project_config_filename(),
              'annotation_store':str(root/'store'),'store_relative':'store','mailbox_relative':'_roi_mailbox',
              'thresholds_relative':'resources/studythresholds.csv','measurements':{'Red':'Signal','Green':'Signal'},
              'initial_thresholds':{},'measurement_note':'fixture'}
        bundle=package_bundle(root/'prepared',table_bundle=root/'tables',cache_root=root/'cache',out=root/'apps',tile_size=16,project=meta)
        out=Path(bundle['out']);path=out/('index.html' if app=='main' else app+'.html')
        code="(async()=>{const result=document.createElement('pre');result.id='APP_TEST';document.body.append(result);let stage='boot';const alarm=setTimeout(()=>result.textContent=JSON.stringify({error:'Timed out: '+stage}),15000);try{\n"+HELPERS+"\nawait wait(()=>document.getElementById('DASV_APP_READY')?.textContent);const ready=JSON.parse(document.getElementById('DASV_APP_READY').textContent);check(ready.ok,ready.error);const h=DASV_APP,$=id=>document.getElementById(id);const click=async id=>{stage='click '+id;$(id).click();await wait(()=>!h.busy);if($('notice').textContent.startsWith('Error:'))throw new Error($('notice').textContent);};\n"+script+"\nresult.textContent=JSON.stringify({passed:true});}catch(e){result.textContent=JSON.stringify({error:e.stack||e.message});}finally{clearTimeout(alarm);}})();"
        (out/'app_test.js').write_text(code,encoding='utf-8')
        path.write_text(path.read_text(encoding='utf-8')+'<script src="app_test.js"></script>',encoding='utf-8')
        if child_script:
            (out/'child_test.js').write_text(child_script,encoding='utf-8')
            child=out/'roi.html';child.write_text(child.read_text(encoding='utf-8')+'<script src="child_test.js"></script>',encoding='utf-8')
        def rpc(connection,request_id,method,params,deadline):
            if method=='Runtime.evaluate':
                params={**params,'userGesture':True,'expression':"(()=>{const act=window.TEST_GESTURE;if(act){window.TEST_GESTURE=null;act();}return ("+params['expression']+");})()"}
            return _rpc(connection,request_id,method,params,deadline)
        with patch('viewer.browser._rpc',side_effect=rpc):
            result=run_html(path,'APP_TEST',browser=browsers.BROWSER,timeout=60)
        self.assertTrue(result.get('passed'),result)

    def test_threshold_import_dirty_merge_concurrent_writes_and_native_mail(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.app(Path(tmp),'threshold',r"""
 const fs=memoryFS();h.projectHandle=fs.root;const P=DASV.projectIO;
 fs.files.set('resources/studythresholds.csv','Markers,A,B\r\nRed,1,9\r\nUnrelated,3,4\r\n');
 $('threshold').value=0;await click('memory');await click('csv');
 let values=P.readThresholds(fs.files.get('resources/studythresholds.csv'));
 check(values.Red.A===0&&values.Red.B===9&&values.Unrelated.B===4,'CSV save lost another coordinate/zero');
 $('threshold').value=99;$('threshold').dispatchEvent(new Event('input'));await new Promise(r=>setTimeout(r,300));await wait(()=>!h.busy);
 const transfer=new DataTransfer();transfer.items.add(new File(['Markers,A,B\nRed,2,7\n'],'thresholds.csv'));$('load-csv').files=transfer.files;$('load-csv').dispatchEvent(new Event('change'));await wait(()=>!h.busy);
 check($('threshold').value==='2','CSV import was hidden by stale working threshold');await click('csv');
 values=P.readThresholds(fs.files.get('resources/studythresholds.csv'));check(values.Red.A===2&&values.Red.B===7,'Import did not persist both scenes');
 stage='concurrent saves';await Promise.all([P.saveThresholds(fs.root,'resources/studythresholds.csv',{Red:{A:5}},{Red:{A:1,B:1}},'test'),P.saveThresholds(fs.root,'resources/studythresholds.csv',{Red:{B:6}},{Red:{A:1,B:1}},'test')]);
 values=P.readThresholds(fs.files.get('resources/studythresholds.csv'));check(values.Red.A===5&&values.Red.B===6,'Concurrent tab saves lost changes');
 let rejected=false;try{P.readThresholds('Markers,A\nRed,7\nBad,nonsense\n');}catch(e){rejected=true;}check(rejected,'Invalid CSV accepted');
 const applied=await h.command('thresholds.apply',{column:'Signal',thresholds:{A:0,B:3},target:'test_labels'});check(applied.counts.A.positive===1&&applied.counts.A.negative===2,'Strict > or missing negative changed');
 $('mail-column').value='test_labels';await click('mail');await click('mail');const mails=Array.from(fs.files).filter(([n])=>n.startsWith('_roi_mailbox/'));
 check(mails.length===2,'Explicit sends did not create two unique files');for(const [name,text]of mails){const rows=DASV.app.parseCSV(text);check(rows.length===6&&rows[0].join(',')==='column,index,label','Mailbox payload differs');check(rows.some(r=>r[1]==='A_3'&&r[2]==='-'),'Mail lost exact indexes or missing negative');}
 let blob;URL.createObjectURL=b=>{blob=b;return 'blob:test';};URL.revokeObjectURL=()=>{};HTMLAnchorElement.prototype.click=function(){};
 h.projectHandle={getDirectoryHandle:async()=>{throw new Error('write denied');}};await click('mail');check(DASV.app.parseCSV(await blob.text()).length===6&&$('notice').textContent.includes('fallback'),'Failed direct write lost mail instead of downloading it');
 """)

    def test_project_binding_ignores_new_build_defaults_and_rejects_wrong_project(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.app(Path(tmp),'main',r"""
 const fs=memoryFS(),p=h.bundle.project;
 fs.files.set(p.config_file,'viewer_project_id='+p.project_id+'\nviewer_dataset_id=new_dataset\nviewer_annotation_store=new_store\n');
 await h.attachProject(fs.root);check(h.store.name()==='store/','Old viewer no longer uses its original store');
 fs.files.set(p.config_file,'viewer_project_id=wrong\n');let rejected=false;try{await h.attachProject(fs.root);}catch(e){rejected=true;}check(rejected,'Wrong project accepted');
 """)

    def test_editor_still_opens_when_browser_cannot_clone_folder_handle(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.app(Path(tmp),'main',r"""
 h.projectHandle=memoryFS().root; // Functions deliberately cannot be structured-cloned.
 const received=new Promise(resolve=>{addEventListener('message',function receive(e){if(e.data?.kind==='test.child'){removeEventListener('message',receive);resolve(e.data);}});});
 window.TEST_GESTURE=()=>h.actions.find(a=>a.label==='ROI').run({scene:'A'});
 const child=await received;check(child.ok,child.error);check(!child.granted,'Uncloneable handle appeared granted');check(child.editable===3,'ROI launch used the wrong scene population');
 """,child_script=r"""
 (async()=>{for(let i=0;i<500;i++){if(document.getElementById('DASV_APP_READY')?.textContent)break;await new Promise(r=>setTimeout(r,20));}
 const ready=JSON.parse(document.getElementById('DASV_APP_READY').textContent);opener.postMessage({kind:'test.child',ok:ready.ok,error:ready.error,granted:!!window.DASV_APP?.projectHandle,editable:window.DASV_APP?.input.editable?.length},'*');})();
 """)

    def test_main_subset_outlines_zoom_bar_and_subset_roi_launch(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.app(Path(tmp),'main',r"""
 check($('overlay').value===''&&$('save').hidden,'Study view opened with a fill overlay or a Save button');
 stage='subset';$('subset').value='predicted_class';$('subset').dispatchEvent(new Event('change'));await wait(()=>!h.busy);
 check(!$('subset-value').disabled&&$('subset-value').options.length>1,'Subset value stayed locked');
 $('subset-value').value=Array.from($('subset-value').options).find(o=>o.value==='"Immune"').value;$('subset-value').dispatchEvent(new Event('change'));await wait(()=>!h.busy);
 let view=h.engine.read().view;check(view.definition.panels.every(p=>p.highlight?.style==='outline'&&p.highlight.color==='#ffffff'),'Subset not drawn as white outlines');
 check(view.panels.find(p=>p.scene==='A').highlighted===1,'Outline layer counted cells outside the subset');
 stage='fill plus outline';$('overlay').value='predicted_class';await click('apply');view=h.engine.read().view;
 check(view.panels[0].legend.length>0&&view.definition.panels[0].highlight?.style==='outline','Fill overlay replaced the subset outlines');
 stage='zoom';const full=view.panels[0].region.slice();await click('zoom-in');let region=h.engine.read().view.panels[0].region;
 check(region[2]<full[2]&&$('zoom-level').textContent.includes('150%'),'Zoom in/label failed: '+$('zoom-level').textContent);
 await click('zoom-match');check(h.engine.read().view.panels.every(p=>Math.abs(p.region[2]-region[2])<1e-9),'Match zoom left panels at different magnifications');
 await click('zoom-out');await click('zoom-out');check(DASV.contracts.equal(h.engine.read().view.panels[0].region,full),'Zoom out went past the whole image');
 stage='roi launch';const received=new Promise(resolve=>{addEventListener('message',function receive(e){if(e.data?.kind==='test.child'){removeEventListener('message',receive);resolve(e.data);}});});
 window.TEST_GESTURE=()=>h.actions.find(a=>a.label==='ROI').run({scene:'A'});
 const child=await received;check(child.ok,child.error);check(child.editable===1&&child.outline==='#ffffff'&&child.style==='outline','ROI launch ignored the subset: '+JSON.stringify(child));
 """,child_script=r"""
 (async()=>{for(let i=0;i<500;i++){if(document.getElementById('DASV_APP_READY')?.textContent)break;await new Promise(r=>setTimeout(r,20));}
 const ready=JSON.parse(document.getElementById('DASV_APP_READY').textContent),panel=window.DASV_APP?.engine.read().view.definition.panels[0];
 opener.postMessage({kind:'test.child',ok:ready.ok,error:ready.error,editable:window.DASV_APP?.input.editable?.length,outline:window.DASV_APP?.input.outline,style:panel?.highlight?.[0]?.style},'*');})();
 """)

    def test_main_keeps_subset_value_and_zoom_and_auto_applies_image_controls(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.app(Path(tmp),'main',r"""
 stage='second label system';await h.command('cells.label',{column:'Other system',changes:{A_2:'immune',B_2:'immune',A_1:'epi'},value_type:'text'});await h.run(h.afterStore);
 $('subset').value='predicted_class';$('subset').dispatchEvent(new Event('change'));await wait(()=>!h.busy);
 $('subset-value').value='"Immune"';$('subset-value').dispatchEvent(new Event('change'));await wait(()=>!h.busy);
 stage='zoom kept';await click('zoom-in');const zoomed=h.engine.read().view.panels.map(p=>p.region);
 $('subset').value='Other system';$('subset').dispatchEvent(new Event('change'));await wait(()=>!h.busy);
 check($('subset-value').value==='"immune"','Switching category lost the matching subset value: '+$('subset-value').value);
 check(DASV.contracts.equal(h.engine.read().view.panels.map(p=>p.region),zoomed),'Changing a setting reset the zoom');
 stage='auto apply';const gain=h.slots[0].gain;gain.value='2.5';gain.dispatchEvent(new Event('input'));
 await new Promise(r=>setTimeout(r,1000));check(h.engine.read().view.definition.panels[0].slots[0].gain===1,'Image controls applied before the 2 s pause');
 await new Promise(r=>setTimeout(r,1600));await wait(()=>!h.busy);
 check(h.engine.read().view.definition.panels.every(p=>p.slots[0].gain===2.5),'Image controls were not applied after 2 s');
 check(DASV.contracts.equal(h.engine.read().view.panels.map(p=>p.region),zoomed),'Auto-apply reset the zoom');
 """)

    def test_threshold_saved_outline_toggles_layer_under_preview(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.app(Path(tmp),'threshold',r"""
 check(document.querySelectorAll('#plots canvas').length===2,'Scatter and histogram canvases missing');
 $('threshold').value=0;await click('memory');
 const box=document.querySelector('#threshold-table input[type=checkbox]');check(box,'Saved marker has no outline toggle');
 box.checked=true;box.dispatchEvent(new Event('change'));await wait(()=>!h.busy);
 let layers=h.engine.read().view.definition.panels[0].highlight;
 check(Array.isArray(layers)&&layers.length===2&&layers.every(l=>l.style==='outline')&&layers[1].color==='#79e2b3','Saved outline not layered under the preview: '+JSON.stringify(layers));
 box.checked=false;box.dispatchEvent(new Event('change'));await wait(()=>!h.busy);
 layers=h.engine.read().view.definition.panels[0].highlight;check(layers.length===1&&h.engine.snapshot().selections.length===1,'Hidden saved outline kept its layer or pin');
 """)

    def test_roi_batches_are_included_in_download_fallback_before_save(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.app(Path(tmp),'roi',r"""
 let blob;URL.createObjectURL=b=>{blob=b;return 'blob:test';};URL.revokeObjectURL=()=>{};HTMLAnchorElement.prototype.click=function(){};
 await click('draw');for(const point of [[-1,-1],[2,-1],[2,2],[-1,2]])h.vertex(null,point,100);
 await click('finish');$('roi-column').value='Test ROI';$('roi-label').value='selected';await click('submit');await click('mail');
 const rows=DASV.app.parseCSV(await blob.text());check(rows.some(r=>r[0]==='Test ROI'&&r[1]==='A_1'&&r[2]==='selected'),'ROI mail exported no local batches');
 const before=h.engine.pending().length;await click('export');check(h.engine.pending().length===before&&JSON.parse(await blob.text()).records.length===before,'Native export duplicated/lost ROI edits');
 """)

    def test_scatter_histogram_uses_all_x_even_when_y_is_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle,_=fixture(Path(tmp))
            result=self.probe({'bundle':bundle['index'],'root':(Path(bundle['out'])/'index.json').as_uri()},r"""
 const engine=DASV.createSession(INPUT.bundle.context,{columns:INPUT.bundle.columns,scenes:INPUT.bundle.scenes,columnRoot:INPUT.root});
 let r=await engine.do('cells.label',{column:'Context',changes:{A_1:1},value_type:'number'},{operation:'y'});check(r.ok,r.error);
 r=await engine.do('columns.scatter',{scene:'A',x:'Signal',y:'Context'},{operation:'scatter'});check(r.ok,r.error);
 check(r.result.paired===1&&r.result.histogram_total===2&&r.result.counts.reduce((a,b)=>a+b,0)===2,'Missing Y removed cells from X histogram');
 r=await engine.do('cells.label',{column:'NoPairedY',changes:{A_3:1},value_type:'number'},{operation:'y2'});check(r.ok,r.error);
 r=await engine.do('columns.scatter',{scene:'A',x:'Signal',y:'NoPairedY'},{operation:'scatter2'});check(r.ok,r.error);check(r.result.paired===0&&r.result.bounds&&r.result.histogram_total===2,'All missing Y hid the X histogram');
 output.textContent=JSON.stringify({passed:true});
 """)
            self.assertTrue(result.get('passed'),result)


if __name__=='__main__':unittest.main()
