import base64
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image

import test_viewer_engine_browser as browser_tests
from viewer.build import build_bundle,display_pixels
from viewer.columns import build_table_bundle
from viewer.geometry import encode_mask,unpack_runs,cell_runs
from viewer.import_records import accept_export
from viewer.pilot import execute
from viewer.render_build import package_bundle
from test_viewer_engine_columns import triplet,REQUESTED
from viewer.records import load_store
from viewer.browser import run_html


def fixture(root,large=False,scenes=None):
    scenes=scenes or ['A']
    tables=build_table_bundle(triplet(root),scenes,REQUESTED,dataset='render',cache_root=root/'cache',out=root/'tables')
    context=tables['index']['context'];shape=(33,65) if large else (4,4)
    mask=np.zeros(shape,dtype=np.uint32);mask[:2,:2]=1;mask[2:4,2:4]=2;mask[3,:2]=3
    red=np.zeros(shape,dtype=np.uint8);red[:2,:2]=255
    green=np.zeros(shape,dtype=np.uint8);green[2:4,2:4]=255
    for name,array in [('mask',mask),('Red',red),('Green',green)]:Image.fromarray(array).save(root/(name+'.tif'))
    sources={scene:{'mask':root/'mask.tif','channels':{c:root/(c+'.tif') for c in ('Red','Green')},'labels':dict(zip(context['scenes'][scene],[1,2,3]))} for scene in scenes}
    assets=build_bundle(context,sources,{'scenes':scenes,'channels':['Red','Green']},root/'cache',root/'prepared')
    packaged=package_bundle(assets['out'],table_bundle=tables['out'],cache_root=root/'cache',out=root/'review',tile_size=16)
    return packaged,mask


def panel(overlay=None,region='full',size=None):
    return {'id':'main','scene':'A','region':region,'size':size or [60,60],
            'slots':[{'channel':'Red','color':'#ff0000','gain':1},{'channel':'Green','color':'#00ff00','gain':1},{'channel':None,'color':'#0000ff','gain':1}],
            'overlay':overlay}


class GeometryRunTests(unittest.TestCase):
    def test_packaging_refuses_changed_prepared_pixels(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);bundle,_=fixture(root)
            index=json.loads((root/'prepared/index.json').read_text())
            path=root/'prepared'/index['scenes']['A']['channels']['Red']
            Image.fromarray(np.zeros((4,4),dtype=np.uint8)).save(path)
            with self.assertRaisesRegex(ValueError,'prepared asset changed'):
                package_bundle(root/'prepared',table_bundle=root/'tables',cache_root=root/'cache',out=root/'bad')
            self.assertFalse((root/'bad').exists())
    def test_rare_positive_signal_is_not_erased_by_zero_percentile(self):
        image=np.zeros((100,100),dtype=np.uint16);image[50,50]=100
        self.assertEqual(display_pixels(image)[50,50],255)
        self.assertFalse(display_pixels(np.zeros((5,5))).any())
    def test_cell_runs_reconstruct_holes_islands_and_reject_overlap_without_raster(self):
        masks=[np.array([[1,1,1],[1,0,1],[1,1,1]],dtype=np.uint32),np.array([[1,0,1],[0,2,0]],dtype=np.uint32)]
        for mask in masks:
            geometry=encode_mask(mask);runs=unpack_runs(geometry);restored=np.zeros_like(mask)
            for label in geometry['labels']:
                for y,x0,x1 in cell_runs(geometry,runs,label):restored[y,x0:x1]=label
            np.testing.assert_array_equal(restored,mask)
            with self.assertRaises(ValueError):cell_runs(geometry,runs,999)


@unittest.skipUnless(browser_tests.BROWSER,'Chromium is required for render tests')
class RenderTests(unittest.TestCase):
    probe=browser_tests.BrowserCoreTests.probe

    def test_slide_scene_is_authoritative_despite_misleading_ids_and_repeated_mask_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);scenes=['Slide 01_ROI-1','Slide 02_ROI-1'];ids=['wrong_scene_999','unrelated-index'];paths={}
            tables={
                'obs':[['','slide_scene','Category'],[ids[0],scenes[0],'First'],[ids[1],scenes[1],'Second']],
                'df':[['','Signal'],[ids[0],2],[ids[1],8]],
                'dfxy':[['','X','Y'],[ids[0],1000,1000],[ids[1],-1000,-1000]],
            }
            for name,rows in tables.items():
                paths[name]=root/(name+'.csv')
                with paths[name].open('w',encoding='utf-8',newline='') as stream:csv.writer(stream).writerows(rows)
            prepared_tables=build_table_bundle(paths,scenes,[{'table':'obs','name':'Category','value_type':'text'}],dataset='exact-scenes',cache_root=root/'cache',out=root/'tables')
            context=prepared_tables['index']['context'];self.assertEqual(context['scenes'],dict(zip(scenes,[[ids[0]],[ids[1]]])))
            sources={}
            for i,scene in enumerate(scenes):
                mask=np.zeros((4,4),dtype=np.uint32);mask[i*2:i*2+2,i*2:i*2+2]=7
                mask_path=root/('arbitrary-mask-'+str(i)+'.tif');image_path=root/('arbitrary-image-'+str(i)+'.tif')
                Image.fromarray(mask).save(mask_path);Image.fromarray(np.ones((4,4),dtype=np.uint8)).save(image_path)
                sources[scene]={'mask':mask_path,'channels':{'DNA':image_path},'labels':{ids[i]:7}}
            assets=build_bundle(context,sources,{'scenes':scenes,'channels':['DNA']},root/'cache',root/'prepared')
            bundle=package_bundle(assets['out'],table_bundle=prepared_tables['out'],cache_root=root/'cache',out=root/'review')
            result=self.probe({'bundle':bundle['index'],'root':(Path(bundle['out'])/'index.json').as_uri(),'scenes':scenes,'ids':ids},r"""
 const engine=DASV.createSession(INPUT.bundle.context,{columns:INPUT.bundle.columns,scenes:INPUT.bundle.scenes,columnRoot:INPUT.root});
 const panels=INPUT.scenes.map((scene,i)=>({id:'panel'+i,scene,region:'full',size:[60,60],slots:[],overlay:{column:'Category',opacity:1,colors:[{value:'First',color:'#ff0000'},{value:'Second',color:'#00ff00'}]}}));
 const rendered=await engine.do('view.set',{panels,columns:2},{operation:'view'});check(rendered.ok,rendered.error);
 const pixel=(id,x,y)=>Array.from(engine.canvas(id).getContext('2d').getImageData(x,y,1,1).data);
 check(DASV.contracts.equal(pixel('panel0',15,15),[255,0,0,255])&&DASV.contracts.equal(pixel('panel1',45,45),[0,255,0,255]),'Mask labels or annotations crossed scene identities');
 const pin=await engine.do('cells.select',{scope:[INPUT.scenes[0]],predicate:'all',polygon:[[-1,-1],[5,-1],[5,5],[-1,5]]},{operation:'roi'});check(pin.ok,pin.error);
 check(DASV.contracts.equal(pin.result.obs,[INPUT.ids[0]]),'ROI inferred scene from obs index / included other scene label 7');
 const edit=await engine.do('cells.label',{column:'Manual',selection:'roi',value:'selected',value_type:'text'},{operation:'label'});check(edit.ok,edit.error);
 check(DASV.contracts.equal(engine.pending()[0].changes,{[INPUT.ids[0]]:'selected'}),'Annotation leaked across scenes');
 output.textContent=JSON.stringify({passed:true});
""")
            self.assertTrue(result['passed'])

    def test_runs_hits_camera_and_exact_pixels_share_one_canvas(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);bundle,mask=fixture(root)
            data={'bundle':bundle['index'],'root':(Path(bundle['out'])/'index.json').as_uri(),'panel':panel(),'geometry':encode_mask(mask)}
            result=self.probe(data,"""
 const runs=await DASV.geometry.decodeRuns(INPUT.geometry);
 check(!('mask' in runs),'Run access allocated a scene raster');
 for(let y=0;y<runs.height;y++)for(let x=0;x<runs.width;x++)check(DASV.geometry.hit(runs,x+0.5,y+0.5)===INPUT.geometry.labels.find(l=>{
   const cell=DASV.geometry.cell(runs,l);for(let i=0;i<cell.runs.length;i+=3)if(cell.runs[i]===y&&cell.runs[i+1]<=x&&x<cell.runs[i+2])return true;return false;
 })||DASV.geometry.hit(runs,x+0.5,y+0.5)===0,'Hit does not match runs');
 const camera=DASV.render.camera([-1.25,-0.5,6.5,5.5],[80,90]);
 const classes=['B','DC','EPI','MACROPHAGE','MONOCYTE','NEUTROPHIL','NOT_IMMUNE_NOT_EPI','NOT_MYELOID_NOT_LYMPHOID','T'];
 check(new Set(classes.map(DASV.render.categoryColor)).size===classes.length,'Default palette collapsed real classes');
 const point=camera.toScene(...camera.toScreen(2.125,1.75));check(Math.abs(point[0]-2.125)<1e-10&&Math.abs(point[1]-1.75)<1e-10,'Coordinate roundtrip drift');
 const engine=DASV.createSession(INPUT.bundle.context,{columns:INPUT.bundle.columns,scenes:INPUT.bundle.scenes,columnRoot:INPUT.root});
 const view=await engine.do('view.set',{panels:[INPUT.panel],columns:1},{operation:'view'});check(view.ok,view.error);
 const canvas=engine.canvas('main'),ctx=canvas.getContext('2d');
 const pixel=(x,y)=>Array.from(ctx.getImageData(x,y,1,1).data);
 check(DASV.contracts.equal(pixel(15,15),[255,0,0,255]),'Red channel incorrect');
 check(DASV.contracts.equal(pixel(45,45),[0,255,0,255]),'Green channel incorrect');
 check(DASV.contracts.equal(pixel(5,5),[0,0,0,255]),'Viewport padding not black');
 const capture=await engine.do('view.capture',{panel:'main',token:view.result.token},{operation:'capture'});check(capture.ok,capture.error);
 check(engine.captures().capture===canvas.toDataURL('image/png'),'Capture not the same renderPanel output or canvas is tainted');
 check(!JSON.stringify(engine.snapshot()).includes('data:image'),'Bitmap leaked into snapshot/history');
 const over={...INPUT.panel,overlay:{column:'predicted_class',opacity:1}};
 const overlay=await engine.do('view.set',{panels:[over],columns:1},{operation:'overlay'});check(overlay.ok,overlay.error);
 const pixels=engine.canvas('main').getContext('2d');
 check(DASV.contracts.equal(Array.from(pixels.getImageData(15,15,1,1).data),[...DASV.render.color(DASV.render.categoryColor('EPI')),255]),'Cell fill did not match label color');
 check(DASV.contracts.equal(Array.from(pixels.getImageData(15,35,1,1).data),[0,0,0,255]),'Overlay filled background outside segmentation');
 output.textContent=JSON.stringify({passed:true});
""")
            self.assertTrue(result['passed'])

    def test_packaged_human_page_initializes_without_a_permission_grant(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle,_=fixture(Path(tmp))
            result=run_html(Path(bundle['out'])/'index.html','DASV_REVIEW_READY',browser=browser_tests.BROWSER)
            self.assertTrue(result['ok'],result)
            self.assertEqual(len(result['view']['panels']),1)
            self.assertTrue(result['view']['ready'])

    def test_overlay_refresh_branch_safety_lod_and_failed_view_is_atomic(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);bundle,_=fixture(root,large=True)
            data={'bundle':bundle['index'],'root':(Path(bundle['out'])/'index.json').as_uri(),'panel':panel({'column':'predicted_class','opacity':1},size=[40,40])}
            result=self.probe(data,"""
 const engine=DASV.createSession(INPUT.bundle.context,{columns:INPUT.bundle.columns,scenes:INPUT.bundle.scenes,columnRoot:INPUT.root});
 const v=await engine.do('view.set',{panels:[INPUT.panel],columns:1},{operation:'view'});check(v.ok,v.error);
 check(v.result.panels[0].lod.every(l=>l.scale===2),'Whole-scene LOD did not select reduced tiles');
 const token=v.result.token;
 const source=engine.read().columns.find(c=>c.name==='predicted_class');
 const edit=await engine.do('cells.label',{column:source.column,changes:{A_1:'Manual'}},{operation:'edit'});check(edit.ok,edit.error);
 check(engine.read().view.stale,'Annotation update left render falsely current');
 check(!(await engine.do('view.capture',{panel:'main',token},{operation:'stale'})).ok,'Stale capture token accepted');
 const refreshed=await engine.do('view.refresh',{}, {operation:'refresh'});check(refreshed.ok,refreshed.error);check(refreshed.result.token!==token,'Refresh did not pin new revision');
 const bad={...INPUT.panel,scene:'absent'};
 check(!(await engine.do('view.set',{panels:[bad],columns:1},{operation:'bad'})).ok,'Unknown scene rendered');
 check(engine.read().view.token===refreshed.result.token,'Failed view replaced the working view');
 const root=INPUT.bundle.columns.find(c=>c.name==='predicted_class');
 await engine.do('cells.patch',{column:root.column,name:root.name,value_type:'text',parent:root.revision,scope:['A'],changes:{A_2:'Fork'}},{operation:'fork'});
 // The selected edit's own branch still exists and must not retarget to its sibling.
 check((await engine.do('view.refresh',{}, {operation:'same-branch'})).ok,'Unrelated fork hid selected branch');
 const parent=edit.result.revision;
 await engine.do('cells.patch',{column:root.column,name:root.name,value_type:'text',parent,scope:['A'],changes:{A_2:'Left'}},{operation:'left'});
 await engine.do('cells.patch',{column:root.column,name:root.name,value_type:'text',parent,scope:['A'],changes:{A_2:'Right'}},{operation:'right'});
 check(!(await engine.do('view.refresh',{}, {operation:'ambiguous'})).ok,'Forked overlay silently chose a branch');
 const zoom={...INPUT.panel,region:[0,0,4,4],size:[60,60],overlay:null};
 const z=await engine.do('view.set',{panels:[zoom],columns:1},{operation:'zoom'});check(z.ok,z.error);
 check(z.result.panels[0].lod.every(l=>l.scale===1)&&z.result.panels[0].tiles===2,'Zoom loaded the entire native scene');
 output.textContent=JSON.stringify({passed:true});
""")
            self.assertTrue(result['passed'])

    def test_python_capture_restore_and_explicit_export_import(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);bundle,_=fixture(root)
            req={'contract':'dasv.pilot','version':1,'commands':[
                {'name':'view.set','operation':'view','args':{'panels':[panel()],'columns':1}},
                {'name':'view.capture','operation':'capture','args':{'panel':'all'}},
                {'name':'cells.label','operation':'label','args':{'column':'Review','obs':['A_1'],'value':'checked','value_type':'text'}},
                {'name':'store.save','operation':'save','args':{}}]}
            result=execute(req,root/'store',bundle=bundle['out'],session_path=root/'session.json',capture_dir=root/'captures',browser=browser_tests.BROWSER)
            self.assertTrue(result['ok'],result)
            with Image.open(result['captures']['capture']) as image:self.assertEqual(image.size,(60,60))
            restored=execute({'contract':'dasv.pilot','version':1,'commands':[{'name':'view.capture','operation':'restored','args':{'panel':'main'}}]},root/'store',bundle=bundle['out'],session_path=root/'session.json',capture_dir=root/'captures',browser=browser_tests.BROWSER)
            self.assertTrue(restored['ok'],restored)
            self.assertFalse(restored['receipts'])
            exported=self.probe({'context':bundle['index']['context']},"""
 const engine=DASV.createSession(INPUT.context);
 const r=await engine.do('cells.label',{column:'Exported',obs:['A_2'],value:'manual',value_type:'text'},{operation:'exported'});check(r.ok,r.error);
 output.textContent=JSON.stringify({contract:'dasv.export',version:1,dataset:INPUT.context.dataset,records:await Promise.all(engine.pending().map(r=>DASV.records.encode(r,INPUT.context)))});
""")
            path=root/'export.json';path.write_text(json.dumps(exported),encoding='utf-8')
            accepted=accept_export(path,bundle=bundle['out'],store=root/'store');self.assertTrue(accepted['ok'],accepted)
            self.assertEqual(len(load_store(root/'store',bundle['index']['context'])['records']),2)
            self.assertEqual(accept_export(path,bundle=bundle['out'],store=root/'store')['receipts'][0]['status'],'already_written')

    def test_capture_delivery_failure_keeps_save_receipts_and_session(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);bundle,_=fixture(root)
            request={'contract':'dasv.pilot','version':1,'commands':[
                {'name':'view.set','operation':'view','args':{'panels':[panel()],'columns':1}},
                {'name':'cells.label','operation':'label','args':{'column':'Review','obs':['A_1'],'value':'checked','value_type':'text'}},
                {'name':'store.save','operation':'save','args':{}},
                {'name':'view.capture','operation':'capture','args':{'panel':'main'}}]}
            with mock.patch('viewer.sessions.save_image',side_effect=OSError('capture folder offline')):
                result=execute(request,root/'store',bundle=bundle['out'],session_path=root/'session.json',capture_dir=root/'captures',transcript_path=root/'transcript.json',browser=browser_tests.BROWSER)
            self.assertFalse(result['ok']);self.assertFalse(result['snapshot']['pending'])
            self.assertEqual(len(load_store(root/'store',bundle['index']['context'])['records']),1)
            saved=json.loads((root/'session.json').read_text())
            self.assertEqual(saved['history'][2]['result']['status'],'written')
            self.assertEqual(result['errors'][-1]['capture'],'capture')
            transcript=json.loads((root/'transcript.json').read_text())
            self.assertFalse(transcript['entries'][-1]['ok'])
            self.assertIn('capture folder offline',transcript['entries'][-1]['error'])
            self.assertEqual(transcript['images'],{})
