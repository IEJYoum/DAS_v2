from pathlib import Path
import tempfile
import unittest

import test_viewer_engine_browser as browser_tests
from test_viewer_engine_render import fixture,panel
from viewer.browser import run_html


@unittest.skipUnless(browser_tests.BROWSER,'Chromium is required for interaction tests')
class InteractionTests(unittest.TestCase):
    probe=browser_tests.BrowserCoreTests.probe

    def test_bounded_tile_loading_base_reuse_and_unchanged_panels(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle,_=fixture(Path(tmp),large=True)
            result=self.probe({'bundle':bundle['index'],'root':(Path(bundle['out'])/'index.json').as_uri(),'panel':panel({'column':'predicted_class','opacity':1},size=[120,80])},r"""
 const original=DASV.files.read;let active=0,peak=0,reads=0;
 DASV.files.read=async(...args)=>{active++;reads++;peak=Math.max(peak,active);try{await new Promise(r=>setTimeout(r,5));return await original(...args);}finally{active--;}};
 const engine=DASV.createSession(INPUT.bundle.context,{columns:INPUT.bundle.columns,scenes:INPUT.bundle.scenes,columnRoot:INPUT.root});
 const first=INPUT.panel,second={...structuredClone(first),id:'other',region:[0,0,4,4]};
 const a=await engine.do('view.set',{panels:[first,second],columns:2},{operation:'first'});check(a.ok,a.error);
 check(peak>1&&peak<=6,'Tile reads not bounded/concurrent: '+peak);
 const canvases=[engine.canvas('main'),engine.canvas('other')],before=reads,builds=a.result.assets.base_builds;
 const b=await engine.do('view.set',{panels:[first,second],columns:2},{operation:'same'});check(b.ok,b.error);
 check(engine.canvas('main')===canvases[0]&&engine.canvas('other')===canvases[1]&&reads===before,'Unchanged view repainted/reloaded panels');
 const changed={...first,overlay:{...first.overlay,opacity:.5}};
 const c=await engine.do('view.set',{panels:[changed,second],columns:2},{operation:'overlay'});check(c.ok,c.error);
 check(c.result.assets.base_builds===builds&&c.result.assets.base_hits===1,'Overlay update recomposed image channels');
 check(engine.canvas('other')===canvases[1]&&reads===before,'Unchanged panel was recreated');
 const fresh=DASV.createSession(INPUT.bundle.context,{columns:INPUT.bundle.columns,scenes:INPUT.bundle.scenes,columnRoot:INPUT.root});
 check((await fresh.do('view.set',{panels:[changed],columns:1},{operation:'fresh'})).ok,'Fresh comparison failed');
 const pixels=canvas=>Array.from(canvas.getContext('2d').getImageData(0,0,canvas.width,canvas.height).data);
 check(DASV.contracts.equal(pixels(fresh.canvas('main')),pixels(engine.canvas('main'))),'Cached base changed rendered pixels');
 check(c.result.assets.base_pixels<=c.result.assets.base_pixel_limit,'Base cache exceeded its pixel budget');
 output.textContent=JSON.stringify({passed:true});
""")
            self.assertTrue(result['passed'])

    def test_capture_refuses_unsettled_preview_and_settle_uses_exact_native_region(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle,_=fixture(Path(tmp))
            result=self.probe({'bundle':bundle['index'],'root':(Path(bundle['out'])/'index.json').as_uri(),'panel':panel()},r"""
 const engine=DASV.createSession(INPUT.bundle.context,{columns:INPUT.bundle.columns,scenes:INPUT.bundle.scenes,columnRoot:INPUT.root});
 const v=await engine.do('view.set',{panels:[INPUT.panel],columns:1},{operation:'view'});check(v.ok,v.error);
 const region=[.125,.25,2.5,2.75];engine.preview('main',region);
 check(!engine.read().view.ready&&engine.read().view.previewing,'Preview falsely reported ready');
 check(!(await engine.do('view.capture',{panel:'main',token:v.result.token},{operation:'early'})).ok,'Captured stale pixels during preview');
 check(DASV.contracts.equal(engine.snapshot().view.panels[0].region,[0,0,4,4]),'Transient preview leaked into canonical snapshot');
 const settled=await engine.do('view.set',{panels:[{...INPUT.panel,region}],columns:1},{operation:'settle'});check(settled.ok,settled.error);
 check(settled.result.ready&&!settled.result.previewing&&DASV.contracts.equal(settled.result.panels[0].region,region),'Settled camera differs');
 check((await engine.do('view.capture',{panel:'main',token:settled.result.token},{operation:'capture'})).ok,'Settled capture failed');
 output.textContent=JSON.stringify({passed:true});
""")
            self.assertTrue(result['passed'])

    def test_ui_coalesces_wheel_previews_drag_and_roi_coordinates_without_rebuilding_panels(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle,_=fixture(Path(tmp),scenes=['A','B']);root=Path(bundle['out'])
            (root/'interaction_test.js').write_text(r"""
 (async()=>{
  const out=document.createElement('pre');out.id='INTERACTION_TEST';document.body.append(out);
  try{
   const $=id=>document.getElementById(id),check=(value,message)=>{if(!value)throw new Error(message);};
   const wait=async test=>{for(let i=0;i<400;i++){if(test())return;await new Promise(r=>setTimeout(r,20));}throw new Error('UI timed out');};
   const click=async id=>{$(id).click();await wait(()=>!$(id).disabled);check(!$('message').textContent.startsWith('Error:'),$('message').textContent);};
   await wait(()=>$('DASV_REVIEW_READY'));
   const figure=$('panels').children[0],other=$('panels').children[1],untouched=other.querySelector('canvas');
   let canvas=figure.querySelector('canvas'),viewport=figure.querySelector('.viewport'),rect=canvas.getBoundingClientRect();
   const original=DASV_SESSION.read().view.panels[0].region.slice(),count=DASV_SESSION.snapshot().history.filter(e=>e.name==='view.set').length;
   const step=Math.exp(-100*.002),wheel=()=>viewport.dispatchEvent(new WheelEvent('wheel',{deltaY:-100,clientX:rect.left+rect.width/2,clientY:rect.top+rect.height/2,bubbles:true,cancelable:true}));
   wheel();wheel();wheel();
   check(DASV_SESSION.read().view.previewing&&canvas.parentElement.style.transform!=='','Wheel did not preview immediately');
   check(DASV_SESSION.snapshot().history.filter(e=>e.name==='view.set').length===count,'Wheel events caused immediate full renders');
   check(!(await DASV_SESSION.do('view.capture',{panel:'all'},{operation:'during-preview'})).ok,'Agent captured unsettled UI');
   await wait(()=>!DASV_SESSION.read().view.previewing&&!$('apply').disabled);
   let state=DASV_SESSION.read().view;
   check(Math.abs(state.panels[0].region[2]-original[2]*step**3)<1e-9,'Wheel burst lost camera updates');
   check(DASV_SESSION.snapshot().history.filter(e=>e.name==='view.set').length===count+1,'Wheel burst was not coalesced');
   check($('panels').children[0]===figure&&$('panels').children[1]===other&&other.querySelector('canvas')===untouched,'Gesture rebuilt unaffected DOM/canvas');
   const otherRect=untouched.getBoundingClientRect(),otherWidth=state.panels[1].region[2];wheel();
   other.querySelector('.viewport').dispatchEvent(new WheelEvent('wheel',{deltaY:-100,clientX:otherRect.left+otherRect.width/2,clientY:otherRect.top+otherRect.height/2,bubbles:true,cancelable:true}));
   check(Object.keys(DASV_SESSION.read().view.preview_regions).length===2,'Moving across panels dropped one pending gesture');
   await wait(()=>!DASV_SESSION.read().view.previewing&&!$('apply').disabled);state=DASV_SESSION.read().view;
   check(Math.abs(state.panels[1].region[2]-otherWidth*step)<1e-9,'Second panel gesture was not committed');
   canvas=figure.querySelector('canvas');rect=canvas.getBoundingClientRect();const before=state.panels[0],camera=DASV.render.camera(before.region,before.size),x=rect.left+rect.width/2,y=rect.top+rect.height/2;
   viewport.dispatchEvent(new PointerEvent('pointerdown',{clientX:x,clientY:y,button:0,pointerId:7,bubbles:true}));
   viewport.dispatchEvent(new PointerEvent('pointermove',{clientX:x+20,clientY:y+10,button:0,pointerId:7,bubbles:true}));
   check(DASV_SESSION.read().view.previewing&&canvas.parentElement.style.transform!=='','Drag waited until release to display movement');
   viewport.dispatchEvent(new PointerEvent('pointerup',{clientX:x+20,clientY:y+10,button:0,pointerId:7,bubbles:true}));
   await wait(()=>!DASV_SESSION.read().view.previewing&&!$('apply').disabled);
   state=DASV_SESSION.read().view;
   // UI pans are clamped so the image stays on screen.
   const W=DASV_BUNDLE.scenes[before.scene].size[0],dragged=Math.min(Math.max(before.region[0]-20*canvas.width/rect.width/camera.scale,0),W-before.region[2]);
   check(Math.abs(state.panels[0].region[0]-dragged)<1e-8,'Drag changed native coordinate mapping');
   figure.querySelector('figcaption button').click();await wait(()=>!$('apply').disabled);
   canvas=figure.querySelector('canvas');viewport=figure.querySelector('.viewport');rect=canvas.getBoundingClientRect();wheel();
   await click('draw');check(!DASV_SESSION.read().view.previewing,'ROI drawing started before camera settled');
   const p=DASV_SESSION.read().view.panels[0],r=p.region,t=DASV.render.camera(r,p.size);canvas=figure.querySelector('canvas');rect=canvas.getBoundingClientRect();
   const points=[[r[0]+r[2]*.2,r[1]+r[3]*.2],[r[0]+r[2]*.8,r[1]+r[3]*.2],[r[0]+r[2]*.5,r[1]+r[3]*.8]];
   for(const point of points){const screen=t.toScreen(...point);viewport.dispatchEvent(new PointerEvent('pointerdown',{clientX:rect.left+screen[0]*rect.width/canvas.width,clientY:rect.top+screen[1]*rect.height/canvas.height,button:0,bubbles:true}));}
   await click('finish');const actual=DASV_SESSION.read().selections[0].polygon;
   check(actual.every((p,i)=>p.every((v,j)=>Math.abs(v-points[i][j])<1e-8)),'ROI coordinates drifted after preview/drag');
   out.textContent=JSON.stringify({passed:true});
  }catch(e){out.textContent=JSON.stringify({error:e.message});}
 })();
""",encoding='utf-8')
            page=root/'index.html';page.write_text(page.read_text(encoding='utf-8')+'<script src="interaction_test.js"></script>',encoding='utf-8')
            result=run_html(page,'INTERACTION_TEST',browser=browser_tests.BROWSER)
            self.assertTrue(result.get('passed'),result)
