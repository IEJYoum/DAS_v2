"""Real-canvas parity and bounded shared grayscale-plane cache regressions."""
import unittest

import test_viewer_engine_browser as browsers


SETUP = r"""
const payloads = new Map(), bitmaps = new Map();
let serial = 0, reads = 0, failKey = null, gate = null;
const publish = value => {
  const sha256 = (++serial).toString(16).padStart(64, '0');
  payloads.set(sha256, value); return {path:'assets/'+sha256+'.js',sha256};
};
const makeSource = (seed, width=33, height=25) => {
  const levels = [];
  for(let scale=1;scale<=4;scale*=2){
    const size=[Math.ceil(width/scale),Math.ceil(height/scale)], tiles=[];
    for(let ty=0;ty<Math.ceil(size[1]/16);ty++)for(let tx=0;tx<Math.ceil(size[0]/16);tx++){
      const canvas=document.createElement('canvas');
      canvas.width=Math.min(16,size[0]-tx*16);canvas.height=Math.min(16,size[1]-ty*16);
      const ctx=canvas.getContext('2d'), image=ctx.createImageData(canvas.width,canvas.height);
      for(let y=0;y<canvas.height;y++)for(let x=0;x<canvas.width;x++){
        const n=(tx*16+x)*17+(ty*16+y)*31+seed*23;
        image.data.set([n%256,(n*3)%256,(n*7)%256,[0,64,128,255][n%4]],(y*canvas.width+x)*4);
      }
      ctx.putImageData(image,0,0);
      const ref=publish({contract:'dasv.tile',version:1,size:[canvas.width,canvas.height],data:canvas.toDataURL()});
      tiles.push(ref.sha256);bitmaps.set(ref.sha256,canvas);
    }
    levels.push({scale,size,tiles});
  }
  return publish({contract:'dasv.pyramid',version:1,size:[width,height],tile_size:16,levels});
};
const red=makeSource(1),green=makeSource(2),replacement=makeSource(3);
const scenes={A:{size:[33,25],channels:{Red:red,Green:green}},B:{size:[33,25],channels:{Red:red}}};
const context={scenes:{A:[],B:[]}};
DASV.files.read=async ref=>{
  reads++;if(gate)await gate;
  if(ref.sha256===failKey)throw new Error('injected load failure');
  if(!payloads.has(ref.sha256))throw new Error('missing test asset');
  return JSON.stringify(payloads.get(ref.sha256));
};
const renderer=DASV.render.create(context,scenes);
const slot=(channel='Red',color='#c07f31',gain=1.37)=>({channel,color,gain});
const panel=(extra={})=>({id:'main',scene:'A',region:'full',size:[63,57],slots:[slot()],overlay:null,...extra});
const render=p=>renderer.renderPanel(p,[]);
const pixels=canvas=>canvas.getContext('2d').getImageData(0,0,canvas.width,canvas.height).data;
const equalPixels=(a,b,message)=>{
  const x=pixels(a),y=pixels(b);check(x.length===y.length,message+' size');
  for(let i=0;i<x.length;i++)check(x[i]===y[i],message+' byte '+i+': '+x[i]+' != '+y[i]);
};
const rejects=async(fn,message)=>{
  let failed=false;try{await fn();}catch(e){failed=true;check(String(e).includes(message),'Wrong error: '+e);}
  check(failed,'Expected failure: '+message);
};
// Independent copy of the original draw/read-red/Float32 accumulation formula.
const legacy=async input=>{
  const spec={...input,region:input.region==='full'?[0,0,...scenes[input.scene].size]:input.region};
  const scene=scenes[spec.scene],t=DASV.render.camera(spec.region,spec.size),[W,H]=spec.size;
  const canvas=document.createElement('canvas');canvas.width=W;canvas.height=H;
  const target=canvas.getContext('2d',{willReadFrequently:true}),enabled=spec.slots.filter(s=>s.channel!==null&&s.gain!==0);
  const buffer=enabled.length?new Float32Array(W*H*3):null,levels=[];let tileCount=0;
  const layer=document.createElement('canvas');layer.width=W;layer.height=H;const ctx=layer.getContext('2d',{willReadFrequently:true});
  for(const slot of enabled){
    const image=payloads.get(scene.channels[slot.channel].sha256);
    const level=image.levels.filter(l=>l.scale<=1/t.scale).at(-1)||image.levels[0];
    levels.push({channel:slot.channel,scale:level.scale});
    ctx.setTransform(1,0,0,1,0,0);ctx.clearRect(0,0,W,H);ctx.save();
    ctx.setTransform(t.scale,0,0,t.scale,t.x,t.y);
    ctx.beginPath();ctx.rect(...spec.region);ctx.clip();ctx.beginPath();ctx.rect(0,0,...scene.size);ctx.clip();
    const [x,y,w,h]=spec.region,s=image.tile_size*level.scale,nx=Math.ceil(level.size[0]/16),ny=Math.ceil(level.size[1]/16);
    for(let ty=Math.max(0,Math.floor(y/s));ty<Math.min(ny,Math.ceil((y+h)/s));ty++)for(let tx=Math.max(0,Math.floor(x/s));tx<Math.min(nx,Math.ceil((x+w)/s));tx++){
      const key=level.tiles[ty*nx+tx];let bitmap=bitmaps.get(key);
      if(!(bitmap instanceof Image)){
        bitmap=new Image();bitmap.src=payloads.get(key).data;await bitmap.decode();bitmaps.set(key,bitmap);
      }
      ctx.drawImage(bitmap,tx*s,ty*s,bitmap.width*level.scale,bitmap.height*level.scale);tileCount++;
    }
    ctx.restore();const raw=ctx.getImageData(0,0,W,H).data,rgb=DASV.render.color(slot.color);
    for(let i=0;i<W*H;i++){const value=Math.min(255,raw[i*4]*slot.gain);for(let c=0;c<3;c++)buffer[i*3+c]+=value*rgb[c]/255;}
  }
  if(buffer){
    const image=target.createImageData(W,H);
    for(let i=0;i<W*H;i++){for(let c=0;c<3;c++)image.data[i*4+c]=Math.min(255,Math.round(buffer[i*3+c]));image.data[i*4+3]=255;}
    target.putImageData(image,0,0);
  }else{target.fillStyle='#000000';target.fillRect(0,0,W,H);}
  return {canvas,levels,tileCount};
};
"""


@unittest.skipUnless(browsers.BROWSER, "Chromium required for channel cache tests")
class ChannelCacheTests(unittest.TestCase):
    def probe(self, script, data=None):
        return browsers.BrowserCoreTests().probe(data or {}, SETUP + script + r"""
output.textContent=JSON.stringify({passed:true});
""")

    def test_all_pixels_match_legacy_formula_and_metadata(self):
        self.probe(r"""
const cases=[
  panel({slots:[slot('Red','#d79313',0.503),slot('Green','#f1e7ad',2.719)]}),
  panel({region:[-4.25,-2.5,40.75,31.125],size:[77,63],slots:[slot('Red','#ffffff',100),slot('Green','#ffffff',0.017)]}),
  panel({region:[3.125,4.75,12.5,8.125],size:[71,83]}),
  panel({size:[28,26],slots:[slot('Red','#22ff75',1),slot('Green','#fa8137',0.333)]}),
  panel({region:[100,-50,10,11],size:[37,43]}),
  panel({slots:[slot(null),slot('Green','#abcdef',0)]}),panel({slots:[]}),
  panel({slots:Array.from({length:16},(_,i)=>slot('C'+i,'#8f9fad',0.501+i/13))})
];
for(let i=0;i<16;i++)scenes.A.channels['C'+i]=i%2?red:green;
for(const input of cases){
  const actual=await render(input),expected=await legacy(input);
  equalPixels(actual.canvas,expected.canvas,'legacy parity');
  check(DASV.contracts.equal(actual.meta.lod,expected.levels),'LOD changed');
  check(actual.meta.tiles===expected.tileCount,'Tile metadata changed');
  const data=pixels(actual.canvas);check(data[0]===0&&data[1]===0&&data[2]===0&&data[3]===255,'Padding not opaque black');
}
check((await render(cases[3])).meta.lod.every(l=>l.scale===4),'Reduced LOD not exercised');
""")

    def test_color_gain_visibility_and_panel_ids_share_planes(self):
        self.probe(r"""
const first=panel({slots:[slot(),slot('Green')]});await render(first);
const initial=renderer.stats(),beforeReads=reads;
check(initial.planes===2&&initial.plane_bytes===2*63*57,'Planes are not one byte per pixel');
check(initial.plane_byte_limit===16777216&&initial.plane_limit===128,'Unexpected bounds');
for(const change of [
  {slots:[slot('Red','#1200ff',2.731),slot('Green','#00ff00',0.019)]},
  {slots:[slot(null),slot('Green','#ff00cc',100)]},
  {slots:[slot('Red','#1200ff',0),slot('Green')]},
  {id:'roi',slots:[slot('Green'),slot()]},
  {id:'thresh',slots:[slot(),slot('Green')]},
]){
  const input={...first,...change};equalPixels((await render(input)).canvas,(await legacy(input)).canvas,'recomposition');
}
check(renderer.stats().plane_builds===2&&reads===beforeReads,'Recomposition rebuilt/read planes');
check(renderer.stats().plane_hits>=8,'Shared plane hits missing');
const snapshot=renderer.stats();await render({...first,id:'thresh'});
check(renderer.stats().base_hits===snapshot.base_hits+1,'Finished base not reused');
check(renderer.stats().tile_limit===96&&renderer.stats().base_pixel_limit===16777216,'Existing bounds changed');
""")

    def test_camera_size_scene_and_prepared_ref_invalidate_both_caches(self):
        self.probe(r"""
await render(panel());
for(const input of [panel({region:[0.1,0,33,25]}),panel({size:[64,57]}),panel({scene:'B'})]){
  const before=renderer.stats().plane_builds;
  equalPixels((await render(input)).canvas,(await legacy(input)).canvas,'invalidation');
  check(renderer.stats().plane_builds===before+1,'Camera/size/scene reused wrong plane');
}
await render(panel());let before=renderer.stats().plane_builds;
scenes.A.channels.Red=replacement;
const replaced=await render(panel());
equalPixels(replaced.canvas,(await legacy(panel())).canvas,'source replacement');
check(renderer.stats().plane_builds===before+1,'Base or plane hid changed source');
check(replaced.meta.channels[0].provenance.sha256===replacement.sha256,'Stale provenance');
scenes.A.channels.Red={...replacement,path:'other/identical-content.js'};
await render(panel());check(renderer.stats().plane_builds===before+2,'Exact ref not keyed');
scenes.A.size=[34,25];
await rejects(()=>render(panel()),'channel/scene grid mismatch');
scenes.A.size=[33,25];await render(panel());
""")

    def test_disabled_missing_channels_and_validation_are_unchanged(self):
        self.probe(r"""
const bad=publish({contract:'dasv.pyramid',version:99});scenes.A.channels.Bad=bad;
const disabled=panel({slots:[slot('Bad','#ffffff',0),slot(null)]});
equalPixels((await render(disabled)).canvas,(await legacy(disabled)).canvas,'disabled black');
check(reads===0&&renderer.stats().plane_builds===0,'Disabled channel was loaded');
for(const [input,error] of [
  [panel({slots:[slot('Missing','#ffffff',0)]}),'unknown/duplicate'],
  [panel({slots:[slot(),slot()]}),'unknown/duplicate'],
  [panel({slots:[slot(null,'bad',0)]}),'color must'],
  [panel({slots:[slot(null,'#000000',101)]}),'gain must'],
  [panel({slots:[slot(null,'#000000',NaN)]}),'gain must'],
  [panel({size:[20,60]}),'invalid native'],[panel({size:[4097,60]}),'invalid native'],
  [panel({slots:[{...slot(),visible:false}]}),'channel slot'],
  [panel({slots:Array.from({length:17},()=>slot(null))}),'at most 16']
])await rejects(()=>render(input),error);
check(reads===0&&renderer.stats().plane_builds===0,'Validation performed asset I/O');
await rejects(()=>render(panel({slots:[slot('Bad')]})),'pyramid');
check(renderer.stats().planes===0&&renderer.stats().plane_inflight===0,'Failed pyramid poisoned cache');
payloads.set(bad.sha256,payloads.get(red.sha256));
await render(panel({slots:[slot('Bad')]}));check(renderer.stats().planes===1,'Failed pyramid could not retry');
""")

    def test_entry_lru_and_byte_budget_eviction(self):
        self.probe(r"""
const at=i=>panel({region:[i/1000,0,33,25],size:[25,25]});
for(let i=0;i<128;i++)await render(at(i));
check(renderer.stats().planes===128&&renderer.stats().plane_bytes===128*625,'Entry bound accounting');
await render(at(0));await render(at(128));
let before=renderer.stats().plane_builds;await render(at(0));
check(renderer.stats().plane_builds===before,'Recently used plane was evicted');
await render(at(1));check(renderer.stats().plane_builds===before+1,'Least recently used plane survived');
const big=DASV.render.create(context,scenes);
for(let i=0;i<17;i++){
  await big.renderPanel(panel({region:[i/1000,0,33,25],size:[1024,1024]}),[]);
  check(big.stats().plane_bytes<=big.stats().plane_byte_limit,'Byte bound exceeded');
  check(big.stats().base_pixels<=16777216&&big.stats().tiles<=96,'Existing cache bound exceeded');
}
check(big.stats().planes===16&&big.stats().plane_bytes===16777216,'Byte eviction did not retain exact budget');
before=big.stats().plane_builds;
await big.renderPanel(panel({region:[0,0,33,25],size:[1024,1024]}),[]);
check(big.stats().plane_builds===before+1,'Byte-evicted plane did not rebuild');
""")

    def test_oversized_plane_is_returned_but_not_retained(self):
        # Valid output sizes cannot exceed the production 16 MiB plane budget.
        # Lower only that constant to exercise the otherwise unreachable guard.
        source = (browsers.ENGINE / "render.js").read_text(encoding="utf-8")
        self.assertIn("planeByteLimit=16777216", source)
        self.probe(r"""
Function(INPUT.source)();
const tiny=DASV.render.create(context,scenes);
await tiny.renderPanel(panel({size:[21,21]}),[]);
check(tiny.stats().plane_bytes===441,'Small entry missing');
for(let i=0;i<2;i++){
  const input=panel({id:'oversized',size:[25,25],slots:[slot('Red','#abcdef',1+i)]});
  equalPixels((await tiny.renderPanel(input,[])).canvas,(await legacy(input)).canvas,'oversized output');
  check(tiny.stats().planes===1&&tiny.stats().plane_bytes===441,'Oversized entry was retained or evicted useful entry');
}
check(tiny.stats().plane_builds===3,'Oversized entry was cached');
""", {"source": source.replace("planeByteLimit=16777216", "planeByteLimit=512", 1)})

    def test_concurrent_deduplication_bounded_flights_and_failed_tile_retry(self):
        self.probe(r"""
let release;gate=new Promise(resolve=>{release=resolve;});
const inputs=Array.from({length:24},(_,i)=>panel({id:'parallel'+i,region:[i%12/100,0,33,25]}));
const jobs=inputs.map(render);
await Promise.resolve();
check(renderer.stats().plane_inflight===renderer.stats().plane_inflight_limit,'Flights are not bounded');
check(renderer.stats().plane_inflight<=6,'Too many live plane builds');
gate=null;release();const results=await Promise.all(jobs);
check(renderer.stats().plane_builds===12&&renderer.stats().planes===12,'Concurrent planes not deduplicated');
check(renderer.stats().plane_inflight===0,'Flights leaked after success');
for(let i=0;i<results.length;i++)equalPixels(results[i].canvas,(await legacy(inputs[i])).canvas,'concurrent output');
const broken=makeSource(7);scenes.A.channels.Broken=broken;
failKey=payloads.get(broken.sha256).levels[0].tiles[0];
const bad=panel({id:'failed',slots:[slot('Broken')]});
const failures=await Promise.allSettled(Array.from({length:10},()=>render(bad)));
check(failures.every(r=>r.status==='rejected'&&String(r.reason).includes('injected load failure')),'Shared failure not propagated');
check(renderer.stats().plane_builds===13&&renderer.stats().planes===12&&renderer.stats().plane_inflight===0,'Failure cached/leaked or built twice');
failKey=null;
equalPixels((await render(bad)).canvas,(await legacy(bad)).canvas,'retry');
check(renderer.stats().plane_builds===14&&renderer.stats().planes===13,'Failure poisoned retry');
""")


if __name__ == "__main__":
    unittest.main()
