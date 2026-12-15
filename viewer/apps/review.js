(async function(){
  'use strict';
  const bundle=window.DASV_BUNDLE,$=id=>document.getElementById(id),engine=DASV.createSession(bundle.context,{columns:bundle.columns||[],scenes:bundle.scenes});
  window.DASV_SESSION=engine;let sequence=0,busy=false;
  $('dataset').textContent=bundle.context.dataset;
  const option=(value,label)=>{const o=document.createElement('option');o.value=value;o.textContent=label;return o;};
  const selectedScenes=()=>Array.from($('scenes').querySelectorAll('input:checked'),e=>e.value);
  const channelNames=Array.from(new Set(Object.values(bundle.scenes).flatMap(s=>Object.keys(s.channels)))).sort();
  const common=channelNames.filter(name=>Object.values(bundle.scenes).every(s=>Object.prototype.hasOwnProperty.call(s.channels,name)));
  const slots=[];
  for(let i=0;i<4;i++){
    const row=document.createElement('div');row.className='slot';const select=document.createElement('select');select.append(option('','none'));
    for(const name of channelNames) select.append(option(name,name));select.value=common[i]||'';
    const color=document.createElement('input');color.type='color';color.value=['#ff0000','#00ff00','#0000ff','#ffffff'][i];
    const gain=document.createElement('input');gain.type='number';gain.min=0;gain.max=100;gain.step=0.1;gain.value=1;
    const slot={select,color,gain,previous:select.value};
    select.onchange=()=>{if(select.value){const other=slots.find(s=>s.select!==select&&s.select.value===select.value);if(other){other.select.value=slot.previous;other.previous=slot.previous;}}slot.previous=select.value;};
    row.append(select,color,gain);$('slots').append(row);slots.push(slot);
  }
  for(const scene of Object.keys(bundle.context.scenes)){
    const label=document.createElement('label');label.className='scene';const check=document.createElement('input');check.type='checkbox';check.value=scene;check.checked=true;
    label.append(check,document.createTextNode(scene));$('scenes').append(label);
  }
  function columns(){
    const before=$('overlay').value,filter=$('filter').value;for(const id of ['overlay','filter']) $(id).replaceChildren(option('','none'));
    for(const column of engine.read().columns.filter(c=>c.value_type==='text')){
      const value=JSON.stringify({column:column.column,revision:column.revision});
      $('overlay').append(option(value,column.name));$('filter').append(option(value,column.name));
    }
    if(Array.from($('overlay').options).some(o=>o.value===before)) $('overlay').value=before;
    else if(before){const active=engine.snapshot().view.panels[0]?.overlay;if(active)$('overlay').value=JSON.stringify({column:active.column,revision:active.revision});}
    if(Array.from($('filter').options).some(o=>o.value===filter)) $('filter').value=filter;
  }
  async function command(name,args){const r=await engine.do(name,args,{operation:'human-'+(++sequence)+'-'+crypto.randomUUID()});if(!r.ok) throw new Error(r.error);return r.result;}
  function state(){
    const read=engine.read();$('state').textContent=JSON.stringify(read,null,2);$('message').textContent='Panels '+read.view.panels.length+' | pending edits '+read.pending+' | '+(read.view.stale?'STALE: refresh or choose a branch':read.view.token||'no view');
    const grid=$('panels');grid.replaceChildren();grid.style.gridTemplateColumns='repeat('+Math.min(4,Math.max(1,selectedScenes().length))+',minmax(0,1fr))';
    for(const panel of read.view.panels){
      const figure=document.createElement('figure'),caption=document.createElement('figcaption'),canvas=engine.canvas(panel.panel);
      caption.textContent=panel.scene+' | wheel: zoom, drag: pan';
      for(const entry of panel.legend){const label=document.createElement('span');label.textContent=' | '+entry.value+' ('+entry.count+')';label.style.color=entry.color;caption.append(label);}
      const native=(event)=>{const rect=canvas.getBoundingClientRect();return DASV.render.camera(panel.region,panel.size).toScene((event.clientX-rect.left)*canvas.width/rect.width,(event.clientY-rect.top)*canvas.height/rect.height);};
      const move=region=>run(async()=>{const view=engine.snapshot().view;view.panels=view.panels.map(p=>p.id===panel.panel?{...p,region}:p);await command('view.set',view);});
      canvas.onwheel=event=>{event.preventDefault();const point=native(event),r=panel.region,factor=event.deltaY < 0 ? 0.7 : 1 / 0.7;
        move([point[0]-(point[0]-r[0])*factor,point[1]-(point[1]-r[1])*factor,r[2]*factor,r[3]*factor]);};
      let start=null;canvas.onpointerdown=event=>{start=native(event);canvas.setPointerCapture(event.pointerId);};
      canvas.onpointerup=event=>{if(!start)return;const end=native(event),r=panel.region;move([r[0]+start[0]-end[0],r[1]+start[1]-end[1],r[2],r[3]]);start=null;};
      canvas.onpointercancel=()=>{start=null;};figure.append(caption,canvas);grid.append(figure);
    }
  }
  async function run(action){if(busy)return;busy=true;document.querySelectorAll('button').forEach(b=>b.disabled=true);try{await action();state();return true;}catch(e){$('message').textContent='Error: '+e.message;return false;}finally{busy=false;document.querySelectorAll('button').forEach(b=>b.disabled=false);}}
  async function apply(){
    const scenes=selectedScenes(),size=Number($('pixels').value),binding=$('overlay').value?JSON.parse($('overlay').value):null;
    const panels=scenes.map((scene,i)=>({id:'panel-'+i,scene,region:'full',size:[size,size],slots:slots.map(s=>({channel:s.select.value||null,color:s.color.value,gain:Number(s.gain.value)})),overlay:binding?{...binding,opacity:Number($('opacity').value)}:null}));
    await command('view.set',{panels,columns:Math.min(4,Math.max(1,scenes.length))});
  }
  $('apply').onclick=()=>run(apply);$('refresh').onclick=()=>run(async()=>{await command('view.refresh',{});columns();});
  $('annotate').onclick=()=>run(async()=>{
    if(!$('filter').value)throw new Error('Choose a source text column');
    const binding=JSON.parse($('filter').value),column=engine.read().columns.find(c=>c.column===binding.column&&c.revision===binding.revision);
    if(!column)throw new Error('Filter revision changed; choose it again');
    const picked=await command('cells.select',{scope:selectedScenes(),predicate:[{column:column.name,op:'eq',value:$('match').value}]});
    const labeled=await command('cells.label',{column:$('column').value,selection:picked.selection,value:$('label').value,value_type:'text'});
    await command('cells.forget',{selection:picked.selection});columns();$('notice').textContent='Staged '+labeled.affected+' cells. Download edits before closing; not yet saved to the shared store.';
  });
  $('export').onclick=()=>run(async()=>{
    await engine.ready();const pending=engine.pending();if(!pending.length)throw new Error('No pending edits');
    const records=await Promise.all(pending.map(r=>DASV.records.encode(r,bundle.context)));
    const blob=new Blob([JSON.stringify({contract:'dasv.export',version:1,dataset:bundle.context.dataset,records})],{type:'application/json'}),url=URL.createObjectURL(blob),link=document.createElement('a');
    link.href=url;link.download='dasv-edits-'+Date.now()+'.json';link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
  });
  columns();if($('overlay').options.length>1)$('overlay').selectedIndex=1;
  const ok=await run(apply),ready=document.createElement('pre');ready.id='DASV_REVIEW_READY';ready.hidden=true;
  ready.textContent=JSON.stringify({ok,view:engine.read().view,error:ok?null:$('message').textContent});document.body.appendChild(ready);
})();
