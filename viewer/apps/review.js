(async function(){
  'use strict';
  const bundle=window.DASV_BUNDLE,$=id=>document.getElementById(id),store=DASV.folder.create(bundle.context),engine=DASV.createSession(bundle.context,{columns:bundle.columns||[],scenes:bundle.scenes,publish:store.publish,readStore:store.read});
  window.DASV_SESSION=engine;let sequence=0,busy=false,overview=null,focus=null,drawing=false,points=[],selection=null;
  const ns='http://www.w3.org/2000/svg',thresholds=new Map();
  function download(value,type,name){const blob=new Blob([value],{type}),url=URL.createObjectURL(blob),link=document.createElement('a');link.href=url;link.download=name;link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);}
  const csv=rows=>rows.map(row=>row.map(v=>'"'+String(v).replaceAll('"','""')+'"').join(',')).join('\r\n')+'\r\n';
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
    const before=$('overlay').value,filter=$('filter').value,numeric=$('numeric').value;for(const id of ['overlay','filter','numeric']) $(id).replaceChildren(option('','none'));
    for(const column of engine.read().columns.filter(c=>c.value_type==='number'))$('numeric').append(option(JSON.stringify({column:column.column,revision:column.revision}),column.name));
    for(const column of engine.read().columns.filter(c=>c.value_type==='text')){
      const value=JSON.stringify({column:column.column,revision:column.revision});
      $('overlay').append(option(value,column.name));$('filter').append(option(value,column.name));
    }
    if(Array.from($('overlay').options).some(o=>o.value===before)) $('overlay').value=before;
    else if(before){const active=engine.snapshot().view.panels[0]?.overlay;if(active)$('overlay').value=JSON.stringify({column:active.column,revision:active.revision});}
    if(Array.from($('filter').options).some(o=>o.value===filter)) $('filter').value=filter;
    if(Array.from($('numeric').options).some(o=>o.value===numeric))$('numeric').value=numeric;
  }
  function numericSource(){
    if(!$('numeric').value)throw new Error('Choose a numeric column');const binding=JSON.parse($('numeric').value);
    const source=engine.read().columns.find(c=>c.column===binding.column&&c.revision===binding.revision);if(!source)throw new Error('Measurement revision changed; choose it again');return source;
  }
  function syncThreshold(){const saved=thresholds.get($('numeric').value);$('threshold').value=focus&&saved&&Object.hasOwn(saved.values,focus)?saved.values[focus]:'';$('histogram').getContext('2d').clearRect(0,0,256,110);}
  function thresholdExport(){return {contract:'dasv.thresholds',version:1,dataset:bundle.context.dataset,entries:Array.from(thresholds.values(),v=>structuredClone(v))};}
  async function command(name,args){const r=await engine.do(name,args,{operation:'human-'+(++sequence)+'-'+crypto.randomUUID()});if(!r.ok) throw new Error(r.error);return r.result;}
  function predicate(){
    if(!$('filter').value)return 'all';
    const binding=JSON.parse($('filter').value),column=engine.read().columns.find(c=>c.column===binding.column&&c.revision===binding.revision);
    if(!column)throw new Error('Filter revision changed; choose it again');
    return [{column:column.name,op:'eq',value:$('match').value}];
  }
  async function clearSelection(){
    const view=engine.snapshot().view;
    if(view.panels.some(p=>p.highlight)){view.panels=view.panels.map(p=>({...p,highlight:null}));await command('view.set',view);}
    if(selection){await command('cells.forget',{selection});selection=null;}
  }
  async function preview(args){
    const pin=await command('cells.select',args),view=engine.snapshot().view;
    view.panels=view.panels.map(p=>({...p,highlight:{selection:pin.selection,color:'#ffff00',opacity:.7}}));
    try{await command('view.set',view);}catch(e){await command('cells.forget',{selection:pin.selection});throw e;}
    const previous=selection;selection=pin.selection;if(previous)await command('cells.forget',{selection:previous});
    $('notice').textContent=pin.count+' cells selected; yellow is a preview, not an annotation.';return pin;
  }
  async function labelSelection(){
    if(!selection)throw new Error('Preview a selection first');
    const labeled=await command('cells.label',{column:$('column').value,selection,value:$('label').value,value_type:'text'});
    // Remove the consumed highlight before refreshing its potentially edited source column.
    const view=engine.snapshot().view;view.panels=view.panels.map(p=>({...p,highlight:null}));
    await command('cells.forget',{selection});selection=null;await command('view.set',view);columns();
    $('notice').textContent='Staged '+labeled.affected+' cells. Save Annotations or download edits before closing; not yet saved.';
  }
  function state(){
    const read=engine.read();$('state').textContent=JSON.stringify(read,null,2);$('message').textContent='Panels '+read.view.panels.length+' | pending edits '+read.pending+' | '+(read.view.stale?'STALE: refresh or choose a branch':read.view.token||'no view');
    const grid=$('panels');grid.replaceChildren();grid.style.gridTemplateColumns='repeat('+read.view.definition.columns+',minmax(0,1fr))';
    for(const panel of read.view.panels){
      const figure=document.createElement('figure'),caption=document.createElement('figcaption'),canvas=engine.canvas(panel.panel);
      caption.textContent=panel.scene+' | wheel: zoom, drag: pan';
      const open=document.createElement('button');open.textContent='Focus / ROI';open.onclick=()=>run(async()=>{
        if(!overview)overview=engine.snapshot().view;await clearSelection();
        const spec=engine.snapshot().view.panels.find(p=>p.id===panel.panel);
        focus=panel.scene;points=[];drawing=false;await command('view.set',{panels:[{...spec,highlight:null,size:[768,768]}],columns:1});syncThreshold();
      });caption.append(open);
      for(const entry of panel.legend){const label=document.createElement('span');label.textContent=' | '+entry.value+' ('+entry.count+')';label.style.color=entry.color;caption.append(label);}
      const viewport=document.createElement('div');viewport.className='viewport';viewport.style.cssText='position:relative;padding:10px;touch-action:none';
      const svg=document.createElementNS(ns,'svg');svg.setAttribute('viewBox','0 0 '+canvas.width+' '+canvas.height);svg.style.cssText='position:absolute;left:10px;top:10px;width:calc(100% - 20px);height:calc(100% - 20px);overflow:visible;pointer-events:none';
      function path(){svg.replaceChildren();if(focus!==panel.scene||!points.length)return;$('roi-scene').textContent='Scene: '+focus+' | '+points.length+' vertices'+(drawing?' | drawing':'');const line=document.createElementNS(ns,drawing?'polyline':'polygon');line.setAttribute('points',points.map(p=>DASV.render.camera(panel.region,panel.size).toScreen(...p).join(',')).join(' '));line.setAttribute('fill','none');line.setAttribute('stroke','#ffff00');line.setAttribute('stroke-width','2');line.setAttribute('vector-effect','non-scaling-stroke');svg.append(line);}
      const native=(event)=>{const rect=canvas.getBoundingClientRect();return DASV.render.camera(panel.region,panel.size).toScene((event.clientX-rect.left)*canvas.width/rect.width,(event.clientY-rect.top)*canvas.height/rect.height);};
      const move=region=>run(async()=>{const view=engine.snapshot().view;view.panels=view.panels.map(p=>p.id===panel.panel?{...p,region}:p);await command('view.set',view);});
      viewport.onwheel=event=>{event.preventDefault();if(busy||drawing)return;const point=native(event),r=panel.region,factor=event.deltaY < 0 ? 0.7 : 1 / 0.7;
        move([point[0]-(point[0]-r[0])*factor,point[1]-(point[1]-r[1])*factor,r[2]*factor,r[3]*factor]);};
      let start=null;viewport.onpointerdown=event=>{if(busy||event.button!==0)return;if(drawing&&focus===panel.scene){if(points.length===512){$('notice').textContent='Polygon limit: 512 vertices';return;}points.push(native(event));path();return;}start=native(event);viewport.setPointerCapture(event.pointerId);};
      viewport.onpointerup=event=>{if(!start)return;const end=native(event),r=panel.region;move([r[0]+start[0]-end[0],r[1]+start[1]-end[1],r[2],r[3]]);start=null;};
      viewport.onpointercancel=()=>{start=null;};viewport.append(canvas,svg);path();figure.append(caption,viewport);grid.append(figure);
    }
    $('roi-scene').textContent=focus?'Scene: '+focus+' | '+points.length+' vertices'+(drawing?' | drawing':''):'Focus a scene using its ROI button.';
    $('threshold-summary').textContent=JSON.stringify(thresholdExport().entries,null,2);
  }
  async function run(action){
    if(busy)return;busy=true;const controls=Array.from(document.querySelectorAll('button,input,select'),node=>[node,node.disabled]);controls.forEach(([node])=>node.disabled=true);
    try{await action();state();return true;}catch(e){state();$('message').textContent='Error: '+e.message;return false;}
    finally{busy=false;controls.forEach(([node,disabled])=>node.disabled=disabled);}
  }
  async function apply(){
    const slotsNow=()=>slots.map(s=>({channel:s.select.value||null,color:s.color.value,gain:Number(s.gain.value)})),binding=$('overlay').value?JSON.parse($('overlay').value):null;
    const overlay=binding?{...binding,opacity:Number($('opacity').value)}:null;
    if(focus){const view=engine.snapshot().view;view.panels=view.panels.map(p=>({...p,slots:slotsNow(),overlay}));await command('view.set',view);return;}
    await clearSelection();overview=null;focus=null;points=[];drawing=false;syncThreshold();
    const scenes=selectedScenes(),size=Number($('pixels').value);
    const panels=scenes.map((scene,i)=>({id:'panel-'+i,scene,region:'full',size:[size,size],slots:slotsNow(),overlay}));
    await command('view.set',{panels,columns:Math.min(4,Math.max(1,scenes.length))});
  }
  $('apply').onclick=()=>run(apply);$('refresh').onclick=()=>run(async()=>{await command('view.refresh',{});columns();});
  $('numeric').onchange=syncThreshold;
  async function setThreshold(all){
    if(!focus)throw new Error('Focus a scene first');const source=numericSource(),raw=$('threshold').value;
    if(!raw.trim()||!Number.isFinite(Number(raw))||Math.abs(Number(raw))>Number.MAX_SAFE_INTEGER)throw new Error('Enter a finite threshold; blank is not zero');
    const value=Number(raw);await preview({scope:[focus],predicate:[{column:source.name,op:'gte',value}]});drawing=false;points=[];
    const histogram=await command('columns.histogram',{column:source.name,scope:[focus],threshold:value});
    const ctx=$('histogram').getContext('2d');ctx.clearRect(0,0,256,110);ctx.fillStyle='#b14b23';const max=Math.max(1,...histogram.counts);
    histogram.counts.forEach((count,i)=>ctx.fillRect(i*256/histogram.counts.length,90-count/max*80,256/histogram.counts.length-1,count/max*80));
    ctx.fillStyle='#e7e9ed';ctx.font='10px monospace';ctx.fillText(histogram.min===null?'no measurements':histogram.min+' ... '+histogram.max,0,105);
    const key=$('numeric').value,saved=thresholds.get(key)||{column:source.column,revision:source.revision,name:source.base_name,values:{}};
    for(const scene of all?Object.keys(bundle.context.scenes):[focus])saved.values={...saved.values,[scene]:value};thresholds.set(key,saved);
    $('notice').textContent=histogram.above+' / '+(histogram.total-histogram.missing)+' measured cells >= '+value+' in '+focus+'. Thresholds set for '+Object.keys(saved.values).length+' scenes. Download thresholds to keep them.';
  }
  $('threshold-preview').onclick=()=>run(()=>setThreshold(false));$('threshold-all').onclick=()=>run(()=>setThreshold(true));
  $('threshold-label').onclick=()=>run(async()=>{
    const source=numericSource(),saved=thresholds.get($('numeric').value);if(!saved)throw new Error('Set thresholds first');let count=0;
    await clearSelection();
    for(const [scene,value]of Object.entries(saved.values)){
      const pin=await command('cells.select',{scope:[scene],predicate:[{column:source.name,op:'gte',value}]});
      try{if(pin.count){const r=await command('cells.label',{column:$('column').value,selection:pin.selection,value:$('label').value,value_type:'text'});count+=r.affected;}}
      finally{await command('cells.forget',{selection:pin.selection});}
    }
    await command('view.refresh',{});columns();$('notice').textContent='Staged '+count+' above-threshold cells across '+Object.keys(saved.values).length+' scenes; missing/below-threshold cells were unchanged. Save Annotations or download pending edits.';
  });
  $('threshold-export').onclick=()=>run(async()=>{if(!thresholds.size)throw new Error('No thresholds set');download(JSON.stringify(thresholdExport()),'application/json','dasv-thresholds-'+Date.now()+'.json');});
  $('threshold-csv').onclick=()=>run(async()=>{
    if(!thresholds.size)throw new Error('No thresholds set');const scenes=Object.keys(bundle.context.scenes),entries=Array.from(thresholds.values());
    if(new Set(entries.map(e=>e.name)).size!==entries.length)throw new Error('Threshold names collide; resolve source revisions before CSV export');
    download(csv([['Markers',...scenes],...entries.map(e=>[e.name,...scenes.map(s=>Object.hasOwn(e.values,s)?e.values[s]:'')])]),'text/csv','study_thresholds_'+Date.now()+'.csv');
  });
  $('threshold-file').onchange=()=>run(async()=>{
    const file=$('threshold-file').files[0];if(!file)return;const data=JSON.parse(await file.text());DASV.contracts.fields(data,['contract','version','dataset','entries'],'threshold file');
    if(data.contract!=='dasv.thresholds'||data.version!==1||data.dataset!==bundle.context.dataset||!Array.isArray(data.entries))throw new Error('Incompatible threshold file');
    const next=new Map(),columns=engine.read().columns;
    for(const entry of data.entries){
      DASV.contracts.fields(entry,['column','revision','name','values'],'threshold entry');const source=columns.find(c=>c.column===entry.column&&c.revision===entry.revision&&c.value_type==='number');
      if(!source||entry.name!==source.base_name||!DASV.contracts.dictionary(entry.values)||!Object.keys(entry.values).length)throw new Error('Unknown threshold column/revision or empty values');
      for(const [scene,value]of Object.entries(entry.values))if(!Object.hasOwn(bundle.context.scenes,scene)||!Number.isFinite(value)||Math.abs(value)>Number.MAX_SAFE_INTEGER)throw new Error('Invalid threshold scene/value');
      const key=JSON.stringify({column:entry.column,revision:entry.revision});if(next.has(key))throw new Error('Duplicate threshold entry');next.set(key,structuredClone(entry));
    }
    thresholds.clear();for(const [key,value]of next)thresholds.set(key,value);syncThreshold();$('notice').textContent='Loaded '+next.size+' marker threshold set(s); no defaults were applied.';
  });
  $('draw').onclick=()=>run(async()=>{if(!focus)throw new Error('Focus a scene first');await clearSelection();points=[];drawing=true;});
  $('finish').onclick=()=>run(async()=>{if(!focus)throw new Error('Focus a scene first');await preview({scope:[focus],predicate:predicate(),polygon:points});drawing=false;});
  $('clear-roi').onclick=()=>run(async()=>{await clearSelection();points=[];drawing=false;});
  $('label-selection').onclick=()=>run(labelSelection);
  $('overview').onclick=()=>run(async()=>{if(!overview)throw new Error('Already in the overview');await clearSelection();await command('view.set',overview);overview=null;focus=null;points=[];drawing=false;syncThreshold();});
  $('undo').onclick=()=>run(async()=>{
    await clearSelection();const undone=await command('undo',{}),view=engine.snapshot().view,sources=engine.read().columns;
    for(const target of [view,overview])if(target)for(const panel of target.panels)if(panel.overlay?.revision===undone.record){
      const {revision,...binding}=panel.overlay;panel.overlay=sources.some(c=>c.column===binding.column)?binding:null;
    }
    await command('view.set',view);columns();
  });
  $('annotate').onclick=()=>run(async()=>{
    if(!$('filter').value)throw new Error('Choose a source text column');
    await preview({scope:focus?[focus]:selectedScenes(),predicate:predicate()});await labelSelection();
  });
  $('export').onclick=()=>run(async()=>{
    await engine.ready();const pending=engine.pending();if(!pending.length)throw new Error('No pending edits');
    const records=await Promise.all(pending.map(r=>DASV.records.encode(r,bundle.context)));
    download(JSON.stringify({contract:'dasv.export',version:1,dataset:bundle.context.dataset,records}),'application/json','dasv-edits-'+Date.now()+'.json');
  });
  const mail=document.createElement('button');mail.textContent='Download Annotation Mail CSV';mail.className='secondary';$('export').after(mail);
  mail.onclick=()=>run(async()=>{
    const source=DASV.query.resolve(engine.read().columns,$('column').value);
    if(source.value_type!=='text'||!source.count)throw new Error('Choose a text annotation column with changes');
    if(source.name!==source.name.trim())throw new Error('DAS trims column names; padded names cannot be exported safely');
    const rows=[['column','index','label']];
    for(let offset=0;offset<source.count;offset+=1000){
      const page=engine.read({offset,limit:1000}).columns.find(c=>c.revision===source.revision);
      for(const [id,value]of Object.entries(page.values)){
        if(id!==id.trim()||value===null)throw new Error('DAS cannot preserve padded indexes or null values; use native JSON export');
        rows.push([source.name,id,value]);
      }
    }
    download(csv(rows),'text/csv','ifa_roi_patch_'+Date.now()+'.csv');$('notice').textContent='Downloaded '+(rows.length-1)+' annotation rows. Move CSV into the intended project mailbox, then explicitly check mail in DAS. Not applied yet.';
  });
  const importLabel=document.createElement('label'),importFile=document.createElement('input');importLabel.textContent='Reopen native annotation edits JSON';importFile.type='file';importFile.accept='.json';mail.after(importLabel,importFile);
  importFile.onchange=()=>run(async()=>{
    const file=importFile.files[0];if(!file)return;const data=JSON.parse(await file.text());DASV.contracts.fields(data,['contract','version','dataset','records'],'annotation export');
    if(data.contract!=='dasv.export'||data.version!==1||data.dataset!==bundle.context.dataset)throw new Error('Incompatible annotation export');
    await clearSelection();const result=await command('records.import',{records:data.records});columns();
    $('notice').textContent='Staged '+result.staged+' imported revisions; '+result.duplicates+' already present; '+result.errors.length+' rejected entries/lineages. '+JSON.stringify(result.errors)+' Not published to disk.';
  });
  const storeLabel=document.createElement('label'),chooseStore=document.createElement('button'),saveStore=document.createElement('button'),loadStore=document.createElement('button');
  storeLabel.textContent='Annotation store: not selected';chooseStore.textContent='Choose Annotation Store';saveStore.textContent='Save Annotations';loadStore.textContent='Reload Annotations';
  chooseStore.id='choose-store';saveStore.id='save-store';loadStore.id='load-store';importFile.after(storeLabel,chooseStore,saveStore,loadStore);
  chooseStore.onclick=()=>run(async()=>{
    if(!window.showDirectoryPicker)throw new Error('Folder access is unavailable in this browser/location. Use Edge/Chrome, or the explicit download/import controls.');
    const handle=await window.showDirectoryPicker({mode:'readwrite'});await store.choose(handle);storeLabel.textContent='Annotation store: '+store.name();
    const result=await command('store.load',{});columns();$('notice').textContent='Loaded '+result.loaded+' disk records; '+result.pending+' unsaved edits retained. '+JSON.stringify(result.errors);
  });
  loadStore.onclick=()=>run(async()=>{const result=await command('store.load',{});columns();$('notice').textContent='Loaded '+result.loaded+' disk records; '+result.pending+' unsaved edits retained. '+JSON.stringify(result.errors);});
  saveStore.onclick=()=>run(async()=>{const result=await command('store.save',{});$('notice').textContent=result.status==='unchanged'?'No pending annotation edits.':'Saved '+result.ids.length+' annotation revisions to '+store.name()+'. Threshold definitions still use their separate export controls.';});
  columns();if($('overlay').options.length>1)$('overlay').selectedIndex=1;
  const ok=await run(apply),ready=document.createElement('pre');ready.id='DASV_REVIEW_READY';ready.hidden=true;
  ready.textContent=JSON.stringify({ok,view:engine.read().view,error:ok?null:$('message').textContent,folder_access:typeof window.showDirectoryPicker==='function',secure_context:window.isSecureContext});document.body.appendChild(ready);
})();
