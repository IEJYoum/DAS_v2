(async function(){
  'use strict';
  const bundle=window.DASV_BUNDLE,$=id=>document.getElementById(id),store=DASV.folder.create(bundle.context),engine=DASV.createSession(bundle.context,{columns:bundle.columns||[],scenes:bundle.scenes,publish:store.publish,readStore:store.read});
  window.DASV_SESSION=engine;let sequence=0,busy=false,overview=null,focus=null,drawing=false,points=[],selection=null;
  const ns='http://www.w3.org/2000/svg',thresholds=new Map(),panelNodes=new Map();
  const gestures=new Map();let gestureTimer=null;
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
  function cancelGesture(){
    clearTimeout(gestureTimer);gestureTimer=null;
    for(const gesture of gestures.values()){engine.preview(gesture.node.panel.panel,null);gesture.node.stage.style.transform='';}gestures.clear();
  }
  async function commitGesture(){
    clearTimeout(gestureTimer);gestureTimer=null;if(!gestures.size)return;
    const current=Array.from(gestures.values()),read=engine.read().view;
    if(current.some(g=>read.token!==g.token)){cancelGesture();return;}
    const regions=new Map(current.map(g=>[g.node.panel.panel,g.region])),view=read.definition;view.panels=view.panels.map(p=>regions.has(p.id)?{...p,region:regions.get(p.id)}:p);
    try{await command('view.set',view);}finally{cancelGesture();}
  }
  function viewportBox(node){const rect=node.viewport.getBoundingClientRect();return {left:rect.left+10,top:rect.top+10,width:rect.width-20,height:rect.height-20};}
  function previewCamera(node,region){
    try{
      const before=DASV.render.camera(node.panel.region,node.panel.size),after=DASV.render.camera(region,node.panel.size);
      engine.preview(node.panel.panel,region);
      if(!gestures.has(node))gestures.set(node,{node,token:node.token});gestures.get(node).region=region.slice();
      const box=viewportBox(node),scale=after.scale/before.scale,x=(after.x-scale*before.x)*box.width/node.canvas.width,y=(after.y-scale*before.y)*box.height/node.canvas.height;
      node.stage.style.transformOrigin='0 0';node.stage.style.transform='matrix('+scale+',0,0,'+scale+','+x+','+y+')';
      $('message').textContent='Camera preview; detailed image will update when the gesture settles.';
    }catch(e){cancelGesture();$('message').textContent='Error: '+e.message;}
  }
  function pointer(node,event,region){
    const box=viewportBox(node),x=(event.clientX-box.left)*node.canvas.width/box.width,y=(event.clientY-box.top)*node.canvas.height/box.height;
    return DASV.render.camera(region,node.panel.size).toScene(x,y);
  }
  function drawPath(node){
    node.svg.replaceChildren();if(focus!==node.panel.scene||!points.length)return;
    const line=document.createElementNS(ns,drawing?'polyline':'polygon');line.setAttribute('points',points.map(p=>DASV.render.camera(node.panel.region,node.panel.size).toScreen(...p).join(',')).join(' '));
    line.setAttribute('fill','none');line.setAttribute('stroke','#ffff00');line.setAttribute('stroke-width','2');line.setAttribute('vector-effect','non-scaling-stroke');node.svg.append(line);
    $('roi-scene').textContent='Scene: '+focus+' | '+points.length+' vertices'+(drawing?' | drawing':'');
  }
  function createPanel(){
    const node={figure:document.createElement('figure'),caption:document.createElement('figcaption'),open:document.createElement('button'),viewport:document.createElement('div'),stage:document.createElement('div'),svg:document.createElementNS(ns,'svg')};
    node.open.textContent='Focus / ROI';node.open.onclick=()=>run(async()=>{
      if(!overview)overview=engine.snapshot().view;await clearSelection();const panel=node.panel;
      const spec=engine.snapshot().view.panels.find(p=>p.id===panel.panel);
      focus=panel.scene;points=[];drawing=false;await command('view.set',{panels:[{...spec,highlight:null,size:[768,768]}],columns:1});syncThreshold();
    });
    node.viewport.className='viewport';node.viewport.style.cssText='position:relative;padding:10px;touch-action:none;overflow:hidden';node.stage.style.position='relative';
    node.svg.style.cssText='position:absolute;inset:0;width:100%;height:100%;overflow:visible;pointer-events:none';
    node.stage.append(node.svg);node.viewport.append(node.stage);node.figure.append(node.caption,node.viewport);
    const region=()=>gestures.get(node)?.region||node.panel.region;
    node.viewport.onwheel=event=>{
      event.preventDefault();if(busy||drawing)return;
      const r=region(),point=pointer(node,event,r),factor=event.deltaY<0?.7:1/.7;
      previewCamera(node,[point[0]-(point[0]-r[0])*factor,point[1]-(point[1]-r[1])*factor,r[2]*factor,r[3]*factor]);
      clearTimeout(gestureTimer);gestureTimer=setTimeout(()=>run(async()=>{}),120);
    };
    let drag=null;
    node.viewport.onpointerdown=event=>{
      if(busy||event.button!==0)return;
      if(drawing&&focus===node.panel.scene){if(points.length===512){$('notice').textContent='Polygon limit: 512 vertices';return;}points.push(pointer(node,event,region()));drawPath(node);return;}
      clearTimeout(gestureTimer);const r=region().slice();drag={region:r,start:pointer(node,event,r)};
      if(event.isTrusted)node.viewport.setPointerCapture(event.pointerId);
    };
    function pan(event){if(!drag)return;const end=pointer(node,event,drag.region),r=drag.region;
      if(end[0]!==drag.start[0]||end[1]!==drag.start[1])previewCamera(node,[r[0]+drag.start[0]-end[0],r[1]+drag.start[1]-end[1],r[2],r[3]]);
    }
    node.viewport.onpointermove=event=>{if(!busy)pan(event);};
    node.viewport.onpointerup=event=>{if(!drag)return;pan(event);drag=null;if(gestures.size)run(async()=>{});};
    node.viewport.onpointercancel=()=>{drag=null;cancelGesture();};
    return node;
  }
  function state(){
    const read=engine.read();$('state').textContent=JSON.stringify(read,null,2);$('message').textContent='Panels '+read.view.panels.length+' | pending edits '+read.pending+' | '+(read.view.stale?'STALE: refresh or choose a branch':read.view.token||'no view');
    const grid=$('panels'),active=new Set(read.view.panels.map(p=>p.panel));grid.style.gridTemplateColumns='repeat('+read.view.definition.columns+',minmax(0,1fr))';
    for(const [id,node]of panelNodes)if(!active.has(id)){node.figure.remove();panelNodes.delete(id);}
    read.view.panels.forEach((panel,i)=>{
      let node=panelNodes.get(panel.panel);if(!node){node=createPanel();panelNodes.set(panel.panel,node);}
      node.panel=panel;node.token=read.view.token;const canvas=engine.canvas(panel.panel);
      if(node.canvas!==canvas){node.canvas?.remove();node.canvas=canvas;node.stage.prepend(canvas);}
      node.stage.style.transform='';node.svg.setAttribute('viewBox','0 0 '+canvas.width+' '+canvas.height);
      const key=JSON.stringify([panel.scene,panel.legend]);if(node.legendKey!==key){
        node.caption.replaceChildren(document.createTextNode(panel.scene+' | wheel: zoom, drag: pan'),node.open);
        for(const entry of panel.legend){const label=document.createElement('span');label.textContent=' | '+entry.value+' ('+entry.count+')';label.style.color=entry.color;node.caption.append(label);}node.legendKey=key;
      }
      drawPath(node);if(grid.children[i]!==node.figure)grid.insertBefore(node.figure,grid.children[i]||null);
    });
    $('roi-scene').textContent=focus?'Scene: '+focus+' | '+points.length+' vertices'+(drawing?' | drawing':''):'Focus a scene using its ROI button.';
    $('threshold-summary').textContent=JSON.stringify(thresholdExport().entries,null,2);
  }
  async function run(action,{settle=true}={}){
    if(busy)return;busy=true;const controls=Array.from(document.querySelectorAll('button,input,select'),node=>[node,node.disabled]);controls.forEach(([node])=>node.disabled=true);
    try{if(settle)await commitGesture();else cancelGesture();await action();state();return true;}catch(e){cancelGesture();state();$('message').textContent='Error: '+e.message;return false;}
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
  },{settle:false});
  loadStore.onclick=()=>run(async()=>{const result=await command('store.load',{});columns();$('notice').textContent='Loaded '+result.loaded+' disk records; '+result.pending+' unsaved edits retained. '+JSON.stringify(result.errors);},{settle:false});
  saveStore.onclick=()=>run(async()=>{const result=await command('store.save',{});$('notice').textContent=result.status==='unchanged'?'No pending annotation edits.':'Saved '+result.ids.length+' annotation revisions to '+store.name()+'. Threshold definitions still use their separate export controls.';},{settle:false});
  columns();if($('overlay').options.length>1)$('overlay').selectedIndex=1;
  const ok=await run(apply),ready=document.createElement('pre');ready.id='DASV_REVIEW_READY';ready.hidden=true;
  ready.textContent=JSON.stringify({ok,view:engine.read().view,error:ok?null:$('message').textContent,folder_access:typeof window.showDirectoryPicker==='function',secure_context:window.isSecureContext});document.body.appendChild(ready);
})();
