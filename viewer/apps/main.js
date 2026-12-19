(function(){'use strict';const V=DASV,{$,option}=V.app;
V.apps.main=async h=>{
 $('role-controls').innerHTML='<h3>Study View</h3><label>Group<select id="group"></select></label><label>Value<select id="group-value"></select></label><label>Subset Category<select id="subset"></select></label><label>Subset Value<select id="subset-value"></select></label><label>Subset outline color<input id="subset-color" type="color" value="#ffffff"></label><button id="show">Show Selection</button><label>Panel pixels<input id="pixels" type="number" min="64" max="512" value="256"></label>';
 // The study view edits nothing itself; ROI/Thresh editors save their own work.
 $('save').hidden=true;$('zoom-match').hidden=false;
 const textColumns=()=>h.engine.read().columns.filter(c=>c.value_type==='text');let groupPin=null,subsetPin=null;
 async function choices(){
  const group=$('group').value,subset=$('subset').value;$('group').replaceChildren();$('subset').replaceChildren(option('','None'));
  for(const c of textColumns()){for(const id of ['group','subset'])$(id).append(option(c.name,c.name));}
  $('group').value=group||'slide_scene';$('subset').value=subset;
  await values('group','group-value',true);await values('subset','subset-value',false);
 }
 // Group offers All; a subset is one exact value (white outlines), or None without a category.
 async function values(column,target,all){const before=$(target).value;$(target).replaceChildren();if(all)$(target).append(option('*','All'));
  if(!$(column).value){if(!all)$(target).append(option('','None'));return;}
  const counts=await h.command('columns.count',{column:$(column).value,scope:'all',limit:1000});for(const row of counts.rows)$(target).append(option(JSON.stringify(row.value),String(row.value)+' ('+row.count+')'));
  // Keep the same value across categories when possible: exact, else case-insensitive (e.g. PanCK vs PANCK).
  const options=Array.from($(target).options),text=v=>{try{return String(JSON.parse(v)).toLowerCase();}catch(e){return null;}};
  const match=options.find(o=>o.value===before)||options.find(o=>o.value!=='*'&&text(o.value)!==null&&text(o.value)===text(before));
  if(match)$(target).value=match.value;
 }
 const groupTerms=()=>$('group').value&&$('group-value').value!=='*'?[{column:$('group').value,op:'eq',value:JSON.parse($('group-value').value)}]:[];
 const outline=()=>subsetPin?{selection:subsetPin,color:$('subset-color').value,opacity:1,style:'outline'}:null;
 async function show(){
  const previous=[groupPin,subsetPin].filter(Boolean),terms=groupTerms();
  const selected=await h.command('cells.select',{scope:'all',predicate:terms.length?terms:'all'});groupPin=selected.selection;subsetPin=null;let subsetCount=null;
  if($('subset').value&&$('subset-value').value){
   const subset=await h.command('cells.select',{scope:'all',predicate:[...terms,{column:$('subset').value,op:'eq',value:JSON.parse($('subset-value').value)}]});subsetPin=subset.selection;subsetCount=subset.count;
  }
  if(!selected.count){await h.command('view.clear',{});h.notice('No cells in this group. No previous scenes retained.');}
  else{const scenes=Object.keys(selected.per_scene).filter(s=>selected.per_scene[s]>0),size=Number($('pixels').value);
   // Settings changes keep each scene's current zoom; only new scenes start at the whole image.
   const regions=new Map(h.engine.read().view.panels.map(p=>[p.scene,p.region]));
   await h.command('view.set',{panels:scenes.map((scene,i)=>h.panel(scene,'scene'+i,{size:[size,size],region:regions.get(scene)||'full',selection:groupPin,highlight:outline()})),columns:Math.min(4,scenes.length)});
   h.notice(selected.count+' cells across '+scenes.length+' slide_scenes'+(subsetPin?'; '+subsetCount+' outlined subset cells.':'.'));}
  for(const pin of previous)await h.command('cells.forget',{selection:pin});
 }
 const launches=new Map();addEventListener('message',e=>{const entry=launches.get(e.data?.nonce);if(!entry||entry.window!==e.source)return;
  if(e.data.kind==='dasv.launched'){clearTimeout(entry.timer);launches.delete(e.data.nonce);return;}if(e.data.kind!=='dasv.ready')return;
  const send=launch=>e.source.postMessage({kind:'dasv.launch',nonce:e.data.nonce,launch},'*');
  try{send(e.data.withoutHandle?entry.input:{...entry.input,projectHandle:h.projectHandle});}catch(error){send(entry.input);h.notice('Folder grant could not be shared; open the DAS project folder in the editor. '+error.message);}});
 function open(app,panel){
  if(h.engine.pending().length)throw new Error('Save pending annotations before launching an independent editor');
  // ROI edits stay inside the subset when one is chosen (e.g. only B cells within a TLS).
  const exact=h.engine.snapshot().selections.find(p=>p.id===(subsetPin||groupPin)),nonce=crypto.randomUUID();
  const input={dataset:h.bundle.context.dataset,parent:h.engine.session(),scene:panel.scene,slots:h.imageSlots(),overlay:$('overlay').value,records:h.engine.snapshot().committed};
  if(app==='roi'){const sceneCells=new Set(h.bundle.context.scenes[panel.scene]);input.editable=exact.obs.filter(id=>sceneCells.has(id));input.outline=subsetPin?$('subset-color').value:null;}
  const child=window.open(app+'.html?scene='+encodeURIComponent(panel.scene)+'&launch='+nonce,'_blank');if(!child)throw new Error('Allow editor tabs/popups for this viewer');launches.set(nonce,{window:child,input,timer:setTimeout(()=>launches.delete(nonce),15000)});
 }
 h.actions.push({label:'ROI',run:panel=>open('roi',panel)},{label:'Thresh',run:panel=>open('threshold',panel)});
 const reviewButton=document.createElement('button');reviewButton.textContent='Cell annotation review (loaded dataset)';
 reviewButton.onclick=()=>h.run(()=>open('cell_review',{scene:Object.keys(h.bundle.context.scenes)[0]}));$('role-controls').append(reviewButton);
 $('group').onchange=()=>h.run(async()=>{await values('group','group-value',true);await show();});$('subset').onchange=()=>h.run(async()=>{await values('subset','subset-value',false);await show();});$('subset-color').onchange=()=>h.run(show);
 for(const id of ['group-value','subset-value'])$(id).onchange=()=>h.run(show);$('show').onclick=()=>h.run(show);
 h.afterStore=async()=>{await choices();await show();};
 const figures=h.bundle.figures||[];$('figures').hidden=!figures.length;$('figures-toggle').hidden=!figures.length;
 $('figures-toggle').onclick=()=>{const hidden=!$('figures').hidden;$('figures').hidden=hidden;$('figures-toggle').textContent=hidden?'Show figures':'Hide figures';};
 function figureList(){const text=$('figure-search').value.toLowerCase();$('figure-list').replaceChildren();for(const entry of figures.filter(f=>(f.title+' '+f.source).toLowerCase().includes(text))){const div=document.createElement('div');div.className='figure';const title=document.createElement('p'),image=document.createElement('img');title.textContent=entry.title;image.src=entry.path;image.loading='lazy';image.alt=entry.title;div.append(title,image);$('figure-list').append(div);}}
 $('figure-search').oninput=figureList;figureList();await choices();await show();
};})();
