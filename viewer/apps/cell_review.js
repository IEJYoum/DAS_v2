(async function(){
'use strict';const V=DASV,$=id=>document.getElementById(id),bundle=window.DASV_BUNDLE,launch=await V.app.launch();
if(launch.dataset&&launch.dataset!==bundle.context.dataset)throw new Error('Launch dataset differs');
const readOnly=launch.review_preview===true,store=readOnly?null:V.folder.create(bundle.context),engine=V.createSession(bundle.context,{columns:bundle.columns,scenes:bundle.scenes,records:launch.records||[],...(readOnly?{}:{publish:store.publish,readStore:store.read}),app:'cell_review',parent:launch.parent||null});
let config=structuredClone(launch.review_settings||window.DASV_CELL_REVIEW_SETTINGS||{}),current=null,selected=1,busy=false,project=null,pointerDown=null,lastPointer=null,prepared=[],lookahead=null,lookaheadError=null,lookaheadVersion=0,pendingAdvance=false,zoom=1,showShared=false,baseLayers={nuclear:true,target:true,neighbors:true},counts=null,warnings=[],blockedPairs=[],previewCases=[];
const buttons=Array.from(document.querySelectorAll('#choices button')),notice=t=>$('notice').textContent=t;
const drawState=()=>{$('DASV_CELL_REVIEW_STATE').textContent=JSON.stringify({case:current,selected,busy,base_layers:baseLayers,show_shared:showShared,read_only:readOnly,counts,warnings,blocked_pairs:blockedPairs,save_pending:engine.pendingCount(),pending_advance:pendingAdvance,prefetching:!!lookahead,prepared:prepared.map(c=>c.presentation_id)});};
function markerControls(){for(const input of $('channels').querySelectorAll('input[data-marker]'))input.disabled=busy||pendingAdvance||!current;}
function controls(){for(const b of buttons)b.disabled=busy||pendingAdvance||!current?.ready||readOnly;for(const id of ['grant','skip','previous','start','save','mail-review','mail-consensus','export'])$(id).disabled=busy||readOnly;for(const id of ['skip','previous'])$(id).disabled=busy||pendingAdvance||readOnly;$('operator-report').disabled=busy;for(const key of Object.keys(baseLayers))$('layer-'+key).disabled=busy||pendingAdvance||!current;$('show-shared').disabled=busy||pendingAdvance||!current;markerControls();drawState();}
async function command(name,args){if(readOnly&&!['review.start','review.next','review.preview'].includes(name))throw new Error('Read-only preview: publishing and decisions are disabled');const r=await engine.do(name,args,{operation:crypto.randomUUID()});if(!r.ok)throw new Error(r.error);return r.result;}
const afterPaint=()=>new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve)));
async function waitLookahead(){if(lookahead)await lookahead;}
function resetLookahead(){lookaheadVersion++;prepared=[];}
function topUp(){
 if(lookahead||busy||pendingAdvance||!current||prepared.length>=2)return;
 const version=lookaheadVersion,id=current.presentation_id,layers={...baseLayers};
 lookaheadError=null;
 // Keep the current frame interactive, and never issue overlapping queue requests.
 lookahead=(async()=>{
  await afterPaint();if(version!==lookaheadVersion||id!==current?.presentation_id)return;
  const result=await command('review.next',{count:3,capture:false,base_layers:layers});
  if(version!==lookaheadVersion||id!==current?.presentation_id)return;
  const seen=new Set([id]);prepared=result.cases.filter(c=>{if(seen.has(c.presentation_id))return false;seen.add(c.presentation_id);return true;}).slice(0,2);
  previewCases=structuredClone([current,...prepared]);
 })().catch(e=>{if(version===lookaheadVersion){lookaheadError=e.message;notice((current?.ready?'':'Blocked: '+current?.missing_evidence+'. ')+'Background preparation failed; retry on advance: '+e.message);}}).finally(()=>{lookahead=null;drawState();});
 drawState();
}
async function run(fn){if(busy)return;busy=true;controls();try{await waitLookahead();return await fn();}catch(e){notice('Error: '+e.message);return null;}finally{busy=false;controls();topUp();}}
function fillColumns(){const names=config.columns||Array.from($('columns').selectedOptions,o=>o.value);$('columns').replaceChildren();for(const c of engine.read().columns.filter(c=>c.value_type==='text')){const o=document.createElement('option');o.value=c.name;o.textContent=c.name;o.selected=names.includes(c.name);$('columns').append(o);}}
function drawPreview(){
 if(!current){$('stage').replaceChildren();$('channels').replaceChildren();drawState();return;}
 buttons.forEach((b,i)=>{b.classList.toggle('selected',i===selected);b.setAttribute('aria-pressed',String(i===selected));});
 const id=current.presentation_id,choice=selected===1?'no_call':current.candidates[selected===0?0:1],canvas=current.ready?engine.reviewCanvas(id,choice):null;
 $('stage').replaceChildren(...(canvas?[canvas]:[]));
 const layers=current.base_layers||baseLayers,slots=current.marker_controls||[];
 V.markerControls.render($('channels'),slots,(channel,visible)=>changeMarker(id,channel,visible));
 if(layers.nuclear){const span=document.createElement('span');span.textContent=(current.nuclear_channel||config.nuclear_channel)+' x'+(config.styles?.[config.nuclear_channel]?.gain??1);span.style.color='#ffffff';$('channels').prepend(span);}
 const summary=document.createElement('span');summary.textContent='target outline: '+(layers.target?'white':'off')+' | neighbor outlines: '+(layers.neighbors?'on':'off')+' | nuclear: '+(layers.nuclear?'white':'off')+' | green: optional markers';$('channels').append(summary);markerControls();drawState();
}
function choose(side,record=true){
 if(busy||pendingAdvance||!current?.ready)return;const next=Math.max(0,Math.min(2,side));if(record&&next===selected)return;selected=next;drawPreview();
 const choice=selected===1?'no_call':current.candidates[selected===0?0:1];
 if(record)command('review.preview',{presentation_id:current.presentation_id,choice}).catch(e=>notice(e.message));
}
async function changeMarker(id,channel,visible){
 if(busy||pendingAdvance){drawPreview();return;}
 const slot=current?.marker_controls?.find(slot=>slot.channel===channel);
 if(id!==current?.presentation_id||!slot||typeof visible!=='boolean'){notice('Error: Unknown or stale marker control');drawPreview();return;}
 if(slot.visible===visible){drawPreview();return;}
 let visibility;
 if(slot.role==='extra'){
  const extra=new Set(current.extra_markers||[]);if(visible)extra.add(channel);else extra.delete(channel);visibility={extra_markers:Array.from(extra)};
 }else{
  const hidden=new Set(current.hidden_markers||[]);if(visible)hidden.delete(channel);else hidden.add(channel);visibility={hidden_markers:Array.from(hidden)};
 }
 const caseID=current.case_id;
 // Marker visibility is presentation-local: retain all prepared future observations.
 return run(async()=>{
  if(id!==current?.presentation_id)throw new Error('Marker preview no longer belongs to the active case');
  const result=await command('review.preview',{presentation_id:id,...visibility});
  if(result.presentation_id!==id||result.case_id!==caseID)throw new Error('Marker preview changed the active case');
  current=result;previewCases=structuredClone([current,...prepared]);
  notice(current.ready?'Ready. Preview does not make a call.':'Blocked: '+current.missing_evidence+'. Retry or skip; no judgment was made.');
 }).finally(()=>drawPreview());
}
async function changeAppearance(shared=false){
 const requested=Object.fromEntries(Object.keys(baseLayers).map(key=>[key,$('layer-'+key).checked]));
 const requestedShared=$('show-shared').checked;
 try{return await run(async()=>{
  const id=current?.presentation_id;if(!id)return;
  resetLookahead();
  const result=await command('review.preview',{presentation_id:id,...(shared?{show_shared:requestedShared}:{base_layers:requested})});
  if(result.presentation_id!==id||result.case_id!==current.case_id)throw new Error('Layer preview changed the active case');
  baseLayers={...(result.base_layers||baseLayers)};showShared=result.show_shared??(shared?requestedShared:showShared);current=result;drawPreview();
  notice(current.ready?'Ready. Preview does not make a call.':'Blocked: '+current.missing_evidence+'. Retry or skip; no judgment was made.');
 });}finally{for(const key of Object.keys(baseLayers))$('layer-'+key).checked=baseLayers[key];$('show-shared').checked=showShared;}
}
async function show(result){
 lookaheadVersion++;current=result.cases[0]||null;pendingAdvance=false;pointerDown=null;setZoom(1);
 if(!current){$('stage').replaceChildren();$('channels').replaceChildren();buttons.forEach(b=>b.disabled=true);$('progress').textContent='No more unanswered two-way cases';notice('Review complete for the available queue. Skipped cells remain blank.');drawState();return;}
 buttons[0].textContent=current.candidates[0];buttons[2].textContent=current.candidates[1];$('progress').textContent=current.case_id;
 showShared=current.show_shared??showShared;$('show-shared').checked=showShared;selected=1;drawPreview();
 if(!current.ready){$('stage').replaceChildren();notice('Blocked: '+current.missing_evidence+'. Retry or skip; no judgment was made.');}
 else notice(current.previous_choice?'Previous answer: '+current.previous_choice+' (history; preview starts neutral)':'Ready. Preview does not make a call.');controls();
}
async function next(){
 if(!prepared.length){notice('Preparing comparison images...');const result=await command('review.next',{count:1,capture:false,base_layers:{...baseLayers}});prepared=result.cases;}
 await show({cases:prepared.length?[prepared.shift()]:[]});
 previewCases=structuredClone(current?[current,...prepared]:[]);
}
async function save(){const r=await command('store.save',{});if(r.status!=='written'&&r.status!=='unchanged')throw new Error('Save not confirmed; retry before advancing');notice('Saved');return r;}
async function submit(choice,skip=false){
 if(readOnly){notice('Read-only preview: no judgments are published.');return;}
 const id=current?.presentation_id;if(!id||pendingAdvance)return;return run(async()=>{
  const r=await command('review.submit',{decisions:[{presentation_id:id,choice,...(skip?{skip:true}:{})}]});const receipt=r.receipts[0];
  if(receipt.status!=='accepted')throw new Error(receipt.reason||'Decision refused');pendingAdvance=true;await save();await next();
 });
}
async function start(settings){
 resetLookahead();config=structuredClone(settings);showShared=config.show_shared??false;const r=await command('review.start',{settings:config});counts=r.counts;warnings=r.warnings||[];blockedPairs=r.blocked_pairs||[];
 $('setup-counts').textContent=JSON.stringify(counts,null,2);$('setup-warnings').textContent=warnings.length?JSON.stringify(warnings,null,2):'None';$('blocked-pairs').replaceChildren();
 for(const pair of blockedPairs){const row=document.createElement('li');row.textContent=pair.labels.join(' / ')+' | '+pair.no_distinguishing.join(', ')+' | '+pair.count+(pair.reason?' | '+pair.reason:'');$('blocked-pairs').append(row);}
 if(!blockedPairs.length){const row=document.createElement('li');row.textContent='None';$('blocked-pairs').append(row);}
 $('operator-report').hidden=false;$('setup-report').hidden=true;$('operator-report').textContent='Operator setup report';if(!readOnly)await save();
 $('setup').hidden=true;$('folder-hint').hidden=true;$('workspace').hidden=false;await next();return r;
}
async function attach(directory){
 if(readOnly)throw new Error('Read-only preview: project folder access is disabled');
 let permission=await directory.queryPermission({mode:'readwrite'});if(permission!=='granted')permission=await directory.requestPermission({mode:'readwrite'});if(permission!=='granted')throw new Error('Read/write permission required');
 const dest=await V.projectIO.bind(directory,bundle.project,bundle.context);await store.choose(dest);project=directory;await command('store.load',{});fillColumns();notice('Project opened; saved annotations loaded.');
}
const projectPath=bundle.project?.root||'';
$('project-root').textContent=projectPath||'Project root is not configured';$('copy-project-root').disabled=!projectPath;
$('copy-project-root').onclick=async()=>{try{await navigator.clipboard.writeText(projectPath);notice('Project path copied');}catch(e){const range=document.createRange();range.selectNodeContents($('project-root'));window.getSelection().removeAllRanges();window.getSelection().addRange(range);notice('Project path selected; press Ctrl+C to copy.');}};
const pickerID='dasv-review-'+(await V.files.hash(bundle.project?.project_id||projectPath||bundle.context.dataset)).slice(0,20);
$('grant').onclick=()=>run(()=>attachDirectory());async function attachDirectory(){
 const handle=project||launch.projectHandle;
 if(handle&&await handle.queryPermission({mode:'readwrite'})==='granted')return attach(handle);
 await attach(await showDirectoryPicker({id:pickerID,mode:'readwrite',...(handle?{startIn:handle}:{})}));
}
$('start').onclick=()=>run(async()=>{
 if(!store.name())throw new Error('Open the DAS project folder first so judgments can be saved');
 const s={...config,columns:Array.from($('columns').selectedOptions,o=>o.value),output_column:$('output').value,consensus_column:$('consensus').value,reviewer:$('reviewer').value,seed:Number($('seed').value),presets:JSON.parse($('presets').value),styles:config.styles||{},nuclear_channel:$('nuclear-channel').value,schema_confirmed:$('schema').checked,padding:config.padding??40,pixels:config.pixels??256};await start(s);
});
for(const key of Object.keys(baseLayers))$('layer-'+key).onchange=()=>changeAppearance();
$('show-shared').onchange=()=>changeAppearance(true);
$('operator-report').onclick=()=>{const report=$('setup-report');report.hidden=!report.hidden;$('workspace').hidden=!report.hidden||!$('setup').hidden;$('operator-report').textContent=report.hidden?'Operator setup report':'Return to review';};
buttons.forEach((button,i)=>{
 button.onpointermove=e=>{const point=[e.clientX,e.clientY];if(!lastPointer||point[0]!==lastPointer[0]||point[1]!==lastPointer[1]){lastPointer=point;choose(i);}};
 button.onpointerdown=e=>{pointerDown=busy||pendingAdvance||e.detail>1?null:current?.presentation_id;};
 button.onclick=e=>{if(e.detail>1||pointerDown!==current?.presentation_id||busy)return;pointerDown=null;submit(i===1?'no_call':current.candidates[i===0?0:1]);};
});
document.addEventListener('keydown',e=>{
 const marker=e.target.matches?.('#channels input[data-marker]');
 if(e.ctrlKey||e.metaKey||e.altKey||(/^(INPUT|TEXTAREA|SELECT)$/.test(e.target.tagName)&&!marker)||!current?.ready||busy||pendingAdvance||$('workspace').hidden)return;
 if(marker&&e.key==='Enter'){e.preventDefault();return;}
 if(e.key==='Enter'&&e.target.tagName==='BUTTON')return;
 const key=e.key.toLowerCase();if(['a','arrowleft','d','arrowright'].includes(key)){e.preventDefault();choose(selected+(['a','arrowleft'].includes(key)?-1:1));}
 else if(e.key==='Enter'){e.preventDefault();if(!e.repeat&&!readOnly)submit(selected===1?'no_call':current.candidates[selected===0?0:1]);}
});
$('skip').onclick=()=>submit('skip',true);$('previous').onclick=()=>run(async()=>{await save();resetLookahead();await show(await command('review.previous',{capture:false}));});
$('save').onclick=()=>run(async()=>{const advance=pendingAdvance;await save();if(advance)await next();});
function setZoom(value){zoom=Math.max(1,Math.min(4,value));$('stage').style.setProperty('--review-zoom',zoom);$('stage').classList.toggle('inspect',zoom>1);}
$('inspect').onclick=()=>setZoom(zoom>1?1:2);
$('stage').addEventListener('wheel',e=>{if(e.ctrlKey||!current)return;e.preventDefault();setZoom(zoom*(e.deltaY<0?1.15:1/1.15));},{passive:false});
for(const [id,key]of [['mail-review','output_column'],['mail-consensus','consensus_column']])$(id).onclick=()=>run(async()=>{
 await save();if(!project)throw new Error('Open the DAS project folder to write mail');
 const source=V.query.resolve(engine.read().columns,config[key]),rows=[['column','index','label']];
 for(let offset=0;offset<source.count;offset+=1000){const c=engine.read({offset,limit:1000}).columns.find(c=>c.column===source.column);for(const [index,value]of Object.entries(c.values))rows.push([source.name,index,value]);}
 const path=await V.projectIO.mail(project,bundle.project.mailbox_relative,V.app.csv(rows));notice('Mail written: '+path+'; use Check Mail in DAS.');
});
$('export').onclick=()=>run(async()=>{const records=await Promise.all(engine.pending().map(r=>V.records.encode(r,bundle.context)));V.app.download(JSON.stringify({contract:'dasv.export',version:1,dataset:bundle.context.dataset,records}),'cell-review-edits.json');});
$('transcript').onclick=()=>run(async()=>{
 const t=await engine.transcript();t.images={};for(const e of t.entries){if(!e.ok||!e.summary?.capture)continue;const data=engine.captures()[e.operation];if(!data)continue;const bytes=Uint8Array.from(atob(data.split(',')[1]),c=>c.charCodeAt(0));const sha=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',bytes)),b=>b.toString(16).padStart(2,'0')).join('');t.images[sha]=data;e.summary.sha256=sha;}
 V.app.download(JSON.stringify(t),'cell-review-transcript.json');notice('Transcript exported with requested comparison images.');
});
for(const [id,key]of [['output','output_column'],['consensus','consensus_column'],['reviewer','reviewer'],['seed','seed']])if(config[key]!==undefined)$(id).value=config[key];
const nuclear=$('nuclear-channel'),empty=document.createElement('option');empty.value='';empty.textContent='Select a prepared nuclear channel';nuclear.append(empty);
for(const channel of Array.from(new Set(Object.values(bundle.scenes).flatMap(scene=>Object.keys(scene.channels||{})))).sort()){const option=document.createElement('option');option.value=channel;option.textContent=channel;nuclear.append(option);}nuclear.value=config.nuclear_channel||'';
$('presets').value=JSON.stringify(config.presets||[],null,2);$('schema').checked=config.schema_confirmed||false;fillColumns();controls();
window.DASV_SESSION=engine;window.DASV_REVIEW_APP={start:settings=>run(()=>start(settings)),next:()=>run(async()=>{if(pendingAdvance)await save();await next();}),choose,submit,save:async()=>{await waitLookahead();return save();},attach:directory=>run(()=>attach(directory)),observation:()=>current};
if(!readOnly&&launch.projectHandle)try{await attach(launch.projectHandle);}catch(e){notice('Open the project folder to save: '+e.message);}
let ready={ok:true,app:'cell_review',scene:null};
if(readOnly){
 let error=null;busy=true;controls();try{await start(config);}catch(e){error=e.message;}finally{busy=false;controls();}
 if(!error){topUp();await waitLookahead();error=lookaheadError;}
 const readyCount=previewCases.filter(c=>c.ready).length,ok=previewCases.length>0&&readyCount===previewCases.length;
 notice('READ-ONLY SMOKE: '+readyCount+'/'+previewCases.length+' cases ready. No judgments published; task outputs exist only in memory.'+(error?' Error: '+error:''));
 const canvas=$('stage').querySelector('canvas');
 ready={...ready,ok:ok&&!error,review_preview:true,read_only:true,counts,warnings,blocked_pairs:blockedPairs,case_count:previewCases.length,ready_count:readyCount,blocked_count:previewCases.length-readyCount,cases:previewCases,base_layers:baseLayers,judgments_published:0,
  show_shared:showShared,capture:{kind:'human_page',presentation_id:current?.presentation_id||null,choice:'no_call',canvas_size:canvas?[canvas.width,canvas.height]:null,engine_grid_capture:false},
  ...((ok&&!error)?{}:{error:error||(previewCases.length?'Review evidence is blocked':'No eligible two-way cases to preview')})};
 // Let the actual workspace paint before app_pilot captures its ready page.
 await new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve)));
}
$('DASV_APP_READY').textContent=JSON.stringify(ready);
})().catch(e=>{document.getElementById('notice').textContent='Error: '+e.message;document.getElementById('DASV_APP_READY').textContent=JSON.stringify({ok:false,error:e.message});});
