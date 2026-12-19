(async function(){
'use strict';const V=DASV,$=id=>document.getElementById(id),bundle=window.DASV_BUNDLE,launch=await V.app.launch();
if(launch.dataset&&launch.dataset!==bundle.context.dataset)throw new Error('Launch dataset differs');
const store=V.folder.create(bundle.context),engine=V.createSession(bundle.context,{columns:bundle.columns,scenes:bundle.scenes,records:launch.records||[],publish:store.publish,readStore:store.read,app:'cell_review',parent:launch.parent||null});
let config=structuredClone(launch.review_settings||window.DASV_CELL_REVIEW_SETTINGS||{}),current=null,selected=1,busy=false,project=null,pointerDown=null,lastPointer=null,prepared=[],zoom=1;
const buttons=Array.from(document.querySelectorAll('#choices button')),notice=t=>$('notice').textContent=t;
const drawState=()=>{$('DASV_CELL_REVIEW_STATE').textContent=JSON.stringify({case:current,selected,busy,save_pending:engine.pending().length});};
function controls(){for(const b of buttons)b.disabled=busy||!current?.ready;for(const id of ['skip','previous','start'])$(id).disabled=busy;drawState();}
async function command(name,args){const r=await engine.do(name,args,{operation:crypto.randomUUID()});if(!r.ok)throw new Error(r.error);return r.result;}
async function run(fn){if(busy)return;busy=true;controls();try{return await fn();}catch(e){notice('Error: '+e.message);return null;}finally{busy=false;controls();}}
function fillColumns(){const names=config.columns||Array.from($('columns').selectedOptions,o=>o.value);$('columns').replaceChildren();for(const c of engine.read().columns.filter(c=>c.value_type==='text')){const o=document.createElement('option');o.value=c.name;o.textContent=c.name;o.selected=names.includes(c.name);$('columns').append(o);}}
function choose(side,record=true){
 if(busy||!current?.ready)return;const next=Math.max(0,Math.min(2,side));if(record&&next===selected)return;selected=next;buttons.forEach((b,i)=>{b.classList.toggle('selected',i===selected);b.setAttribute('aria-pressed',String(i===selected));});
 const choice=selected===1?'no_call':current.candidates[selected===0?0:1],canvas=engine.reviewCanvas(current.presentation_id,choice);
 if(canvas)$('stage').replaceChildren(canvas);
 const shown=current.previews[selected===1?0:selected===0?1:2];
 $('channels').replaceChildren();for(const slot of shown){const span=document.createElement('span');span.textContent=slot.channel+' x'+slot.gain+' ';span.style.color=slot.color;$('channels').append(span);}
 $('channels').append(document.createTextNode('| segmentation boundaries | white target'));drawState();
 if(record)command('review.preview',{presentation_id:current.presentation_id,choice}).catch(e=>notice(e.message));
}
async function show(result){
 current=result.cases[0]||null;pointerDown=null;setZoom(1);
 if(!current){$('stage').replaceChildren();buttons.forEach(b=>b.disabled=true);$('progress').textContent='No more unanswered two-way cases';notice('Review complete for the available queue. Skipped cells remain blank.');drawState();return;}
 buttons[0].textContent=current.candidates[0];buttons[2].textContent=current.candidates[1];$('progress').textContent=current.case_id;
 selected=1;const wasBusy=busy;busy=false;choose(1,false);busy=wasBusy;
 if(!current.ready){$('stage').replaceChildren();notice('Blocked: '+current.missing_evidence+'. Retry or skip; no judgment was made.');}
 else notice(current.previous_choice?'Previous answer: '+current.previous_choice+' (history; preview starts neutral)':'Ready. Preview does not make a call.');controls();
}
async function next(){
 if(!prepared.length){notice('Preparing comparison images...');const result=await command('review.next',{count:3,capture:false});prepared=result.cases;}
 await show({cases:prepared.length?[prepared.shift()]:[]});
}
async function save(){const r=await command('store.save',{});if(r.status!=='written'&&r.status!=='unchanged')throw new Error('Save not confirmed; retry before advancing');notice('Saved');return r;}
async function submit(choice,skip=false){
 const id=current?.presentation_id;if(!id)return;return run(async()=>{
  const r=await command('review.submit',{decisions:[{presentation_id:id,choice,...(skip?{skip:true}:{})}]});const receipt=r.receipts[0];
  if(receipt.status!=='accepted')throw new Error(receipt.reason||'Decision refused');await save();await next();
 });
}
async function start(settings){
 config=structuredClone(settings);const r=await command('review.start',{settings:config});await save();
 $('setup').hidden=true;$('workspace').hidden=false;await next();return r;
}
async function attach(directory){
 let permission=await directory.queryPermission({mode:'readwrite'});if(permission!=='granted')permission=await directory.requestPermission({mode:'readwrite'});if(permission!=='granted')throw new Error('Read/write permission required');
 const dest=await V.projectIO.bind(directory,bundle.project,bundle.context);await store.choose(dest);project=directory;await command('store.load',{});fillColumns();notice('Project opened; saved annotations loaded.');
}
$('grant').onclick=()=>run(()=>attachDirectory());async function attachDirectory(){await attach(await showDirectoryPicker({mode:'readwrite'}));}
$('start').onclick=()=>run(async()=>{
 if(!store.name())throw new Error('Open the DAS project folder first so judgments can be saved');
 const s={...config,columns:Array.from($('columns').selectedOptions,o=>o.value),output_column:$('output').value,consensus_column:$('consensus').value,reviewer:$('reviewer').value,seed:Number($('seed').value),presets:JSON.parse($('presets').value),styles:config.styles||{},schema_confirmed:$('schema').checked,padding:config.padding??40,pixels:config.pixels??384};await start(s);
});
buttons.forEach((button,i)=>{
 button.onpointermove=e=>{const point=[e.clientX,e.clientY];if(!lastPointer||point[0]!==lastPointer[0]||point[1]!==lastPointer[1]){lastPointer=point;choose(i);}};
 button.onpointerdown=e=>{pointerDown=busy||e.detail>1?null:current?.presentation_id;};
 button.onclick=e=>{if(e.detail>1||pointerDown!==current?.presentation_id||busy)return;pointerDown=null;submit(i===1?'no_call':current.candidates[i===0?0:1]);};
});
document.addEventListener('keydown',e=>{
 if(e.ctrlKey||e.metaKey||e.altKey||/^(INPUT|TEXTAREA|SELECT)$/.test(e.target.tagName)||!current?.ready||busy)return;
 const key=e.key.toLowerCase();if(['a','arrowleft','d','arrowright'].includes(key)){e.preventDefault();choose(selected+(['a','arrowleft'].includes(key)?-1:1));}
 else if(e.key==='Enter'){e.preventDefault();if(!e.repeat)submit(selected===1?'no_call':current.candidates[selected===0?0:1]);}
});
$('skip').onclick=()=>submit('skip',true);$('previous').onclick=()=>run(async()=>{await save();prepared=[];await show(await command('review.previous',{capture:false}));});
$('save').onclick=()=>run(async()=>{await save();await next();});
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
$('presets').value=JSON.stringify(config.presets||[],null,2);$('schema').checked=config.schema_confirmed||false;fillColumns();controls();
window.DASV_SESSION=engine;window.DASV_REVIEW_APP={start,next,choose,submit,save,attach,observation:()=>current};
if(launch.projectHandle)try{await attach(launch.projectHandle);}catch(e){notice('Open the project folder to save: '+e.message);}
$('DASV_APP_READY').textContent=JSON.stringify({ok:true,app:'cell_review',scene:null});
})().catch(e=>{document.getElementById('notice').textContent='Error: '+e.message;document.getElementById('DASV_APP_READY').textContent=JSON.stringify({ok:false,error:e.message});});
