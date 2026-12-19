// Source-blind two-candidate review. Scientific edits still belong to the record engine.
(function(root){
'use strict';const V=root.DASV,C=V.contracts,copy=x=>structuredClone(x),MISSING='',NO_CALL='no_call',CAPTION=76;
function random(seed){let a=seed>>>0;return ()=>{a=(a+0x6d2b79f5)>>>0;let t=Math.imul(a^(a>>>15),a|1);t^=t+Math.imul(t^(t>>>7),t|61);return ((t^(t>>>14))>>>0)/4294967296;};}
function ordered(value){if(Array.isArray(value))return value.map(ordered);if(C.dictionary(value))return Object.fromEntries(Object.keys(value).sort(C.compare).map(k=>[k,ordered(value[k])]));return value;}
function install(api,env,initial){
 const {context,built,state,records,label,stage,baseURL,scenes}=env;
 const renderer=V.render.create(context,scenes,baseURL),frames=new Map(),captures=new Map();let task=initial?copy(initial):null;
 let boundHash=null;
 const inputHash=()=>boundHash||(boundHash=V.files.hash(JSON.stringify(ordered([context.dataset,context.cell_index_rev,context.scenes,
  Object.fromEntries(Object.entries(scenes).map(([scene,v])=>[scene,{labels:v.labels,geometry:v.geometry?.sha256,channels:Object.fromEntries(Object.entries(v.channels||{}).map(([k,r])=>[k,r.sha256]))}]))]))));
 const blank=v=>v===null||v===undefined||(typeof v==='string'&&!v.trim());
 function settings(s){
  C.fields(s,['columns','output_column','consensus_column','reviewer','seed','presets','styles','schema_confirmed','padding','pixels'],'review settings');
  if(!Array.isArray(s.columns)||s.columns.length<2||s.columns.length>999||new Set(s.columns).size!==s.columns.length)throw new Error('Choose 2..999 distinct annotation columns');
  s.columns.forEach(c=>C.text(c,'annotation column'));for(const k of ['output_column','consensus_column','reviewer'])C.text(s[k],k);
  if(s.output_column===s.consensus_column||[s.output_column,s.consensus_column].some(n=>n!==n.trim()))throw new Error('Use two distinct unpadded output names');
  if(!Number.isInteger(s.seed)||s.seed<0||s.seed>4294967295||typeof s.schema_confirmed!=='boolean')throw new Error('Review seed must be uint32; schema_confirmed must be boolean');
  if(!Number.isFinite(s.padding)||s.padding<0||s.padding>4096||!Number.isInteger(s.pixels)||s.pixels<96||s.pixels>768)throw new Error('Invalid review crop/pixel settings');
  if(!Array.isArray(s.presets)||!C.dictionary(s.styles))throw new Error('Review presets/styles must be explicit');
  const map=new Map();for(const p of s.presets){
   C.fields(p,['labels','markers'],'preset');
   if(!Array.isArray(p.labels)||!p.labels.length||!Array.isArray(p.markers)||!p.markers.length||new Set(p.markers).size!==p.markers.length)throw new Error('Preset needs spellings and distinct markers');
   p.markers.forEach(m=>C.text(m,'marker'));for(const spelling of p.labels){C.text(spelling,'label spelling');if(map.has(spelling))throw new Error('Label matches multiple presets: '+spelling);map.set(spelling,p.markers.slice());}
  }
  for(const style of Object.values(s.styles)){C.fields(style,['color','gain'],'channel style');V.render.color(style.color);if(!Number.isFinite(style.gain)||style.gain<0||style.gain>100)throw new Error('Invalid channel gain');}
  return map;
 }
 const sources=async()=>{if(!task)throw new Error('Start a review task first');if(task.input_hash!==await inputHash())throw new Error('Review cell/image mapping changed; use a fresh task');const cols=state().columns;for(const ref of task.sources){const c=V.query.resolve(cols,ref.column);if(c.revision!==ref.revision)throw new Error('Review inputs changed; start a fresh task with new outputs');}
  for(const name of [task.settings.output_column,task.settings.consensus_column])if(cols.filter(c=>c.name===name||c.base_name===name).length!==1)throw new Error('Review output is missing or forked; resolve it before continuing');return cols;};
 function rootRecord(column){let r=records().find(r=>r.id===column.revision);const all=new Map(records().map(r=>[r.id,r]));while(r&&r.parent!==null)r=all.get(r.parent);return r;}
 function makeLabel(name,changes,operation,owner){const r=label({column:name,changes,value_type:'text'},operation).record;r.by=owner;return r;}
 async function prepare(s,operation){
  const mapping=settings(s),cols=state().columns,inputs=s.columns.map(c=>V.query.resolve(cols,c));
  if(inputs.some(c=>c.value_type!=='text')||new Set(inputs.map(c=>c.column)).size!==inputs.length)throw new Error('Choose distinct text annotation columns');
  if(inputs.some(c=>[s.output_column,s.consensus_column].includes(c.name)||[s.output_column,s.consensus_column].includes(c.column)))throw new Error('Outputs cannot be input columns');
  const refs=inputs.map(c=>({column:c.column,revision:c.revision}));
  const input_hash=await inputHash(),id=(await V.files.hash(JSON.stringify(ordered([input_hash,refs,s])))).slice(0,32),owner='cell-review:'+id+':seed='+s.seed+':'+s.reviewer;
  if(task){if(task.id!==id)throw new Error('Another review task is active');await sources();return {existing:true,task};}
  const queue=[],consensus={},review={},vocab=inputs.map(()=>new Set()),counts={eligible:0,consensus:0,multiway:0,incomplete:0};
  for(const [scene,ids]of Object.entries(context.scenes)){
   await built.ensure(inputs,[scene]);
   ids.forEach((obs,i)=>{
    const values=inputs.map((c,j)=>{const v=built.value(c,obs).value;if(!blank(v))vocab[j].add(v);return v;});
    consensus[obs]=MISSING;review[obs]=MISSING;
    if(values.some(blank)){counts.incomplete++;return;}
    const options=Array.from(new Set(values)).sort(C.compare);
    if(options.includes(NO_CALL))throw new Error('Candidate collides with reserved no_call');
    if(options.length===1){consensus[obs]=options[0];counts.consensus++;}
    else if(options.length===2){queue.push({obs,scene,label:scenes[scene]?.labels?.[i],options});counts.eligible++;}
    else counts.multiway++;
   });
  }
  const all=Array.from(new Set(vocab.flatMap(v=>Array.from(v)))).sort(C.compare);
  if(all.includes(NO_CALL))throw new Error('Candidate collides with reserved no_call');
  const warnings=inputs.map((c,i)=>({column:c.name,missing_labels:all.filter(l=>!vocab[i].has(l))})).filter(w=>w.missing_labels.length);
  const absent=all.filter(l=>!mapping.has(l));if(absent.length)throw new Error('Missing marker presets: '+JSON.stringify(absent)+' | vocabulary differences: '+JSON.stringify(warnings)+' | counts: '+JSON.stringify(counts));
  if(warnings.length&&!s.schema_confirmed)throw new Error('Label vocabularies differ; standardize upstream or confirm comparable meanings: '+JSON.stringify(warnings));
  const rng=random(s.seed);for(let i=queue.length-1;i>0;i--){const j=Math.floor(rng()*(i+1));[queue[i],queue[j]]=[queue[j],queue[i]];}
  queue.forEach((c,i)=>{if(rng()<.5)c.options.reverse();c.id='c'+i.toString(36);});
  const outputs=[s.output_column,s.consensus_column].map(name=>cols.filter(c=>c.name===name||c.base_name===name||c.column===name));
  const edits=[];if(outputs.some(m=>m.length)){
   if(outputs.some(m=>m.length!==1)||outputs.some(m=>m[0].value_type!=='text'||rootRecord(m[0])?.by!==owner))throw new Error('Review output already exists or belongs to another task');
  }else{edits.push(makeLabel(s.output_column,review,await V.files.hash(operation+':review'),owner),makeLabel(s.consensus_column,consensus,await V.files.hash(operation+':consensus'),owner));}
  const t={id,input_hash,owner,settings:copy(s),sources:refs,queue,counts,warnings,cursor:0,serial:0,issued:{},receipts:{},history:[],deferred:[]};
  return {task:t,edits};
 }
 function getIssued(id){if(!task||!C.own(task.issued,id))throw new Error('Unknown/stale presentation');return task.issued[id];}
 function publicCase(p){const c=task.queue[p.index],mapping=settings(task.settings),sets=c.options.map(l=>mapping.get(l)),channels=[Array.from(new Set(sets.flat())),...sets];return {case_id:c.id,presentation_id:p.id,candidates:c.options.slice(),ready:p.ready,missing_evidence:p.error||null,selected:p.selected,
  previews:channels.map(list=>list.map(channel=>({channel,...(task.settings.styles[channel]||{color:V.render.categoryColor(channel),gain:1})}))),region:frames.get(p.id)?.region||null,size:[task.settings.pixels,task.settings.pixels],target:'white outline',
  previous_choice:p.previous??null,actions:p.ready?[...c.options,NO_CALL,'skip']:['skip']};}
 function issue(index){const c=task.queue[index],id='p'+task.id+'_'+index+'_'+task.serial++;const p={id,index,ready:false,selected:NO_CALL,error:null};task.issued[id]=p;return p;}
 async function renderCase(p){
  if(frames.has(p.id))return frames.get(p.id);
  const c=task.queue[p.index],s=task.settings,map=settings(s);
  try{
   const markers=Array.from(new Set(c.options.flatMap(o=>map.get(o))));const missing=markers.filter(m=>!C.own(scenes[c.scene]?.channels||{},m));
   if(missing.length)throw new Error('Unavailable channels: '+missing.join(', '));
   const geometry=await renderer.geometry(c.scene),b=V.geometry.cell(geometry,c.label).bounds;
   const [W,H]=scenes[c.scene].size,pad=s.padding,x=Math.max(0,b[0]-pad),y=Math.max(0,b[1]-pad),x1=Math.min(W,b[2]+pad),y1=Math.min(H,b[3]+pad),region=[x,y,x1-x,y1-y];
   const neighbors=geometry.labels.filter((label,i)=>{const v=geometry.bounds[i];return v[2]>x&&v[0]<x1&&v[3]>y&&v[1]<y1;}).map(label=>({label,color:'#666666'}));
   const images=[];for(const chosen of [markers,map.get(c.options[0]),map.get(c.options[1])]){
    const spec={id:'review',scene:c.scene,region,size:[s.pixels,s.pixels],slots:chosen.map(channel=>({channel,...(s.styles[channel]||{color:V.render.categoryColor(channel),gain:1})})),overlay:null,
     highlight:[{selection:'neighbors',color:'#666666',opacity:.7,style:'outline'},{selection:'target',color:'#ffffff',opacity:1,style:'outline'}]};
    const result=await renderer.renderPanel(spec,[],[neighbors,[{label:c.label,color:'#ffffff'}]]);images.push(result.canvas);
   }
   p.ready=true;p.error=null;const frame={images,region,channels:[markers,map.get(c.options[0]),map.get(c.options[1])]};frames.set(p.id,frame);
   while(frames.size>8)frames.delete(frames.keys().next().value);return frame;
  }catch(e){p.ready=false;p.error=String(e.message||e);return null;}
 }
 function grid(list,operation){
  const size=task.settings.pixels,row=size+CAPTION,W=size*3,H=row*list.length;if(W>4096||H>4096||W*H>16777216)throw new Error('Review batch exceeds capture limit; reduce count/pixels');
  const canvas=document.createElement('canvas');canvas.width=W;canvas.height=H;const ctx=canvas.getContext('2d');ctx.fillStyle='#11151a';ctx.fillRect(0,0,W,H);ctx.font='12px sans-serif';ctx.fillStyle='#eee';
  list.forEach((p,i)=>{const c=task.queue[p.index],frame=frames.get(p.id);[NO_CALL,...c.options].forEach((label,j)=>{
   const title=(j===0?'Neither':(j===1?'Left: ':'Right: ')+label);ctx.font='12px sans-serif';ctx.fillStyle='#eee';ctx.fillText(title,j*size+5,i*row+16,size-10);ctx.fillStyle='#aab4bc';ctx.fillText(c.id+' | white target',j*size+5,i*row+33,size-10);
   let x=5,y=49;ctx.font='10px sans-serif';for(const slot of publicCase(p).previews[j]){const text=slot.channel+' x'+slot.gain+' ',w=ctx.measureText(text).width;if(x+w>size-5){x=5;y+=14;}if(y>65){ctx.fillStyle='#aaa';ctx.fillText('...',j*size+size-20,i*row+64);break;}ctx.fillStyle=slot.color;ctx.fillText(text,j*size+x,i*row+y,size-x-5);x+=w;}
   if(frame)ctx.drawImage(frame.images[j],j*size,i*row+CAPTION);else{ctx.fillStyle='#ff8c75';ctx.fillText(p.error||'Blocked',j*size+5,i*row+CAPTION+22,size-10);}
  });});captures.set(operation,canvas.toDataURL('image/png'));return {capture:operation,size:[W,H]};
 }
 const register=(name,args,required,help,validate,run,example)=>api.command(name,{args,required,schema:Object.fromEntries(args.map(k=>[k,k])),help,example,
  validate:async(a,operation)=>({value:await validate(a,operation),operation}),preview:()=>({status:'validated_only'}),run:r=>run(r.value,r.operation)});
 register('review.start',['settings'],['settings'],'Prepare seeded two-way curation and initialize two new outputs; source details are operator-only.',
  (a,op)=>prepare(a.settings,op),r=>{if(!r.existing){(r.edits||[]).forEach(stage);task=r.task;}return {task_id:task.id,counts:copy(task.counts),warnings:copy(task.warnings),missing_value:MISSING,no_call:NO_CALL};},
  {settings:{}});
 register('review.next',['count','capture'],[],'Return up to eight source-blind presentations and a labelled PNG by default; human display may disable PNG encoding.',
  async a=>{await sources();const count=a.count??1,capture=a.capture??true;if(typeof capture!=='boolean'||!Number.isInteger(count)||count<1||count>8||count*(task.settings.pixels+CAPTION)>4096)throw new Error('Batch count must fit 1..8 cases and capture bounds');return {count,capture};},
  async({count,capture},operation)=>{const cols=await sources(),output=V.query.resolve(cols,task.settings.output_column),list=Object.values(task.issued).slice(0,count);
   while(list.length<count&&(task.deferred.length||task.cursor<task.queue.length)){const index=task.deferred.length?task.deferred.shift():task.cursor++,c=task.queue[index];if(!blank(built.value(output,c.obs).value))continue;list.push(issue(index));}
   for(const p of list)await renderCase(p);return {cases:list.map(publicCase),remaining:task.queue.length-task.cursor,...(list.length&&capture?grid(list,operation):{})};},{});
 register('review.preview',['presentation_id','choice'],['presentation_id','choice'],'Select an already-prepared preview without labelling.',
  a=>{const p=getIssued(a.presentation_id);if(![...task.queue[p.index].options,NO_CALL].includes(a.choice))throw new Error('Invalid preview');return {p,choice:a.choice};},
  r=>{r.p.selected=r.choice;return publicCase(r.p);},{presentation_id:'presentation',choice:NO_CALL});
 register('review.submit',['decisions'],['decisions'],'Stage exact labels/no_call or skip; return an independent receipt per presentation.',
  async a=>{await sources();if(!Array.isArray(a.decisions)||!a.decisions.length||a.decisions.length>8)throw new Error('Submit 1..8 decisions');return copy(a.decisions);},
  (decisions,operation)=>{
   const receipts=[],changes={},accepted=[],seen=new Set();for(const d of decisions){
    try{C.fields(d,['presentation_id','choice',...(C.own(d,'skip')?['skip']:[])],'decision');C.text(d.presentation_id,'presentation');
     if(C.own(d,'skip')&&typeof d.skip!=='boolean')throw new Error('skip must be boolean');
     if(seen.has(d.presentation_id))throw new Error('Repeated presentation in batch');seen.add(d.presentation_id);
     const old=task.receipts[d.presentation_id];if(old){if(old.choice!==d.choice||Boolean(d.skip)!==Boolean(old.explicit_skip))throw new Error('Already submitted; use Previous/Edit');receipts.push({...copy(old),duplicate:true});continue;}
     const p=getIssued(d.presentation_id),c=task.queue[p.index];if(![...c.options,NO_CALL,'skip'].includes(d.choice))throw new Error('Choice is not a candidate/no_call/skip');
     const skipped=d.skip===true||(d.choice==='skip'&&!c.options.includes('skip'));
     if(!skipped&&!p.ready)throw new Error('Evidence is not ready');
     changes[c.obs]=skipped?MISSING:d.choice;accepted.push({p,choice:d.choice,skipped,explicit_skip:d.skip===true});
     receipts.push({presentation_id:p.id,choice:d.choice,skipped,status:'accepted',duplicate:false});
    }catch(e){receipts.push({presentation_id:d?.presentation_id??null,status:'refused',reason:String(e.message||e)});}
   }
   if(Object.keys(changes).length){const edit=makeLabel(task.settings.output_column,changes,operation,task.owner);stage(edit);}
   for(const {p,choice,skipped,explicit_skip}of accepted){task.receipts[p.id]={presentation_id:p.id,choice,skipped,explicit_skip,status:'accepted',duplicate:false};task.history.push({index:p.index,choice});delete task.issued[p.id];frames.delete(p.id);}
   return {receipts};
  },{decisions:[{presentation_id:'presentation',choice:NO_CALL}]});
 register('review.previous',['capture'],[],'Reopen the previous answer; amendment is a normal successor edit.',
  async a=>{await sources();if(typeof (a.capture??true)!=='boolean')throw new Error('capture must be boolean');if(!task.history.length)throw new Error('No previous decision');return {last:task.history.at(-1),capture:a.capture??true};},
  async({last,capture},operation)=>{
   const output=V.query.resolve(state().columns,task.settings.output_column);
   for(const p of Object.values(task.issued)){if(blank(built.value(output,task.queue[p.index].obs).value)&&!task.deferred.includes(p.index))task.deferred.push(p.index);frames.delete(p.id);}
   task.issued={};task.history.pop();const p=issue(last.index);p.previous=last.choice;await renderCase(p);return {cases:[publicCase(p)],...(capture?grid([p],operation):{})};},{});
 api.reviewCanvas=(id,choice)=>{const p=getIssued(id),at=choice===NO_CALL?0:task.queue[p.index].options.indexOf(choice)+1;if(choice!==NO_CALL&&at<1)throw new Error('Invalid preview');return frames.get(id)?.images[at]||null;};
 return {snapshot:()=>task?copy(task):null,captures:()=>Object.fromEntries(captures),release:id=>captures.delete(id)};
}
V.cellReview={install};
})(window);
