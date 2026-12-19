(function(root){
'use strict';const V=root.DASV,$=id=>document.getElementById(id);V.apps={};
function option(value,label){const o=document.createElement('option');o.value=value;o.textContent=label;return o;}
function csv(rows){return rows.map(row=>row.map(v=>'"'+String(v??'').replaceAll('"','""')+'"').join(',')).join('\r\n')+'\r\n';}
function parseCSV(text){
 const rows=[];let row=[],field='',quoted=false;
 for(let i=0;i<text.length;i++){const c=text[i];if(c==='"'){if(quoted&&text[i+1]==='"'){field+='"';i++;}else quoted=!quoted;}
 else if(c===','&&!quoted){row.push(field);field='';}else if((c==='\r'||c==='\n')&&!quoted){if(c==='\r'&&text[i+1]==='\n')i++;row.push(field);if(row.some(v=>v!==''))rows.push(row);row=[];field='';}else field+=c;}
 if(quoted)throw new Error('Unclosed CSV quote');if(field||row.length){row.push(field);rows.push(row);}return rows;
}
function download(text,name,type='application/json'){const url=URL.createObjectURL(new Blob([text],{type})),link=document.createElement('a');link.href=url;link.download=name;link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);}
async function launch(){
 if(root.DASV_LAUNCH)return root.DASV_LAUNCH;
 const params=new URLSearchParams(location.search),scene=params.get('scene'),nonce=params.get('launch');
 if(!nonce)return {scene};if(!opener)throw new Error('Editor launch requires its main viewer');
 return new Promise((resolve,reject)=>{
 const clean=()=>{clearTimeout(timer);removeEventListener('message',receive);removeEventListener('messageerror',retry);};
 const timer=setTimeout(()=>{clean();reject(new Error('Main viewer did not provide the editor launch snapshot'));},5000);
 const receive=e=>{if(e.source!==opener||e.data?.kind!=='dasv.launch'||e.data.nonce!==nonce)return;clean();opener.postMessage({kind:'dasv.launched',nonce},'*');resolve(e.data.launch);};
 const retry=e=>{if(e.source===opener)opener.postMessage({kind:'dasv.ready',nonce,withoutHandle:true},'*');};
 addEventListener('message',receive);addEventListener('messageerror',retry);opener.postMessage({kind:'dasv.ready',nonce},'*');});
}
function create(bundle,input){
 if(input.dataset&&input.dataset!==bundle.context.dataset)throw new Error('Launch dataset differs');
 const store=V.folder.create(bundle.context),engine=V.createSession(bundle.context,{columns:bundle.columns,scenes:bundle.scenes,records:input.records||[],publish:store.publish,readStore:store.read,
   app:document.body.dataset.app||'core',parent:input.parent||null});
 const h={bundle,input,engine,store,busy:false,actions:[],sketch:()=>null,vertex:()=>{},afterStore:async()=>{},prepareEdits:async()=>{},update:async()=>{}};
 h.notice=text=>$('notice').textContent=text;
 h.command=async(name,args)=>{const r=await engine.do(name,args,{operation:crypto.randomUUID()});if(!r.ok)throw new Error(r.error);return r.result;};
 h.state=()=>{const read=engine.read();h.panels.update(read.view);$('state').textContent=JSON.stringify(read,null,2);$('status').textContent=read.pending+' pending edits | '+read.view.panels.length+' scene(s)'+(read.view.stale?' | stale: refresh':'');};
 h.run=async(action,{settle=true}={})=>{if(h.busy)return false;h.busy=true;const controls=Array.from(document.querySelectorAll('button,input,select'),n=>[n,n.disabled]);controls.forEach(([n])=>n.disabled=true);
 try{if(settle)await h.panels.settle();else h.panels.cancel();await action();h.state();return true;}catch(e){h.panels.cancel();h.state();h.notice('Error: '+e.message);return false;}finally{h.busy=false;controls.forEach(([n,d])=>n.disabled=d);}};
 h.panels=V.panels.create({engine,container:$('panels'),run:h.run,command:h.command,busy:()=>h.busy,sceneSize:scene=>bundle.scenes[scene].size,onZoom:text=>$('zoom-level').textContent=text,actions:h.actions,sketch:()=>h.sketch(),vertex:(...a)=>h.vertex(...a),sketchMessage:h.notice,message:h.notice});
 $('dataset').textContent=bundle.context.dataset;$('project').textContent=bundle.project?.root||'';$('store-path').textContent=bundle.project?.annotation_store||'No project annotation store configured';
 const available=Object.keys(bundle.scenes[Object.keys(bundle.context.scenes)[0]].channels),preferred=['CD31','CD45','Ecad','Vim'];
 const defaults=[...preferred.map(p=>available.find(n=>n.toLowerCase()===p.toLowerCase())).filter(Boolean),...available];const names=Array.from(new Set(defaults));h.slots=[];
 for(let i=0;i<4;i++){const row=document.createElement('div');row.className='slot';const select=document.createElement('select');select.append(option('','(none)'));available.forEach(n=>select.append(option(n,n)));
 const chosen=input.slots?.[i];select.value=chosen?.channel||names[i]||'';if(chosen?.channel===null)select.value='';
 const color=document.createElement('input');color.type='color';color.value=chosen?.color||['#ff0000','#00ff00','#0000ff','#ff9800'][i];const gain=document.createElement('input');gain.type='number';gain.min=0;gain.max=100;gain.step=.1;gain.value=chosen?.gain??1;
 const slot={select,color,gain,previous:select.value};select.onchange=()=>{const other=h.slots.find(s=>s!==slot&&s.select.value&&s.select.value===select.value);if(other){other.select.value=slot.previous;other.previous=slot.previous;}slot.previous=select.value;};row.append(select,color,gain);$('slots').append(row);h.slots.push(slot);}
 h.imageSlots=()=>h.slots.map(s=>({channel:s.select.value||null,color:s.color.value,gain:Number(s.gain.value)}));
 h.fillColumns=()=>{const before=$('overlay').value;$('overlay').replaceChildren(option('','None'));engine.read().columns.filter(c=>c.value_type==='text').forEach(c=>$('overlay').append(option(c.name,c.name)));$('overlay').value=before||(input.overlay??(document.body.dataset.app==='main'?'':'predicted_class'));};h.fillColumns();
 // The study view opens with no fill overlay (subset outlines are its default layer); editors inherit the launcher's choice.
 h.overlay=()=>$('overlay').value?{column:$('overlay').value,opacity:Number($('opacity').value)}:null;
 h.panel=(scene,id='scene',extra={})=>({id,scene,region:'full',size:[512,512],slots:h.imageSlots(),overlay:h.overlay(),...extra});
 h.reload=async()=>{const r=await h.command('store.load',{});h.fillColumns();await h.afterStore();h.notice('Loaded '+r.loaded+' records. '+JSON.stringify(r.errors));};
 h.attachProject=async(directory,request=false)=>{
   let permission=await directory.queryPermission({mode:'readwrite'});
   if(permission!=='granted'&&request)permission=await directory.requestPermission({mode:'readwrite'});
   if(permission!=='granted')throw new Error('Project folder needs a read/write grant in this tab');
   const target=await V.projectIO.bind(directory,bundle.project,bundle.context);await store.choose(target);h.projectHandle=directory;
 };
 $('grant').onclick=()=>h.run(async()=>{await h.attachProject(await showDirectoryPicker({mode:'readwrite'}),true);await h.reload();},{settle:false});
 $('save').onclick=()=>h.run(async()=>{await h.prepareEdits();const r=await h.command('store.save',{});h.notice(r.status==='unchanged'?'No unsaved annotations.':'Annotations saved in '+bundle.project.annotation_store);},{settle:false});
 $('refresh').onclick=()=>h.run(()=>h.reload(),{settle:false});
 for(const action of ['in','out','fit','match'])$('zoom-'+action).onclick=()=>h.run(()=>h.panels.zoom(action));
 $('export').onclick=()=>h.run(async()=>{await h.prepareEdits();const records=await Promise.all(engine.pending().map(r=>V.records.encode(r,bundle.context)));download(JSON.stringify({contract:'dasv.export',version:1,dataset:bundle.context.dataset,records}),'dasv-edits-'+Date.now()+'.json');},{settle:false});
 $('mail').onclick=()=>h.run(async()=>{await h.prepareEdits();const c=V.query.resolve(engine.read().columns,$('mail-column').value);if(c.value_type!=='text'||!c.count)throw new Error('Choose a text annotation column with changes');const rows=[['column','index','label']];
 for(let offset=0;offset<c.count;offset+=1000)for(const [id,value]of Object.entries(engine.read({offset,limit:1000}).columns.find(s=>s.revision===c.revision).values)){if(id!==id.trim()||c.name!==c.name.trim()||value===null)throw new Error('Mailbox cannot preserve padded names/indexes or nulls');rows.push([c.name,id,value]);}
 const text=csv(rows);let failure='Project folder not granted or configured mailbox is outside it';
 if(h.projectHandle&&bundle.project.mailbox_relative)try{const path=await V.projectIO.mail(h.projectHandle,bundle.project.mailbox_relative,text);h.notice('Annotation mail written to '+path+'; use Check Mail in DAS.');return;}catch(e){failure=e.message;}
 download(text,'ifa_roi_patch_'+Date.now()+'_'+crypto.randomUUID()+'.csv','text/csv');h.notice('Direct mail not confirmed: '+failure+'. Downloaded fallback; check the mailbox before importing it manually.');},{settle:false});
 // Recording lives in memory; it only persists when the user exports it.
 $('transcript').onclick=()=>h.run(async()=>{const t=await engine.transcript();download(JSON.stringify(t),'dasv-transcript-'+t.header.app+'-'+t.header.session+'.json');h.notice('Transcript exported ('+t.entries.length+' steps). Open it in the replay player.');},{settle:false});
 $('collapse').onclick=()=>{const hidden=!$('control-body').hidden;$('control-body').hidden=hidden;$('controls').style.width=hidden?'90px':'300px';$('collapse').textContent=hidden?'Expand':'Collapse Controls';};
 h.applyImage=async()=>{const view=engine.snapshot().view;view.panels=view.panels.map(p=>({...p,slots:h.imageSlots(),overlay:h.overlay()}));await h.command('view.set',view);};$('apply').onclick=()=>{clearTimeout(applyTimer);h.run(h.applyImage);};
 // Image controls also apply themselves once they have been left alone for 2 s.
 let applyTimer=null;
 const scheduleApply=()=>{clearTimeout(applyTimer);applyTimer=setTimeout(function fire(){if(!engine.read().view.panels.length)return;if(h.busy){applyTimer=setTimeout(fire,500);return;}h.run(h.applyImage);},2000);};
 for(const node of [...h.slots.flatMap(s=>[s.select,s.color,s.gain]),$('overlay'),$('opacity')])node.addEventListener(node.tagName==='SELECT'?'change':'input',scheduleApply);
 return h;
}
async function start(){
 const ready=document.createElement('pre');ready.id='DASV_APP_READY';ready.hidden=true;document.body.append(ready);
 try{const input=await launch(),h=create(root.DASV_BUNDLE,input);root.DASV_SESSION=h.engine;root.DASV_APP=h;
 let grantNotice='';if(input.projectHandle)try{await h.attachProject(input.projectHandle);await h.reload();}catch(e){grantNotice='Shared folder grant unavailable: '+e.message+'. Open DAS Project Folder to save.';}
 const app=document.body.dataset.app;$('title').textContent=app==='main'?'DAS Study Viewer':app==='roi'?'ROI Editor':'Threshold Editor';await V.apps[app](h,input);h.state();if(grantNotice)h.notice(grantNotice);
 ready.textContent=JSON.stringify({ok:true,app,scene:h.scene||null,view:h.engine.read().view,plots:h.plotInfo||null});
 }catch(e){$('notice').textContent='Error: '+e.message;ready.textContent=JSON.stringify({ok:false,error:e.message});}
}
V.app={start,create,launch,$,option,csv,parseCSV,download};
})(window);
