(function(root){
'use strict';const V=root.DASV;
async function directory(root,path){
 if(typeof path!=='string'||!path)throw new Error('Project-relative directory is not configured');
 for(const part of path.split('/')){if(!part||part==='.'||part==='..'||/[\\:]/.test(part))throw new Error('Invalid project-relative path');root=await root.getDirectoryHandle(part,{create:true});}return root;
}
async function file(root,path){const parts=path.split('/'),name=parts.pop();if(!name||/[\\:]/.test(name)||name==='.'||name==='..')throw new Error('Invalid project filename');return (parts.length?await directory(root,parts.join('/')):root).getFileHandle(name,{create:true});}
async function write(file,text){
 const stream=await file.createWritable({mode:'exclusive'});
 try{await stream.write(text);await stream.close();}catch(e){await stream.abort().catch(()=>{});throw e;}
 if(await(await file.getFile()).text()!==text)throw new Error('File readback differs; save could not be confirmed');
}
async function bind(directory,project,context){
 const text=await(await(await directory.getFileHandle(project.config_file)).getFile()).text();
 const setting=key=>text.split(/\r?\n/).map(l=>l.trim()).find(l=>l.startsWith(key+'='))?.slice(key.length+1).trim();
 const id=setting('viewer_project_id'),expected=project.project_id||await V.files.hash(project.root);
 // The second branch permits an in-flight pre-ID build, until this project is next saved.
 if(id?id!==expected:setting('viewer_dataset_id')!==context.dataset||setting('viewer_annotation_store')!==project.annotation_store)throw new Error('Selected folder is not this viewer\'s DAS project');
 return V.projectIO.directory(directory,project.store_relative);
}
async function mail(root,path,text){
 const dir=await directory(root,path),name='ifa_roi_patch_'+Date.now()+'_'+crypto.randomUUID()+'.csv';
 await write(await dir.getFileHandle(name,{create:true}),text);return path+'/'+name;
}
function readThresholds(text){
 const rows=V.app.parseCSV(text.replace(/^\uFEFF/,'')),head=rows[0];
 if(!head||head[0]!=='Markers'||head.some(v=>!v.trim())||new Set(head).size!==head.length)throw new Error('Threshold CSV needs unique scene headers and Markers first');
 const result=Object.create(null);
 for(const row of rows.slice(1)){
  if(row.length!==head.length||!row[0].trim())throw new Error('Invalid threshold CSV row');
  const values=result[row[0]]||Object.create(null);
  for(let i=1;i<head.length;i++)if(row[i].trim()){const n=Number(row[i]);if(!Number.isFinite(n))throw new Error('Invalid threshold value');values[head[i]]=n;}
  result[row[0]]=values;
 }return result;
}
function mergeThresholds(base,patch){
 const result=Object.fromEntries(Object.entries(base).map(([m,v])=>[m,{...v}]));
 for(const [marker,values]of Object.entries(patch))Object.defineProperty(result,marker,{value:{...(Object.hasOwn(result,marker)?result[marker]:{}),...values},enumerable:true,writable:true,configurable:true});return result;
}
function thresholdCSV(values){const scenes=Array.from(new Set(Object.values(values).flatMap(v=>Object.keys(v))));return V.app.csv([['Markers',...scenes],...Object.entries(values).map(([m,v])=>[m,...scenes.map(s=>v[s]??'')])]);}
async function saveThresholds(root,path,dirty,seed,lockKey){
 const save=async()=>{
  const target=await file(root,path),stream=await target.createWritable({mode:'exclusive'});let merged,text;
  try{
   // Read after acquiring the writer: another tab's completed save is our base.
   const current=await(await target.getFile()).text();
   merged=mergeThresholds(current.trim()?readThresholds(current):seed,dirty);text=thresholdCSV(merged);
   await stream.write(text);await stream.close();
  }catch(e){await stream.abort().catch(()=>{});throw e;}
  if(await(await target.getFile()).text()!==text)throw new Error('Threshold readback differs; edits retained for retry');return merged;
 };
 return navigator.locks? navigator.locks.request('dasv.thresholds:'+lockKey+':'+path,save):save();
}
V.projectIO={directory,file,write,bind,mail,readThresholds,mergeThresholds,thresholdCSV,saveThresholds};
})(window);
