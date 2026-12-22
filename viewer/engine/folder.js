(function(root){
  'use strict';
  const V=root.DASV,C=V.contracts;
  const name=(record,envelope)=>record.id+'.'+JSON.parse(envelope).sha256+'.json';
  function create(context){
    let folder=null;
    async function read(handle=folder){
      if(!handle)throw new Error('Choose an annotation store folder first');
      const records=[],errors=[],pending=[];
      for await(const entry of handle.values()){
        if(entry.kind==='directory'){errors.push({path:entry.name,error:'directories are not the flat record store format'});continue;}
        if(!entry.name.endsWith('.json'))continue;
        try{
          const text=await(await entry.getFile()).text();if(!text){pending.push(entry.name);continue;}
          const record=await V.records.decode(text,context);
          if(name(record,text)!==entry.name)throw new Error('record ID/hash does not match filename');records.push(record);
        }catch(e){errors.push({path:entry.name,error:e.message});}
      }
      return {records,errors,pending};
    }
    async function choose(handle){
      if(!handle||handle.kind!=='directory')throw new Error('Choose a directory handle');
      if(folder&&!await folder.isSameEntry(handle))throw new Error('Reload the page to switch annotation stores');
      folder=handle;return {name:folder.name};
    }
    async function publish(records){
      if(!folder)throw new Error('Choose an annotation store folder first');
      const ids=[],errors=[];
      for(const record of records){let stage='encode',filename=null;try{
        const encoded=await V.records.encode(record,context);filename=name(record,encoded);stage='open record';
        let file;
        try{file=await folder.getFileHandle(filename);}
        catch(e){if(e.name!=='NotFoundError')throw e;file=await folder.getFileHandle(filename,{create:true});}
        stage='read existing record';const previous=await(await file.getFile()).text();
        if(previous){if(!C.equal(await V.records.decode(previous,context),record)||name(record,previous)!==filename)throw new Error('record content differs from addressed file');}
        else{
          stage='create writable';const stream=await file.createWritable();
          try{stage='write';await stream.write(encoded);stage='close';await stream.close();}catch(e){await stream.abort().catch(()=>{});throw e;}
        }
        // Do not acknowledge a rejected/failed close, missing file, or corrupt readback.
        stage='readback';const saved=await(await file.getFile()).text();if(!C.equal(await V.records.decode(saved,context),record)||name(record,saved)!==filename)throw new Error('record readback differs');ids.push(record.id);
      }catch(e){errors.push({id:record.id,file:filename,stage,name:e.name,error:e.message});break;}}
      if(errors.length)throw new Error('Some records were not saved; pending edits retained. '+JSON.stringify({saved:ids,errors}));
      return {status:'written',ids};
    }
    return {choose,read,publish,name:()=>folder?.name||null};
  }
  V.folder={create,name};
})(window);
