(function (root) {
  'use strict';
  const V = root.DASV, C = V.contracts, payloads = new Map(), loading = new Map();
  const baseFields = ['column','name','value_type','revision'];
  async function hash(text) {
    const digest = await crypto.subtle.digest('SHA-256',new TextEncoder().encode(text));
    return Array.from(new Uint8Array(digest), x=>x.toString(16).padStart(2,'0')).join('');
  }
  function receive(key, text) {
    if (!/^[0-9a-f]{64}$/.test(key) || typeof text !== 'string') throw new Error('invalid column publication');
    if (payloads.has(key) && payloads.get(key) !== text) throw new Error('column content key collision');
    payloads.set(key,text);
  }
  async function decode(text, key) {
    if (await hash(text) !== key) throw new Error('column integrity check failed');
    const chunk = JSON.parse(text);
    C.fields(chunk,['contract','version','scene','row_rev','count','value_type','codec','categories','data'],'column chunk');
    if (chunk.contract !== 'dasv.column' || chunk.version !== 1 || !Number.isSafeInteger(chunk.count) || chunk.count < 1 || chunk.count > 10000000 ||
        !['text','number','boolean'].includes(chunk.value_type) || chunk.codec !== (chunk.value_type === 'number' ? 'f64le-zlib' : 'u32le-zlib')) throw new Error('unsupported/oversized column chunk');
    C.text(chunk.scene,'scene'); C.text(chunk.row_rev,'row revision');
    if(!/^[0-9a-f]{64}$/.test(chunk.row_rev)) throw new Error('invalid row revision');
    const categories = chunk.categories;
    if (!Array.isArray(categories) || new Set(categories).size !== categories.length) throw new Error('invalid column categories');
    if (chunk.value_type === 'number' && categories.length) throw new Error('numeric chunk has categories');
    for (let i=0; i<categories.length; i++) {
      if (chunk.value_type === 'text') C.text(categories[i],'category',false,true);
      else if (typeof categories[i] !== 'boolean') throw new Error('invalid boolean category');
      if (i && (chunk.value_type === 'text' ? C.compare(categories[i-1],categories[i]) >= 0 : Number(categories[i-1]) >= Number(categories[i]))) throw new Error('unsorted column categories');
    }
    const expected = chunk.count * (chunk.value_type === 'number' ? 8 : 4);
    const reader = new Blob([Uint8Array.from(atob(chunk.data),c=>c.charCodeAt(0))]).stream().pipeThrough(new DecompressionStream('deflate')).getReader();
    const parts=[]; let length=0;
    try {
      while (true) {
        const {done,value}=await reader.read(); if(done) break;
        length+=value.length; if(length>expected) throw new Error('column byte length exceeds declaration');
        parts.push(value);
      }
    } catch(err) {await reader.cancel().catch(()=>{}); throw err;}
    if(length!==expected) throw new Error('column byte length differs from declaration');
    const bytes=new Uint8Array(length); let offset=0;
    for(const part of parts){bytes.set(part,offset); offset+=part.length;}
    const view=new DataView(bytes.buffer), values=chunk.value_type==='number' ? new Float64Array(chunk.count) : new Uint32Array(chunk.count);
    for(let i=0;i<values.length;i++) {
      const value=chunk.value_type==='number' ? view.getFloat64(i*8,true) : view.getUint32(i*4,true);
      if(chunk.value_type==='number' ? (!Number.isNaN(value) && (!Number.isFinite(value) || Math.abs(value)>Number.MAX_SAFE_INTEGER)) : value>categories.length) throw new Error('invalid column value/code');
      values[i]=value;
    }
    return {scene:chunk.scene,row_rev:chunk.row_rev,value_type:chunk.value_type,values,categories};
  }
  async function load(ref, baseURL) {
    const uri=new URL(ref.path,baseURL).href, cacheKey=ref.sha256;
    if(!loading.has(cacheKey)) {
      const promise=(async()=>{
        await new Promise((resolve,reject)=>{
          const script=document.createElement('script'); script.src=uri;
          script.onload=()=>{script.remove(); resolve();};
          script.onerror=()=>{script.remove(); reject(new Error('column sidecar unavailable: '+ref.path));};
          document.head.appendChild(script);
        });
        if(!payloads.has(ref.sha256)) throw new Error('column sidecar did not publish expected content: '+ref.path);
        const result=await decode(payloads.get(ref.sha256),ref.sha256);
        payloads.delete(ref.sha256); return result;
      })();
      loading.set(cacheKey,promise);
      promise.catch(()=>{loading.delete(cacheKey); payloads.delete(ref.sha256);});
    }
    return loading.get(cacheKey);
  }
  function create(context, columns, {baseURL=document.baseURI}={}) {
    if(!Array.isArray(columns)) throw new Error('columns must be an array');
    const bases=columns.map(c=>Object.fromEntries(baseFields.map(k=>[k,c[k]])));
    C.bases(bases);
    const byBase=new Map(), rowFor=new Map(), active=new Map();
    for(const [scene,ids] of Object.entries(context.scenes)) ids.forEach((id,row)=>rowFor.set(id,{scene,row}));
    for(const column of columns) {
      C.fields(column,[...baseFields,'scenes'],'built column');
      if(byBase.has(column.revision) || Array.from(byBase.values()).some(c=>c.column===column.column)) throw new Error('duplicate built column');
      C.fields(column.scenes,Object.keys(context.scenes),'built scenes');
      for(const [scene,ref] of Object.entries(column.scenes)) {
        C.fields(ref,['path','sha256','row_rev','count'],'chunk reference');
        if(typeof ref.sha256!=='string' || !/^[0-9a-f]{64}$/.test(ref.sha256) || ref.path!=='columns/'+ref.sha256+'.js' ||
            !Number.isSafeInteger(ref.count) || ref.count!==context.scenes[scene].length || !/^[0-9a-f]{64}$/.test(ref.row_rev)) throw new Error('invalid chunk reference');
      }
      byBase.set(column.revision,column);
    }
    async function ensure(sources,scenes) {
      for(const source of sources) {
        if(source.base===null) continue;
        const base=byBase.get(source.base);
        if(!base) throw new Error('missing built source revision: '+source.base);
        for(const scene of scenes) {
          const key=base.revision+'#'+scene;
          if(active.has(key)) continue;
          const ref=base.scenes[scene];
          if(!ref || await hash(JSON.stringify(context.scenes[scene]))!==ref.row_rev) throw new Error('column row alignment differs from context: '+scene);
          const chunk=await load(ref,baseURL);
          if(chunk.scene!==scene || chunk.row_rev!==ref.row_rev || chunk.values.length!==ref.count || chunk.value_type!==base.value_type) throw new Error('column chunk does not match descriptor');
          active.set(key,chunk);
        }
      }
    }
    function value(source,id) {
      if(C.own(source.values,id)) return {present:true,value:source.values[id]};
      if(source.base===null) return {present:false,value:null};
      const at=rowFor.get(id), chunk=at && active.get(source.base+'#'+at.scene);
      if(!chunk) throw new Error('built column is not loaded: '+source.base);
      const raw=chunk.values[at.row];
      return {present:true,value:source.value_type==='number' ? (Number.isNaN(raw)?null:raw) : (raw===0?null:chunk.categories[raw-1])};
    }
    return {bases,ensure,value,stats:()=>({loaded_chunks:active.size,bytes:Array.from(active.values()).reduce((n,c)=>n+c.values.byteLength,0),
      chunks:Array.from(active.keys())})};
  }
  V.columns={create,receive,decode};
})(window);
