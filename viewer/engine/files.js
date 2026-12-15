(function(root){
  'use strict';
  const V=root.DASV,payloads=new Map(),loading=new Map(),complete=new Set(),limit=128;
  async function hash(text){
    const bytes=await crypto.subtle.digest('SHA-256',new TextEncoder().encode(text));
    return Array.from(new Uint8Array(bytes),v=>v.toString(16).padStart(2,'0')).join('');
  }
  function receive(key,text){
    if(typeof key!=='string'||!/^[0-9a-f]{64}$/.test(key)||typeof text!=='string') throw new Error('invalid sidecar publication');
    if(payloads.has(key)&&payloads.get(key)!==text) throw new Error('sidecar content key collision');
    payloads.set(key,text);
  }
  async function read(ref,baseURL=document.baseURI){
    if(!ref||typeof ref.path!=='string'||typeof ref.sha256!=='string'||!/^[0-9a-f]{64}$/.test(ref.sha256)) throw new Error('invalid sidecar reference');
    const key=ref.sha256;
    if(!loading.has(key)){
      const promise=(async()=>{
        await new Promise((resolve,reject)=>{
          const script=document.createElement('script');script.src=new URL(ref.path,baseURL).href;
          script.onload=()=>{script.remove();resolve();};
          script.onerror=()=>{script.remove();reject(new Error('sidecar unavailable: '+ref.path));};
          document.head.appendChild(script);
        });
        if(!payloads.has(key)) throw new Error('sidecar did not publish expected content: '+ref.path);
        const text=payloads.get(key);
        if(await hash(text)!==key) throw new Error('sidecar integrity check failed: '+ref.path);
        payloads.delete(key);return text;
      })();
      loading.set(key,promise);promise.then(()=>{
        complete.add(key);while(loading.size>limit&&complete.size){const oldest=complete.values().next().value;complete.delete(oldest);loading.delete(oldest);}
      },()=>{loading.delete(key);payloads.delete(key);complete.delete(key);});
    }
    return loading.get(key);
  }
  V.files={receive,read,hash};
})(window);
