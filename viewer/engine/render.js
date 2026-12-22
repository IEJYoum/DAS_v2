(function(root){
  'use strict';
  const V=root.DASV,C=V.contracts;
  function camera(region,size,padding=10){
    if(!Array.isArray(region)||region.length!==4||region.some(v=>!Number.isFinite(v))||region[2]<=0||region[3]<=0||
      !Array.isArray(size)||size.length!==2||size.some(v=>!Number.isInteger(v)||v<=padding*2||v>4096)||size[0]*size[1]>16777216) throw new Error('invalid native region/output size');
    const scale=Math.min((size[0]-padding*2)/region[2],(size[1]-padding*2)/region[3]);
    const x=(size[0]-region[2]*scale)/2-region[0]*scale,y=(size[1]-region[3]*scale)/2-region[1]*scale;
    if(![scale,x,y,region[0]+region[2],region[1]+region[3]].every(Number.isFinite)||scale<=0) throw new Error('camera transform is not finite');
    return {scale,x,y,toScene:(a,b)=>[(a-x)/scale,(b-y)/scale],toScreen:(a,b)=>[a*scale+x,b*scale+y]};
  }
  function color(value){
    if(typeof value!=='string'||!/^#[0-9a-fA-F]{6}$/.test(value)) throw new Error('color must be #RRGGBB');
    return [1,3,5].map(i=>parseInt(value.slice(i,i+2),16));
  }
  // A panel highlight is one layer or a list of layers; a bare object keeps older requests valid.
  const layersOf=highlight=>highlight===null||highlight===undefined?[]:Array.isArray(highlight)?highlight:[highlight];
  function create(context,scenes,baseURL=document.baseURI){
    const pyramids=new Map(),tiles=new Map(),geometries=new Map(),bases=new Map(),planes=new Map(),planeFlights=new Map();
    const planeByteLimit=16777216,planeLimit=128,planeFlightLimit=6;
    let basePixels=0,baseBuilds=0,baseHits=0;
    let planeBytes=0,planeBuilds=0,planeHits=0;
    async function data(ref){return JSON.parse(await V.files.read(ref,baseURL));}
    async function geometry(scene){
      if(!geometries.has(scene)) geometries.set(scene,(async()=>{
        const raw=await data(scenes[scene].geometry),decoded=await V.geometry.decodeRuns(raw);
        if(decoded.width!==scenes[scene].size[0]||decoded.height!==scenes[scene].size[1]) throw new Error('scene geometry grid mismatch: '+scene);
        return decoded;
      })());
      try{const result=await geometries.get(scene);while(geometries.size>8)geometries.delete(geometries.keys().next().value);return result;}catch(e){geometries.delete(scene);throw e;}
    }
    async function pyramid(ref){
      if(!pyramids.has(ref.sha256)) pyramids.set(ref.sha256,(async()=>{
        const result=await data(ref);
        C.fields(result,['contract','version','size','tile_size','levels'],'pyramid');
        if(result.contract!=='dasv.pyramid'||result.version!==1||!Number.isInteger(result.tile_size)||result.tile_size<16||result.tile_size>1024||
          !Array.isArray(result.size)||result.size.length!==2||result.size.some(n=>!Number.isInteger(n)||n<=0)||!Array.isArray(result.levels)||!result.levels.length) throw new Error('invalid image pyramid');
        result.levels.forEach((level,i)=>{
          C.fields(level,['scale','size','tiles'],'pyramid level');
          if(level.scale!==2**i||!C.equal(level.size,result.size.map(n=>Math.ceil(n/level.scale)))||!Array.isArray(level.tiles)||
            level.tiles.length!==Math.ceil(level.size[0]/result.tile_size)*Math.ceil(level.size[1]/result.tile_size)||level.tiles.some(k=>typeof k!=='string'||!/^[0-9a-f]{64}$/.test(k))) throw new Error('invalid pyramid level');
        });return result;
      })());
      try{return await pyramids.get(ref.sha256);}catch(e){pyramids.delete(ref.sha256);throw e;}
    }
    async function tile(key){
      if(!tiles.has(key)) tiles.set(key,(async()=>{
        const value=await data({path:'assets/'+key+'.js',sha256:key});
        C.fields(value,['contract','version','size','data'],'tile');
        if(value.contract!=='dasv.tile'||value.version!==1||!Array.isArray(value.size)||value.size.length!==2||value.size.some(v=>!Number.isInteger(v)||v<1||v>1024)||typeof value.data!=='string'||!value.data.startsWith('data:image/png;base64,')) throw new Error('invalid image tile');
        const image=new Image();image.src=value.data;await image.decode();
        if(!C.equal([image.naturalWidth,image.naturalHeight],value.size)) throw new Error('tile grid mismatch');
        return image;
      })());
      try{const result=await tiles.get(key);while(tiles.size>96)tiles.delete(tiles.keys().next().value);return result;}catch(e){tiles.delete(key);throw e;}
    }
    function validate(panel){
      C.fields(panel,['id','scene','region','size','slots','overlay',...['highlight','selection','polygon'].filter(k=>C.own(panel,k))],'panel');C.text(panel.id,'panel ID',true);
      if(C.own(panel,'polygon')&&panel.polygon!==null){
        C.fields(panel.polygon,['points','color'],'polygon');V.geometry.polygon(panel.polygon.points);color(panel.polygon.color);
      }
      if(C.own(panel,'selection')&&panel.selection!==null)C.text(panel.selection,'panel selection',true);
      if(!C.own(context.scenes,panel.scene)||!scenes[panel.scene]?.channels) throw new Error('scene has no prepared visual assets: '+panel.scene);
      const region=panel.region==='full'?[0,0,...scenes[panel.scene].size]:panel.region;
      camera(region,panel.size);
      if(!Array.isArray(panel.slots)) throw new Error('panel requires explicit channel slots');
      if(panel.slots.length>16) throw new Error('panel supports at most 16 channel slots');
      const seen=new Set();
      for(const slot of panel.slots){
        C.fields(slot,['channel','color','gain'],'channel slot');color(slot.color);
        if(!Number.isFinite(slot.gain)||slot.gain<0||slot.gain>100) throw new Error('gain must be finite in 0-100');
        if(slot.channel!==null){if(!C.own(scenes[panel.scene].channels,slot.channel)||seen.has(slot.channel)) throw new Error('unknown/duplicate channel in '+panel.scene+': '+slot.channel);seen.add(slot.channel);}
      }
      if(panel.overlay!==null){
        const fields=['column','opacity'];for(const key of ['revision','colors'])if(C.own(panel.overlay,key))fields.push(key);
        C.fields(panel.overlay,fields,'overlay');C.text(panel.overlay.column,'overlay column');
        if(C.own(panel.overlay,'revision')) C.text(panel.overlay.revision,'overlay revision',true);
        if(C.own(panel.overlay,'colors')){
          if(!Array.isArray(panel.overlay.colors))throw new Error('overlay colors must be an array');const seen=new Set();
          for(const entry of panel.overlay.colors){C.fields(entry,['value','color'],'palette entry');if(!['string','boolean'].includes(typeof entry.value)||seen.has(entry.value))throw new Error('invalid/duplicate palette value');seen.add(entry.value);color(entry.color);}
        }
        if(!Number.isFinite(panel.overlay.opacity)||panel.overlay.opacity<0||panel.overlay.opacity>1) throw new Error('invalid overlay opacity');
      }
      if(C.own(panel,'highlight')&&panel.highlight!==null){
        const layers=layersOf(panel.highlight);if(!layers.length||layers.length>16)throw new Error('highlight needs 1-16 layers');
        for(const layer of layers){
          C.fields(layer,['selection','color','opacity',...(C.own(layer,'style')?['style']:[])],'highlight');C.text(layer.selection,'selection',true);color(layer.color);
          if(!Number.isFinite(layer.opacity)||layer.opacity<0||layer.opacity>1)throw new Error('invalid highlight opacity');
          if(C.own(layer,'style')&&!['fill','outline'].includes(layer.style))throw new Error('highlight style must be fill or outline');
        }
      }
      return {...structuredClone(panel),region:region.slice()};
    }
    async function buildPlane(spec,scene,ref,transform){
      const image=await pyramid(ref);
      if(!C.equal(image.size,scene.size)) throw new Error('channel/scene grid mismatch');
      const level=image.levels.filter(l=>l.scale<=1/transform.scale).at(-1)||image.levels[0];
      const layer=document.createElement('canvas');[layer.width,layer.height]=spec.size;
      const ctx=layer.getContext('2d',{willReadFrequently:true});
      let tileCount=0;
      ctx.setTransform(1,0,0,1,0,0);ctx.clearRect(0,0,layer.width,layer.height);ctx.save();
      ctx.setTransform(transform.scale,0,0,transform.scale,transform.x,transform.y);
      ctx.beginPath();ctx.rect(...spec.region);ctx.clip();ctx.beginPath();ctx.rect(0,0,...scene.size);ctx.clip();
      const [x,y,w,h]=spec.region,s=image.tile_size*level.scale,nx=Math.ceil(level.size[0]/image.tile_size),ny=Math.ceil(level.size[1]/image.tile_size);
      const needed=[];
      for(let ty=Math.max(0,Math.floor(y/s));ty<Math.min(ny,Math.ceil((y+h)/s));ty++) for(let tx=Math.max(0,Math.floor(x/s));tx<Math.min(nx,Math.ceil((x+w)/s));tx++)needed.push({tx,ty,key:level.tiles[ty*nx+tx]});
      // Bounded I/O concurrency; painting stays in the same deterministic tile order.
      for(let start=0;start<needed.length;start+=6){
        const batch=needed.slice(start,start+6),images=await Promise.all(batch.map(job=>tile(job.key)));
        images.forEach((bitmap,i)=>{ctx.drawImage(bitmap,batch[i].tx*s,batch[i].ty*s,bitmap.width*level.scale,bitmap.height*level.scale);tileCount++;});
      }
      ctx.restore();
      const pixels=ctx.getImageData(0,0,layer.width,layer.height).data,gray=new Uint8Array(layer.width*layer.height);
      for(let i=0;i<gray.length;i++)gray[i]=pixels[i*4];
      return {gray,scale:level.scale,tileCount};
    }
    async function plane(spec,scene,slot,transform){
      const ref=scene.channels[slot.channel],key=JSON.stringify([spec.scene,slot.channel,ref,scene.size,spec.region,spec.size]);
      // Never evict live promises: wait for capacity, then recheck for a shared result.
      for(;;){
        const cached=planes.get(key);
        if(cached){planes.delete(key);planes.set(key,cached);planeHits++;return cached;}
        if(planeFlights.has(key)){planeHits++;return planeFlights.get(key);}
        if(planeFlights.size<planeFlightLimit)break;
        await Promise.race(Array.from(planeFlights.values(),promise=>promise.catch(()=>{})));
      }
      planeBuilds++;
      const promise=(async()=>{
        const entry=await buildPlane(spec,scene,ref,transform);
        if(entry.gray.byteLength<=planeByteLimit){
          planes.set(key,entry);planeBytes+=entry.gray.byteLength;
          while(planeBytes>planeByteLimit||planes.size>planeLimit){const oldest=planes.keys().next().value;planeBytes-=planes.get(oldest).gray.byteLength;planes.delete(oldest);}
        }
        return entry;
      })();
      planeFlights.set(key,promise);
      try{return await promise;}finally{if(planeFlights.get(key)===promise)planeFlights.delete(key);}
    }
    async function composite(spec){
      // Snapshot source identity before any await so a replacement cannot alias an old plane/base.
      const source=scenes[spec.scene],scene={size:source.size.slice(),channels:structuredClone(source.channels)};
      const key=JSON.stringify([spec.scene,scene.size,spec.region,spec.size,spec.slots.map(slot=>[slot.channel,slot.color,slot.gain,slot.channel===null?null:scene.channels[slot.channel]])]),cached=bases.get(spec.id);
      if(cached?.key===key){baseHits++;return cached;}
      const transform=camera(spec.region,spec.size);
      const canvas=document.createElement('canvas');[canvas.width,canvas.height]=spec.size;
      const target=canvas.getContext('2d',{willReadFrequently:true});
      const enabled=spec.slots.filter(slot=>slot.channel!==null&&slot.gain!==0),levels=[];let tileCount=0;
      const buffer=enabled.length?new Float32Array(canvas.width*canvas.height*3):null;
      for(const slot of enabled){
        const entry=await plane(spec,scene,slot,transform),rgb=color(slot.color);
        levels.push({channel:slot.channel,scale:entry.scale});tileCount+=entry.tileCount;
        for(let i=0;i<buffer.length/3;i++){const value=Math.min(255,entry.gray[i]*slot.gain);for(let c=0;c<3;c++) buffer[i*3+c]+=value*rgb[c]/255;}
      }
      if(buffer){
        const output=target.createImageData(canvas.width,canvas.height);
        for(let i=0;i<buffer.length/3;i++){for(let c=0;c<3;c++) output.data[i*4+c]=Math.min(255,Math.round(buffer[i*3+c]));output.data[i*4+3]=255;}
        target.putImageData(output,0,0);
      }else{target.fillStyle='#000000';target.fillRect(0,0,canvas.width,canvas.height);}
      const entry={key,canvas,levels,tileCount,pixels:canvas.width*canvas.height};
      const previous=bases.get(spec.id);if(previous)basePixels-=previous.pixels;bases.delete(spec.id);bases.set(spec.id,entry);basePixels+=entry.pixels;baseBuilds++;
      while(basePixels>16777216||bases.size>64){const oldest=bases.keys().next().value;basePixels-=bases.get(oldest).pixels;bases.delete(oldest);}
      return entry;
    }
    async function renderPanel(panel,styles,highlights=[]){
      const spec=validate(panel),scene=scenes[spec.scene],transform=camera(spec.region,spec.size),base=await composite(spec);
      const canvas=document.createElement('canvas');[canvas.width,canvas.height]=spec.size;
      const target=canvas.getContext('2d');target.drawImage(base.canvas,0,0);
      let visibleCells=0,highlighted=0;const legend=new Map();
      async function fill(cells,opacity,onVisible){
        const mask=await geometry(spec.scene);
        target.save();target.setTransform(transform.scale,0,0,transform.scale,transform.x,transform.y);
        target.beginPath();target.rect(...spec.region);target.clip();target.globalAlpha=opacity;
        for(const style of cells){
          target.fillStyle=style.color;
          const cell=V.geometry.cell(mask,style.label),runs=cell.runs,b=cell.bounds,[x,y,w,h]=spec.region;
          if(b[2]<=x||b[0]>=x+w||b[3]<=y||b[1]>=y+h)continue;
          let counted=false;
          for(let i=0;i<runs.length;i+=3) if(runs[i]+1>y&&runs[i]<y+h&&runs[i+2]>x&&runs[i+1]<x+w){
            if(!counted){counted=true;onVisible(style);}target.fillRect(runs[i+1],runs[i],runs[i+2]-runs[i+1],1);
          }
        }
        target.restore();
      }
      // Outlines are found in output pixels: each visible cell is rasterized with its own ID and edge
      // pixels are those within 2 px of a differently labelled pixel, so touching cells stay separate.
      async function outline(cells,hex,opacity,onVisible){
        const mask=await geometry(spec.scene),[W,H]=spec.size,ids=new Int32Array(W*H),[x,y,w,h]=spec.region,s=transform.scale;
        const [ax,ay]=transform.toScreen(x,y),[bx,by]=transform.toScreen(x+w,y+h);
        const X0=Math.max(0,Math.floor(ax)),Y0=Math.max(0,Math.floor(ay)),X1=Math.min(W,Math.ceil(bx)),Y1=Math.min(H,Math.ceil(by));
        const span=(a,b,offset,lo,hi)=>{const start=Math.floor(a*s+offset);return [Math.max(lo,start),Math.min(hi,Math.max(start+1,Math.floor(b*s+offset)))];};
        cells.forEach((style,k)=>{
          const cell=V.geometry.cell(mask,style.label),runs=cell.runs,b=cell.bounds;
          if(b[2]<=x||b[0]>=x+w||b[3]<=y||b[1]>=y+h)return;
          let counted=false;
          for(let i=0;i<runs.length;i+=3){
            if(!(runs[i]+1>y&&runs[i]<y+h&&runs[i+2]>x&&runs[i+1]<x+w))continue;
            if(!counted){counted=true;onVisible(style);}
            const [y0,y1]=span(runs[i],runs[i]+1,transform.y,Y0,Y1),[x0,x1]=span(runs[i+1],runs[i+2],transform.x,X0,X1);
            if(x1>x0)for(let py=y0;py<y1;py++)ids.fill(k+1,py*W+x0,py*W+x1);
          }
        });
        const layer=document.createElement('canvas');layer.width=W;layer.height=H;
        const ctx=layer.getContext('2d'),image=ctx.createImageData(W,H),rgb=color(hex);
        for(let py=Y0;py<Y1;py++)for(let px=X0;px<X1;px++){
          const i=py*W+px,id=ids[i];if(!id)continue;
          if(px<X0+2||px>=X1-2||py<Y0+2||py>=Y1-2||ids[i-1]!==id||ids[i+1]!==id||ids[i-W]!==id||ids[i+W]!==id||ids[i-2]!==id||ids[i+2]!==id||ids[i-2*W]!==id||ids[i+2*W]!==id){image.data.set(rgb,i*4);image.data[i*4+3]=255;}
        }
        ctx.putImageData(image,0,0);target.save();target.globalAlpha=opacity;target.drawImage(layer,0,0);target.restore();
      }
      if(spec.overlay!==null)await fill(styles,spec.overlay.opacity,style=>{visibleCells++;const entry=legend.get(style.value)||{value:style.value,color:style.color,count:0};entry.count++;legend.set(style.value,entry);});
      const layers=layersOf(spec.highlight),counts=[],touched=new Set();
      for(let i=0;i<layers.length;i++){
        const layer=layers[i],cells=highlights[i]||[];let count=0;
        const visible=style=>{count++;if(!touched.has(style.label)){touched.add(style.label);highlighted++;}};
        if(layer.style==='outline')await outline(cells,layer.color,layer.opacity,visible);
        else await fill(cells,layer.opacity,visible);
        counts.push({selection:layer.selection,style:layer.style||'fill',highlighted:count});
      }
      if(spec.polygon){
        // Outline in output pixels so it stays a constant 2 px at any zoom.
        target.save();target.strokeStyle=spec.polygon.color;target.lineWidth=2;target.beginPath();
        spec.polygon.points.forEach(([x,y],i)=>{const [sx,sy]=transform.toScreen(x,y);i?target.lineTo(sx,sy):target.moveTo(sx,sy);});
        target.closePath();target.stroke();target.restore();
      }
      return {canvas,meta:{panel:spec.id,scene:spec.scene,region:spec.region,size:spec.size,lod:base.levels.map(level=>({...level})),tiles:base.tileCount,cells:visibleCells,styles:styles.length,overlay:spec.overlay,
        highlight:spec.highlight||null,highlighted,highlights:counts,polygon:spec.polygon?spec.polygon.points.length:0,channels:spec.slots.map(slot=>({...slot,provenance:slot.channel===null?null:scene.channels[slot.channel]})),legend:Array.from(legend.values()).sort((a,b)=>C.compare(String(a.value),String(b.value)))}};
    }
    return {validate,renderPanel,geometry,stats:()=>({tiles:tiles.size,tile_limit:96,pyramids:pyramids.size,geometries:geometries.size,geometry_limit:8,bases:bases.size,base_pixels:basePixels,base_pixel_limit:16777216,base_builds:baseBuilds,base_hits:baseHits,
      planes:planes.size,plane_bytes:planeBytes,plane_byte_limit:planeByteLimit,plane_limit:planeLimit,plane_builds:planeBuilds,plane_hits:planeHits,plane_inflight:planeFlights.size,plane_inflight_limit:planeFlightLimit})};
  }
  function categoryColor(value){
    let hash=2166136261;for(const char of JSON.stringify(value))hash=Math.imul(hash^char.codePointAt(0),16777619)>>>0;
    const hue=hash/0x100000000,light=.6,saturation=.72,q=light+saturation-light*saturation,p=2*light-q;
    const component=offset=>{const t=(hue+offset+1)%1;return t<1/6?p+(q-p)*6*t:t<.5?q:t<2/3?p+(q-p)*(2/3-t)*6:p;};
    return '#'+[1/3,0,-1/3].map(offset=>Math.round(component(offset)*255).toString(16).padStart(2,'0')).join('');
  }
  V.render={create,camera,color,categoryColor};
})(window);
