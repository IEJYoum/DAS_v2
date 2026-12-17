(function(root){
  'use strict';
  const V=root.DASV,C=V.contracts;
  const layers=highlight=>highlight?(Array.isArray(highlight)?highlight:[highlight]):[];
  function create(context,scenes,built,getState,getRecords,initial,baseURL,getSelection){
    const renderer=V.render.create(context,scenes,baseURL),captures=new Map(),previews=new Map();
    if(initial!==null){C.fields(initial,['panels','columns'],'saved view');if(!Array.isArray(initial.panels)||!Number.isInteger(initial.columns)||initial.columns<1||initial.columns>8) throw new Error('invalid saved view');}
    let view=initial||{panels:[],columns:1},rendered=null;
    function ancestor(tip,revision,state){
      const records=new Map(getRecords().map(r=>[r?.id,r]));
      const target=state.aliases[revision]||revision;
      while(tip!==null){
        if(tip===target) return true;
        const record=records.get(tip);if(!record) return false;
        tip=record.parent===null?null:(state.aliases[record.parent]||record.parent);
      }return false;
    }
    function resolveOverlay(overlay,state){
      if(!C.own(overlay,'revision')) return V.query.resolve(state.columns,overlay.column);
      const matches=state.columns.filter(c=>c.column===overlay.column&&ancestor(c.revision,overlay.revision,state));
      if(matches.length!==1) throw new Error('overlay branch is missing or has forked; choose its revision explicitly');
      return matches[0];
    }
    function validate(value){
      C.fields(value,['panels','columns'],'view');
      if(!Array.isArray(value.panels)||!value.panels.length||value.panels.length>64||!Number.isInteger(value.columns)||value.columns<1||value.columns>8) throw new Error('view requires 1-64 panels and 1-8 grid columns');
      const ids=new Set(),state=getState(),dependencies=[];
      const panels=value.panels.map(input=>{
        const panel=renderer.validate(input);
        if(ids.has(panel.id)) throw new Error('duplicate panel ID');ids.add(panel.id);
        if(panel.overlay!==null){
          const source=resolveOverlay(panel.overlay,state);
          if(source.value_type==='number') throw new Error('numeric overlays need an explicit threshold layer (not implemented)');
          panel.overlay={...panel.overlay,column:source.column,revision:source.revision};
          if(panel.overlay.colors?.some(entry=>typeof entry.value!==(source.value_type==='text'?'string':'boolean')))throw new Error('palette value type differs from overlay column');
          dependencies.push({column:source.column,revision:source.revision});
        }
        for(const layer of layers(panel.highlight)){
          const pin=getSelection(layer.selection);
          if(!pin.scope.includes(panel.scene))throw new Error('highlight selection does not include this scene');
          dependencies.push({selection:pin.id,obs:pin.obs});
        }
        if(panel.selection){const pin=getSelection(panel.selection);if(!pin.scope.includes(panel.scene))throw new Error('panel selection does not include scene');dependencies.push({selection:pin.id,obs:pin.obs});}
        return panel;
      });
      const width=Math.max(...panels.map(p=>p.size[0]))*Math.min(value.columns,panels.length),height=Math.max(...panels.map(p=>p.size[1]))*Math.ceil(panels.length/value.columns);
      if(width>4096||height>4096||width*height>16777216) throw new Error('view mosaic exceeds 4096/16M pixel capture limit; reduce panel size');
      return {panels,columns:value.columns,dependencies,width,height};
    }
    async function render(value){
      const normalized=validate(value),state=getState(),outputs=new Map();
      for(const panel of normalized.panels){
        const previous=rendered?.outputs.get(panel.id);
        if(previous&&C.equal(previous.spec,panel)){outputs.set(panel.id,previous);continue;}
        const styles=[],visible=panel.selection?new Set(getSelection(panel.selection).obs):null;
        if(panel.overlay!==null){
          const source=resolveOverlay(panel.overlay,state);await built.ensure([source],[panel.scene]);
          const colors=new Map((panel.overlay.colors||[]).map(entry=>[entry.value,entry.color]));
          const labels=scenes[panel.scene].labels,ids=context.scenes[panel.scene];
          if(!Array.isArray(labels)||labels.length!==ids.length) throw new Error('scene label mapping differs from loaded cells');
          for(let i=0;i<ids.length;i++){
            if(visible&&!visible.has(ids[i]))continue;
            const {present,value}=built.value(source,ids[i]);
            if(present&&value!==null){
              if(!colors.has(value)){if(panel.overlay.colors)throw new Error('palette missing category: '+String(value));colors.set(value,V.render.categoryColor(value));}
              styles.push({label:labels[i],color:colors.get(value),value});
            }
          }
        }
        const ids=context.scenes[panel.scene],labels=scenes[panel.scene].labels;
        const highlights=layers(panel.highlight).map(layer=>{
          const selected=new Set(getSelection(layer.selection).obs);
          if(!Array.isArray(labels)||labels.length!==ids.length)throw new Error('scene label mapping differs from loaded cells');
          return ids.flatMap((id,i)=>selected.has(id)?[{label:labels[i],color:layer.color}]:[]);
        });
        outputs.set(panel.id,{...await renderer.renderPanel(panel,styles,highlights),spec:panel});
      }
      const definition={panels:normalized.panels,columns:normalized.columns};
      const token=await V.files.hash(JSON.stringify({renderer:2,dataset:context.dataset,cell_index_rev:context.cell_index_rev,view:definition,
        assets:normalized.panels.map(p=>scenes[p.scene]),dependencies:normalized.dependencies}));
      view=definition;rendered={token,dependencies:normalized.dependencies,outputs,width:normalized.width,height:normalized.height};previews.clear();
      return read();
    }
    function read(){
      let stale=false,error=null;
      if(rendered) try{const now=validate(view);stale=!C.equal(now.dependencies,rendered.dependencies);}catch(e){stale=true;error=e.message;}
      return {token:rendered?.token||null,ready:!!rendered&&!previews.size,previewing:previews.size>0,preview_regions:structuredClone(Object.fromEntries(previews)),stale,error,definition:structuredClone(view),
        panels:rendered?Array.from(rendered.outputs.values(),o=>({...o.meta})):[],assets:renderer.stats()};
    }
    async function capture(args,operation){
      C.text(args.panel,'capture panel');
      if(previews.size)throw new Error('camera preview is not settled; wait for the rendered view');
      let before=read();
      if(!before.ready&&view.panels.length){await render(view);before=read();}
      if(C.own(args,'token')&&args.token!==before.token) throw new Error('capture token does not match current rendered view');
      if(!before.ready) throw new Error('no rendered view');
      if(before.stale){
        if(C.own(args,'token')) throw new Error('capture token is stale');
        await render(view);
      }
      let canvas,panels;
      if(args.panel==='all'){
        canvas=document.createElement('canvas');canvas.width=rendered.width;canvas.height=rendered.height;
        const ctx=canvas.getContext('2d');ctx.fillStyle='#000000';ctx.fillRect(0,0,canvas.width,canvas.height);
        const width=Math.max(...view.panels.map(p=>p.size[0])),height=Math.max(...view.panels.map(p=>p.size[1]));
        view.panels.forEach((p,i)=>ctx.drawImage(rendered.outputs.get(p.id).canvas,(i%view.columns)*width,Math.floor(i/view.columns)*height));panels=read().panels;
      }else{
        const output=rendered.outputs.get(args.panel);if(!output) throw new Error('unknown capture panel: '+args.panel);
        canvas=output.canvas;panels=[output.meta];
      }
      const png=canvas.toDataURL('image/png');
      if(png.length+Array.from(captures.values()).reduce((sum,value)=>sum+value.length,0)>96*1024*1024)throw new Error('capture batch exceeds 96 MiB; request fewer captures');
      captures.set(operation,png);
      return {capture:operation,token:rendered.token,size:[canvas.width,canvas.height],panels};
    }
    function preview(id,region){
      C.text(id,'preview panel',true);
      if(region===null){previews.delete(id);return;}
      const output=rendered?.outputs.get(id);if(!output)throw new Error('unknown preview panel');
      V.render.camera(region,output.meta.size);previews.set(id,region.slice());
    }
    function clear(){view={panels:[],columns:1};rendered=null;previews.clear();return read();}
    return {validate,render,read,capture,preview,clear,snapshot:()=>structuredClone(view),canvas:id=>rendered?.outputs.get(id)?.canvas||null,
      captures:()=>Object.fromEntries(captures),releaseCapture:operation=>captures.delete(operation),geometry:renderer.geometry};
  }
  V.view={create};
})(window);
