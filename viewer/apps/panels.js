(function(root){
'use strict';
const V=root.DASV;
function create({engine,container,run,command,busy,actions=[],sketch=()=>null,vertex=()=>{},sketchMessage=()=>{},message=()=>{}}){
 const ns='http://www.w3.org/2000/svg',panelNodes=new Map(),gestures=new Map();let gestureTimer=null;
  function cancelGesture(){
    clearTimeout(gestureTimer);gestureTimer=null;
    for(const gesture of gestures.values()){engine.preview(gesture.node.panel.panel,null);gesture.node.stage.style.transform='';}gestures.clear();
  }
  async function commitGesture(){
    clearTimeout(gestureTimer);gestureTimer=null;if(!gestures.size)return;
    const current=Array.from(gestures.values()),read=engine.read().view;
    if(current.some(g=>read.token!==g.token)){cancelGesture();return;}
    const regions=new Map(current.map(g=>[g.node.panel.panel,g.region])),view=read.definition;view.panels=view.panels.map(p=>regions.has(p.id)?{...p,region:regions.get(p.id)}:p);
    try{await command('view.set',view);}finally{cancelGesture();}
  }
  function viewportBox(node){const rect=node.viewport.getBoundingClientRect();return {left:rect.left+10,top:rect.top+10,width:rect.width-20,height:rect.height-20};}
  function previewCamera(node,region){
    try{
      const before=DASV.render.camera(node.panel.region,node.panel.size),after=DASV.render.camera(region,node.panel.size);
      engine.preview(node.panel.panel,region);
      if(!gestures.has(node))gestures.set(node,{node,token:node.token});gestures.get(node).region=region.slice();
      const box=viewportBox(node),scale=after.scale/before.scale,x=(after.x-scale*before.x)*box.width/node.canvas.width,y=(after.y-scale*before.y)*box.height/node.canvas.height;
      node.stage.style.transformOrigin='0 0';node.stage.style.transform='matrix('+scale+',0,0,'+scale+','+x+','+y+')';
      message('Camera preview; detailed image will update when the gesture settles.');
    }catch(e){cancelGesture();message('Error: '+e.message);}
  }
  function pointer(node,event,region){
    const box=viewportBox(node),x=(event.clientX-box.left)*node.canvas.width/box.width,y=(event.clientY-box.top)*node.canvas.height/box.height;
    return DASV.render.camera(region,node.panel.size).toScene(x,y);
  }
  function drawPath(node){
    const model=sketch();node.svg.replaceChildren();if(!model||model.focus!==node.panel.scene||!model.points.length)return;
    const line=document.createElementNS(ns,model.drawing?'polyline':'polygon');
    line.setAttribute('points',model.points.map(p=>DASV.render.camera(node.panel.region,node.panel.size).toScreen(...p).join(',')).join(' '));
    line.setAttribute('fill','none');line.setAttribute('stroke','#ffff00');line.setAttribute('stroke-width','2');line.setAttribute('vector-effect','non-scaling-stroke');node.svg.append(line);
    sketchMessage('Scene: '+model.focus+' | '+model.points.length+' vertices'+(model.drawing?' | drawing':''));
  }
  function createPanel(){
    const node={figure:document.createElement('figure'),caption:document.createElement('figcaption'),open:document.createElement('button'),viewport:document.createElement('div'),stage:document.createElement('div'),svg:document.createElementNS(ns,'svg')};
    node.buttons=actions.map(action=>{const button=document.createElement('button');button.textContent=action.label;button.onclick=()=>run(()=>action.run(node.panel));return button;});
    node.viewport.className='viewport';node.viewport.style.cssText='position:relative;padding:10px;touch-action:none;overflow:hidden';node.stage.style.position='relative';
    node.svg.style.cssText='position:absolute;inset:0;width:100%;height:100%;overflow:visible;pointer-events:none';
    node.stage.append(node.svg);node.viewport.append(node.stage);node.figure.append(node.caption,node.viewport);
    const region=()=>gestures.get(node)?.region||node.panel.region;
    node.viewport.onwheel=event=>{
      event.preventDefault();if(busy()||sketch()?.drawing)return;
      const r=region(),point=pointer(node,event,r),factor=event.deltaY<0?.7:1/.7;
      previewCamera(node,[point[0]-(point[0]-r[0])*factor,point[1]-(point[1]-r[1])*factor,r[2]*factor,r[3]*factor]);
      clearTimeout(gestureTimer);gestureTimer=setTimeout(()=>run(async()=>{}),120);
    };
    let drag=null;
    node.viewport.onpointerdown=event=>{
      if(busy()||event.button!==0)return;
      const model=sketch();if(model?.drawing&&model.focus===node.panel.scene){vertex(node.panel,pointer(node,event,region()),DASV.render.camera(region(),node.panel.size).scale*viewportBox(node).width/node.canvas.width);drawPath(node);return;}
      clearTimeout(gestureTimer);const r=region().slice();drag={region:r,start:pointer(node,event,r)};
      if(event.isTrusted)node.viewport.setPointerCapture(event.pointerId);
    };
    function pan(event){if(!drag)return;const end=pointer(node,event,drag.region),r=drag.region;
      if(end[0]!==drag.start[0]||end[1]!==drag.start[1])previewCamera(node,[r[0]+drag.start[0]-end[0],r[1]+drag.start[1]-end[1],r[2],r[3]]);
    }
    node.viewport.onpointermove=event=>{if(!busy())pan(event);};
    node.viewport.onpointerup=event=>{if(!drag)return;pan(event);drag=null;if(gestures.size)run(async()=>{});};
    node.viewport.onpointercancel=()=>{drag=null;cancelGesture();};
    return node;
  }

 function update(read){
   const active=new Set(read.panels.map(p=>p.panel));container.style.gridTemplateColumns='repeat('+read.definition.columns+',minmax(0,1fr))';
   for(const [id,node]of panelNodes)if(!active.has(id)){node.figure.remove();panelNodes.delete(id);}
   read.panels.forEach((panel,i)=>{
     let node=panelNodes.get(panel.panel);if(!node){node=createPanel();panelNodes.set(panel.panel,node);}
     node.panel=panel;node.token=read.token;const canvas=engine.canvas(panel.panel);
     if(node.canvas!==canvas){node.canvas?.remove();node.canvas=canvas;node.stage.prepend(canvas);}
     node.stage.style.transform='';node.svg.setAttribute('viewBox','0 0 '+canvas.width+' '+canvas.height);
     const key=JSON.stringify([panel.scene,panel.legend]);if(node.legendKey!==key){
       node.caption.replaceChildren(document.createTextNode(panel.scene+' | wheel: zoom, drag: pan'),...node.buttons);
       for(const entry of panel.legend){const label=document.createElement('span');label.textContent=' | '+entry.value+' ('+entry.count+')';label.style.color=entry.color;node.caption.append(label);}node.legendKey=key;
     }
     drawPath(node);if(container.children[i]!==node.figure)container.insertBefore(node.figure,container.children[i]||null);
   });
 }
 return {update,settle:commitGesture,cancel:cancelGesture};
}
V.panels={create};
})(window);
