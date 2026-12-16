(function(){'use strict';const V=DASV,{$}=V.app;
V.apps.roi=async(h,input)=>{
 const scene=input.scene||Object.keys(h.bundle.context.scenes)[0];if(!h.bundle.context.scenes[scene])throw new Error('Unknown slide_scene');h.scene=scene;
 $('role-controls').innerHTML='<h3>ROI / <span id="scene"></span></h3><label>Annotation Column<input id="roi-column" value="Manual review"></label><label>Label<input id="roi-label" value="ROI_1"></label><button id="draw">Draw Polygon</button><button id="finish">Close / Preview</button><button id="back">Undo Vertex</button><button id="submit">Submit Batch</button><button id="discard">Discard Draft</button><button id="toggle">Toggle Overlays</button><div id="batches"></div>';$('scene').textContent=scene;
 const editable=await h.command('cells.select',{scope:[scene],predicate:'all',...(input.editable?{obs:input.editable}:{})});
 let points=[],drawing=false,selected=null,ids=[],compiled=false;const batches=[];
 h.sketch=()=>({focus:scene,points,drawing});
 // A subset launch outlines the editable cells (e.g. B cells) under the polygon's yellow selection.
 const layers=()=>{const list=[...(input.outline?[{selection:editable.selection,color:input.outline,opacity:1,style:'outline'}]:[]),...(selected?[{selection:selected,color:'#ffff00',opacity:.65}]:[])];return list.length?list:null;};
 async function paint(){const current=h.engine.read().view.definition.panels[0],polygon=selected&&points.length>=3?{points:points.map(p=>p.slice()),color:'#ffff00'}:null;
  await h.command('view.set',{panels:[{...(current||h.panel(scene,'roi',{size:[768,768]})),selection:editable.selection,highlight:layers(),polygon}],columns:1});}
 async function clear(){const old=selected;selected=null;ids=[];points=[];drawing=false;await paint();if(old)await h.command('cells.forget',{selection:old});}
 async function finish(){V.geometry.polygon(points);const old=selected,pin=await h.command('cells.select',{scope:[scene],predicate:'all',obs:input.editable||h.bundle.context.scenes[scene],polygon:points});selected=pin.selection;ids=h.engine.snapshot().selections.find(p=>p.id===selected).obs;drawing=false;await paint();if(old)await h.command('cells.forget',{selection:old});h.notice(ids.length+' editable cells selected. Submit a batch, then save.');}
 h.vertex=(panel,point,scale)=>{if(points.length>=3&&Math.hypot(point[0]-points[0][0],point[1]-points[0][1])*scale<10){h.run(finish);return;}if(points.length>=512)throw new Error('Polygon limit: 512 vertices');points.push(point);};
 function renderBatches(){$('batches').replaceChildren();batches.forEach((batch,i)=>{const row=document.createElement('p'),remove=document.createElement('button');row.textContent=batch.column+' = '+batch.label+' | '+batch.ids.length+' cells ';remove.textContent='Remove';remove.onclick=()=>h.run(async()=>{if(compiled)throw new Error('A save was attempted; retry saving before editing batches');batches.splice(i,1);renderBatches();});row.append(remove);$('batches').append(row);});}
 $('draw').onclick=()=>h.run(async()=>{if(!editable.count)throw new Error('No cells in the launched subset in '+scene);await clear();drawing=true;});
 $('finish').onclick=()=>h.run(finish);$('back').onclick=()=>h.run(async()=>{points.pop();});$('discard').onclick=()=>h.run(clear);
 $('submit').onclick=()=>h.run(async()=>{if(compiled)throw new Error('Retry the attempted save before adding batches');if(!ids.length)throw new Error('No cells in polygon/subset');const column=$('roi-column').value,label=$('roi-label').value;V.contracts.text(column,'column');batches.push({column,label,ids:ids.slice()});await clear();renderBatches();});
 $('toggle').onclick=()=>h.run(async()=>{const view=h.engine.snapshot().view;view.panels[0].overlay=view.panels[0].overlay?null:h.overlay();await h.command('view.set',view);});
 h.prepareEdits=async()=>{
  if(!batches.length)return;
  if(!compiled){const columns=new Map();for(const b of batches){if(!columns.has(b.column))columns.set(b.column,{});for(const id of b.ids)columns.get(b.column)[id]=b.label;}
   for(const [column,changes]of columns)await h.command('cells.label',{column,changes,value_type:'text'});compiled=true;h.fillColumns();if(columns.size===1)$('mail-column').value=columns.keys().next().value;}
 };
 $('save').onclick=()=>h.run(async()=>{
  if(!h.store.name())throw new Error('Open the configured DAS project folder before saving');await h.prepareEdits();
  await h.command('store.save',{});batches.length=0;compiled=false;h.fillColumns();renderBatches();h.notice('ROI annotations saved. Reload annotations in the main viewer to see them.');
 },{settle:false});
 h.afterStore=async()=>{await paint();};await paint();h.notice('Editable cells: '+editable.count+'. Polygons use mask centroids; click the first vertex to close.');
};})();
