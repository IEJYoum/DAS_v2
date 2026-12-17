(function(){'use strict';const V=DASV,{$,option,download}=V.app;
V.apps.threshold=async(h,input)=>{
 const scene=input.scene||Object.keys(h.bundle.context.scenes)[0];if(!h.bundle.context.scenes[scene])throw new Error('Unknown slide_scene');h.scene=scene;
 const measures=h.bundle.project.measurements,markers=Object.keys(measures),preferred=h.imageSlots().map(s=>s.channel).filter(m=>markers.includes(m));
 if(!markers.length)throw new Error('This viewer has display-only channels; no numeric measurements are available for thresholding');
 $('role-controls').innerHTML='<h3>Threshold / <span id="scene"></span></h3><label>Threshold Marker (X)<select id="x"></select></label><label>Context Marker (Y)<select id="y"></select></label><label>Threshold<input id="threshold" type="number" step="any"></label><label><input id="log" type="checkbox"> log: ln(1000*x+1)</label><button id="plot">Plot</button><button id="preview">Preview Positive Cells</button><div class="targets" id="targets"></div><button id="all">Select All Scenes</button><button id="memory">Save to Memory</button><button id="csv">Save Threshold CSV</button><input id="load-csv" type="file" accept=".csv"><button id="clear-memory">Clear Saved Memory</button><button id="labels">Save +/- Annotations</button><div id="threshold-table"></div>';$('scene').textContent=scene;
 markers.forEach(m=>{for(const id of ['x','y'])$(id).append(option(m,m));});$('x').value=preferred[0]||markers[0];$('y').value=preferred[1]||markers[1]||markers[0];
 for(const s of Object.keys(h.bundle.context.scenes)){const label=document.createElement('label'),check=document.createElement('input');check.type='checkbox';check.value=s;check.checked=s===scene;label.append(check,document.createTextNode(s));$('targets').append(label);}
 const initial=h.bundle.project.initial_thresholds||{};let saved=structuredClone(initial),working={},dirty={},pin=null,plotData=null,timer=null;
 const targets=()=>Array.from($('targets').querySelectorAll('input:checked'),n=>n.value);
 const threshold=()=>{if(!$('threshold').value.trim()||!Number.isFinite(Number($('threshold').value)))throw new Error('Enter a finite threshold');return Number($('threshold').value);};
 const canvas=(w,h)=>{const c=document.createElement('canvas');c.width=w;c.height=h;$('plots').append(c);return c;},scatter=canvas(760,520),hist=canvas(760,150);
 // Saved-threshold outlines: per marker a show toggle and colour; shown markers outline cells above
 // that marker's saved cutoff in this scene, layered under the green preview outline.
 const PALETTE=['#e06060','#60e060','#6090ff','#ffaa30','#e060e0','#60e0e0'],overlays={},shown=new Map();
 const overlay=marker=>overlays[marker]??={visible:false,color:PALETTE[Object.keys(overlays).length%PALETTE.length]};
 async function paint(stale=[]){
  for(const [marker,entry]of shown){if(!overlay(marker).visible||saved[marker]?.[scene]!==entry.value){stale.push(entry.selection);shown.delete(marker);}}
  for(const [marker,o]of Object.entries(overlays)){const value=saved[marker]?.[scene];if(!o.visible||shown.has(marker)||!Number.isFinite(value)||!measures[marker])continue;
   const r=await h.command('cells.select',{scope:[scene],predicate:[{column:measures[marker],op:'gte',value}]});shown.set(marker,{selection:r.selection,value});}
  const layers=[...Array.from(shown,([marker,entry])=>({selection:entry.selection,color:overlay(marker).color,opacity:1,style:'outline'})),...(pin?[{selection:pin,color:'#79e2b3',opacity:1,style:'outline'}]:[])];
  const current=h.engine.read().view.definition.panels[0];
  await h.command('view.set',{panels:[{...(current||h.panel(scene,'threshold',{size:[768,768]})),highlight:layers.length?layers:null}],columns:1});
  for(const selection of stale.filter(Boolean))await h.command('cells.forget',{selection});
 }
 function matrix(){$('threshold-table').replaceChildren();const scenes=Object.keys(h.bundle.context.scenes),table=document.createElement('table'),head=document.createElement('tr');
  ['Marker','Outline',...scenes].forEach(v=>{const th=document.createElement('th');th.textContent=v;head.append(th);});table.append(head);
  for(const [marker,values]of Object.entries(saved)){const tr=document.createElement('tr'),name=document.createElement('td'),td=document.createElement('td');name.textContent=marker;tr.append(name,td);
   if(Number.isFinite(values[scene])&&measures[marker]){const o=overlay(marker),box=document.createElement('span'),check=document.createElement('input'),color=document.createElement('input');
    box.className='overlay-cell';check.type='checkbox';check.checked=o.visible;check.title='Outline '+marker+' positives in '+scene;color.type='color';color.value=o.color;
    check.onchange=()=>h.run(async()=>{o.visible=check.checked;await paint();});color.onchange=()=>h.run(async()=>{o.color=color.value;await paint();});box.append(check,color);td.append(box);}
   scenes.forEach(s=>{const cell=document.createElement('td');cell.textContent=values[s]??'';tr.append(cell);});table.append(tr);}
  $('threshold-table').append(table);}
 // Old-viewer plots: log-density scatter (blue low -> red high) and a fine-binned X histogram drawn as a line.
 function draw(){
  const d=plotData,c=scatter.getContext('2d'),g=hist.getContext('2d');
  for(const [ctx,cv]of [[c,scatter],[g,hist]]){ctx.fillStyle='#07090c';ctx.fillRect(0,0,cv.width,cv.height);ctx.font='12px Segoe UI, Arial, sans-serif';}
  if(!d?.bounds){c.fillStyle='#eef1f4';c.fillText('No paired numeric measurements',24,34);return;}
  const raw=Number($('threshold').value),th=$('threshold').value.trim()&&Number.isFinite(raw)&&(!d.log||raw>=0)?(d.log?Math.log1p(1000*raw):raw):NaN;
  const [bx0,bx1,by0,by1]=d.bounds,pad=(a,b)=>{if(a===b)return [a-1,b+1];const m=(b-a)*.04;return [a-m,b+m];};
  const [xmin,xmax]=pad(Math.min(bx0,Number.isFinite(th)?th:bx0),Math.max(bx1,Number.isFinite(th)?th:bx1)),[ymin,ymax]=pad(by0,by1),suffix=d.log?' (log)':'';
  const W=760,L=58,R=18,axes=(ctx,top,bottom)=>{ctx.strokeStyle='rgba(255,255,255,0.34)';ctx.lineWidth=1;ctx.beginPath();ctx.moveTo(L,top);ctx.lineTo(L,bottom);ctx.lineTo(W-R,bottom);ctx.stroke();};
  const sx=v=>L+(v-xmin)/(xmax-xmin)*(W-L-R),sy=v=>466-(v-ymin)/(ymax-ymin)*(466-22);
  const line=(ctx,top,bottom)=>{if(!Number.isFinite(th))return;ctx.strokeStyle='#79e2b3';ctx.lineWidth=2;ctx.beginPath();ctx.moveTo(sx(th),top);ctx.lineTo(sx(th),bottom);ctx.stroke();};
  axes(c,22,466);const n=d.density_bins,cell=(v,a,b)=>b===a?0:Math.max(0,Math.min(n-1,Math.floor((v-a)/(b-a)*n))),max=Math.max(1,...d.density);
  for(const p of d.points){const t=Math.log1p(d.density[cell(p.y,by0,by1)*n+cell(p.x,bx0,bx1)]||1)/Math.log1p(max);c.fillStyle='hsla('+Math.round(220-220*t)+',92%,58%,0.58)';c.beginPath();c.arc(sx(p.x),sy(p.y),1.9,0,Math.PI*2);c.fill();}
  line(c,22,466);c.fillStyle='#eef1f4';c.fillText($('x').value+suffix,L,502);c.save();c.translate(16,466);c.rotate(-Math.PI/2);c.fillText($('y').value+suffix,0,0);c.restore();
  c.fillText(d.paired+' paired cells; '+d.points.length+' plotted',L+4,16);const high=c.measureText(' red high').width,low=c.measureText('density: blue low').width;c.fillStyle='#8fb9ff';c.fillText('density: blue low',W-R-high-low,36);c.fillStyle='#ff6969';c.fillText(' red high',W-R-high,36);
  axes(g,16,118);const top=Math.max(1,...d.counts),step=(bx1-bx0)/d.bins;g.strokeStyle='rgba(143,185,255,0.88)';g.lineWidth=1.6;g.beginPath();
  d.counts.forEach((count,i)=>{const x=sx(bx0+(i+.5)*step),y=118-(118-16)*count/top;i?g.lineTo(x,y):g.moveTo(x,y);});g.stroke();line(g,16,118);
  g.fillStyle='#eef1f4';g.fillText('x-axis histogram'+suffix+' | '+d.histogram_total+' cells',L,140);
 }
 async function plots(reset=false){plotData=await h.command('columns.scatter',{scene,x:measures[$('x').value],y:measures[$('y').value],log:$('log').checked,bins:256,density_bins:64});
  if(reset){const marker=$('x').value,value=working[marker]?.[scene]??saved[marker]?.[scene]??plotData.default_threshold;$('threshold').value=value??'';}draw();h.plotInfo={x:$('x').value,y:$('y').value,paired:plotData.paired,plotted:plotData.points.length,threshold:$('threshold').value};}
 async function preview(){const old=pin,r=await h.command('cells.select',{scope:[scene],predicate:[{column:measures[$('x').value],op:'gte',value:threshold()}]});pin=r.selection;
  await paint([old]);h.notice(r.count+' positive cells (>= '+threshold()+') in full '+scene+', outlined in green. '+h.bundle.project.measurement_note);}
 function remember(){const marker=$('x').value,value=threshold();if(!targets().length)throw new Error('Select target scenes');const patch={[marker]:Object.fromEntries(targets().map(s=>[s,value]))};working=V.projectIO.mergeThresholds(working,patch);saved=V.projectIO.mergeThresholds(saved,patch);dirty=V.projectIO.mergeThresholds(dirty,patch);matrix();}
 $('plot').onclick=()=>h.run(()=>plots(false));$('preview').onclick=()=>h.run(preview);
 $('x').onchange=()=>h.run(async()=>{await plots(true);await preview();});$('y').onchange=()=>h.run(()=>plots(false));$('log').onchange=()=>h.run(()=>plots(false));
 $('threshold').oninput=()=>{clearTimeout(timer);timer=setTimeout(()=>h.run(async()=>{const value=threshold(),marker=$('x').value;working=V.projectIO.mergeThresholds(working,{[marker]:{[scene]:value}});await plots(false);}),150);};
 $('all').onclick=()=>{$('targets').querySelectorAll('input').forEach(n=>n.checked=true);};$('memory').onclick=()=>h.run(async()=>{remember();await paint();h.notice('Saved per-scene thresholds to this window memory; CSV or annotations must be saved separately.');});
 $('csv').onclick=()=>h.run(async()=>{if(!Object.keys(saved).length)throw new Error('Save thresholds to memory first');
  if(h.projectHandle){saved=await V.projectIO.saveThresholds(h.projectHandle,h.bundle.project.thresholds_relative,dirty,saved,h.bundle.project.project_id||h.bundle.project.root);dirty={};matrix();h.notice('Merged edited thresholds into '+h.bundle.project.thresholds_relative+'.');}
  else{download(V.projectIO.thresholdCSV(saved),'studythresholds_'+Date.now()+'.csv','text/csv');h.notice('Downloaded all saved thresholds; project CSV not updated without its folder grant.');}
 },{settle:false});
 $('load-csv').onchange=()=>h.run(async()=>{const file=$('load-csv').files[0];if(!file)return;const patch=V.projectIO.readThresholds(await file.text());saved=V.projectIO.mergeThresholds(saved,patch);working=V.projectIO.mergeThresholds(working,patch);dirty=V.projectIO.mergeThresholds(dirty,patch);matrix();await plots(true);await preview();});
 $('clear-memory').onclick=()=>h.run(async()=>{saved={};working={};dirty={};matrix();await plots(true);await preview();});
 $('labels').onclick=()=>h.run(async()=>{if(!h.store.name())throw new Error('Open the DAS project folder before saving annotations');const marker=$('x').value,thresholds=Object.fromEntries(targets().filter(s=>Number.isFinite(saved[marker]?.[s])).map(s=>[s,saved[marker][s]]));if(!Object.keys(thresholds).length)throw new Error('Save thresholds for selected scenes first');
  const result=await h.command('thresholds.apply',{column:measures[marker],thresholds,target:'thresh_'+marker});await h.command('store.save',{});h.fillColumns();$('mail-column').value='thresh_'+marker;h.notice('Saved '+result.affected+' +/- cell annotations using each scene\'s saved threshold.');
 },{settle:false});
 h.afterStore=async()=>{await plots(true);await preview();};matrix();await plots(true);await preview();
};})();
