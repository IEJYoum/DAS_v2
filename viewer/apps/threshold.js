(function(){'use strict';const V=DASV,{$,option,csv,parseCSV,download}=V.app;
V.apps.threshold=async(h,input)=>{
 const scene=input.scene||Object.keys(h.bundle.context.scenes)[0];if(!h.bundle.context.scenes[scene])throw new Error('Unknown slide_scene');h.scene=scene;
 const measures=h.bundle.project.measurements,markers=Object.keys(measures),preferred=h.imageSlots().map(s=>s.channel).filter(m=>markers.includes(m));
 $('role-controls').innerHTML='<h3>Threshold / <span id="scene"></span></h3><label>Threshold Marker (X)<select id="x"></select></label><label>Context Marker (Y)<select id="y"></select></label><label>Threshold<input id="threshold" type="number" step="any"></label><label><input id="log" type="checkbox"> log: ln(1000*x+1)</label><button id="plot">Plot</button><button id="preview">Preview Positive Cells</button><div class="targets" id="targets"></div><button id="all">Select All Scenes</button><button id="memory">Save to Memory</button><button id="csv">Save Threshold CSV</button><input id="load-csv" type="file" accept=".csv"><button id="clear-memory">Clear Saved Memory</button><button id="labels">Save +/- Annotations</button><div id="threshold-table"></div>';$('scene').textContent=scene;
 markers.forEach(m=>{for(const id of ['x','y'])$(id).append(option(m,m));});$('x').value=preferred[0]||markers[0];$('y').value=preferred[1]||markers[1]||markers[0];
 for(const s of Object.keys(h.bundle.context.scenes)){const label=document.createElement('label'),check=document.createElement('input');check.type='checkbox';check.value=s;check.checked=s===scene;label.append(check,document.createTextNode(s));$('targets').append(label);}
 const initial=h.bundle.project.initial_thresholds||{};let saved=structuredClone(initial),working={},pin=null,plotData=null,timer=null;
 const targets=()=>Array.from($('targets').querySelectorAll('input:checked'),n=>n.value);
 const threshold=()=>{if(!$('threshold').value.trim()||!Number.isFinite(Number($('threshold').value)))throw new Error('Enter a finite threshold');return Number($('threshold').value);};
 const canvas=document.createElement('canvas');canvas.width=720;canvas.height=500;$('plots').append(canvas);
 function matrix(){$('threshold-table').replaceChildren();const table=document.createElement('table'),head=document.createElement('tr');['Marker',...Object.keys(h.bundle.context.scenes)].forEach(v=>{const th=document.createElement('th');th.textContent=v;head.append(th);});table.append(head);
  for(const [marker,values]of Object.entries(saved)){const tr=document.createElement('tr');[marker,...Object.keys(h.bundle.context.scenes).map(s=>values[s]??'')].forEach(v=>{const td=document.createElement('td');td.textContent=v;tr.append(td);});table.append(tr);}$('threshold-table').append(table);}
 function draw(){
  const c=canvas.getContext('2d'),d=plotData;c.fillStyle='#11151a';c.fillRect(0,0,720,500);if(!d?.bounds){c.fillStyle='#ddd';c.fillText('No paired numeric measurements',30,40);return;}
  const [xmin,xmax,ymin,ymax]=d.bounds,x=v=>60+(v-xmin)/(xmax-xmin||1)*620,y=v=>350-(v-ymin)/(ymax-ymin||1)*310;
  c.strokeStyle='#7b8794';c.beginPath();c.moveTo(60,35);c.lineTo(60,350);c.lineTo(680,350);c.stroke();
  const max=Math.max(1,...d.density),bin=(v,a,b)=>Math.max(0,Math.min(d.bins-1,Math.floor((v-a)/(b-a||1)*d.bins)));
  for(const p of d.points){const count=d.density[bin(p.y,ymin,ymax)*d.bins+bin(p.x,xmin,xmax)],light=40+50*Math.log1p(count)/Math.log1p(max);c.fillStyle='hsl(195 85% '+light+'%)';c.fillRect(x(p.x)-1,y(p.y)-1,2,2);}
  c.fillStyle='#ddd';c.font='12px Segoe UI';c.fillText($('y').value+' (Y)',10,18);c.fillText($('x').value+' (X)'+(d.log?' log':''),60,375);c.fillText(d.paired+' paired cells; '+d.points.length+' plotted',350,18);
  const largest=Math.max(1,...d.counts);c.fillStyle='#708bb2';d.counts.forEach((n,i)=>c.fillRect(60+i*620/d.bins,470-n/largest*70,620/d.bins-1,n/largest*70));
  const raw=Number($('threshold').value),value=d.log&&raw>=0?Math.log1p(1000*raw):raw;if($('threshold').value.trim()&&Number.isFinite(value)){c.strokeStyle='#ffbd45';c.beginPath();c.moveTo(x(value),30);c.lineTo(x(value),475);c.stroke();}
 }
 async function plots(reset=false){plotData=await h.command('columns.scatter',{scene,x:measures[$('x').value],y:measures[$('y').value],log:$('log').checked});
  if(reset){const marker=$('x').value,value=working[marker]?.[scene]??saved[marker]?.[scene]??plotData.default_threshold;$('threshold').value=value??'';}draw();h.plotInfo={x:$('x').value,y:$('y').value,paired:plotData.paired,plotted:plotData.points.length,threshold:$('threshold').value};}
 async function preview(){const old=pin,r=await h.command('cells.select',{scope:[scene],predicate:[{column:measures[$('x').value],op:'gt',value:threshold()}]});pin=r.selection;
  const current=h.engine.read().view.definition.panels[0];await h.command('view.set',{panels:[current?{...current,highlight:{selection:pin,color:'#ffff00',opacity:.6}}:h.panel(scene,'threshold',{size:[768,768],highlight:{selection:pin,color:'#ffff00',opacity:.6}})],columns:1});
  if(old)await h.command('cells.forget',{selection:old});h.notice(r.count+' positive cells (> '+threshold()+') in full '+scene+'. '+h.bundle.project.measurement_note);}
 function remember(){const marker=$('x').value,value=threshold();if(!targets().length)throw new Error('Select target scenes');working[marker]={...(working[marker]||{})};saved[marker]={...(saved[marker]||{})};for(const s of targets()){working[marker][s]=value;saved[marker][s]=value;}matrix();}
 $('plot').onclick=()=>h.run(()=>plots(false));$('preview').onclick=()=>h.run(preview);
 $('x').onchange=()=>h.run(async()=>{await plots(true);await preview();});$('y').onchange=()=>h.run(()=>plots(false));$('log').onchange=()=>h.run(()=>plots(false));
 $('threshold').oninput=()=>{clearTimeout(timer);timer=setTimeout(()=>h.run(async()=>{const value=threshold(),marker=$('x').value;working[marker]={...(working[marker]||{}),[scene]:value};await plots(false);}),150);};
 $('all').onclick=()=>{$('targets').querySelectorAll('input').forEach(n=>n.checked=true);};$('memory').onclick=()=>h.run(async()=>{remember();h.notice('Saved per-scene thresholds to this window memory; CSV or annotations must be saved separately.');});
 function csvText(){const scenes=Array.from(new Set(Object.values(saved).flatMap(v=>Object.keys(v))));return csv([['Markers',...scenes],...Object.entries(saved).map(([marker,values])=>[marker,...scenes.map(s=>values[s]??'')])]);}
 $('csv').onclick=()=>h.run(async()=>{if(!Object.keys(saved).length)throw new Error('Save thresholds to memory first');const text=csvText();
  if(h.projectHandle&&h.bundle.project.thresholds_relative){let dir=h.projectHandle;const parts=h.bundle.project.thresholds_relative.split('/');for(const part of parts.slice(0,-1))dir=await dir.getDirectoryHandle(part,{create:true});const file=await dir.getFileHandle(parts.at(-1),{create:true}),stream=await file.createWritable();try{await stream.write(text);await stream.close();}catch(e){await stream.abort().catch(()=>{});throw e;}h.notice('Saved threshold CSV in the DAS project.');}
  else{download(text,'study_thresholds_'+Date.now()+'.csv','text/csv');h.notice('Downloaded all saved thresholds; project CSV not updated without its folder grant.');}
 },{settle:false});
 $('load-csv').onchange=()=>h.run(async()=>{const file=$('load-csv').files[0];if(!file)return;const rows=parseCSV(await file.text());if(rows[0]?.[0]!=='Markers')throw new Error('CSV needs Markers as its first column');for(const row of rows.slice(1)){saved[row[0]]={...(saved[row[0]]||{})};for(let i=1;i<rows[0].length;i++)if(row[i]?.trim()){const value=Number(row[i]);if(!Number.isFinite(value))throw new Error('Invalid threshold value');saved[row[0]][rows[0][i]]=value;}}matrix();await plots(true);await preview();});
 $('clear-memory').onclick=()=>h.run(async()=>{saved={};working={};matrix();await plots(true);await preview();});
 $('labels').onclick=()=>h.run(async()=>{if(!h.store.name())throw new Error('Open the DAS project folder before saving annotations');const marker=$('x').value,thresholds=Object.fromEntries(targets().filter(s=>Number.isFinite(saved[marker]?.[s])).map(s=>[s,saved[marker][s]]));if(!Object.keys(thresholds).length)throw new Error('Save thresholds for selected scenes first');
  const result=await h.command('thresholds.apply',{column:measures[marker],thresholds,target:'thresh_'+marker});await h.command('store.save',{});h.fillColumns();$('mail-column').value='thresh_'+marker;h.notice('Saved '+result.affected+' +/- cell annotations using each scene\'s saved threshold.');
 },{settle:false});
 h.afterStore=async()=>{await plots(true);await preview();};matrix();await plots(true);await preview();
};})();
