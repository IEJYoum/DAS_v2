(function(V){
'use strict';
function render(container,slots,onChange){
 container.replaceChildren();
 for(const slot of slots){
  const label=document.createElement('label'),input=document.createElement('input'),text=document.createElement('span');
  label.className='marker-control';label.style.color=slot.color;
  input.type='checkbox';input.checked=slot.visible;input.dataset.marker=slot.channel;
  input.setAttribute('aria-label',slot.channel+' visibility');
  label.onpointerdown=e=>e.preventDefault();
  input.onclick=e=>{if(e.detail>0)input.blur();};
  input.onkeydown=e=>{if(e.key==='Enter'){e.preventDefault();e.stopPropagation();}};
  input.onchange=()=>onChange(slot.channel,input.checked);
  text.textContent=slot.channel+' x'+slot.gain;
  label.append(input,text);container.append(label);
 }
}
V.markerControls={render};
})(DASV);
