(function (root) {
  'use strict';
  const V = root.DASV, C = V.contracts;
  async function decodeRuns(geometry, {maxPixels = 100000000, maxRuns = 100000000} = {}) {
    C.fields(geometry, ['contract', 'version', 'codec', 'width', 'height', 'labels', 'offsets', 'bounds', 'run_count', 'data'], 'geometry');
    if (geometry.contract !== 'dasv.geometry' || geometry.version !== 1 || geometry.codec !== 'pixel-runs-zlib-u32le') {
      throw new Error('unsupported geometry contract/version/codec');
    }
    const {width, height, run_count: count, labels, offsets} = geometry;
    if (![width, height, count].every(Number.isSafeInteger) || width <= 0 || height <= 0 || count < 0 ||
        width * height > maxPixels || count > maxRuns || count > width * height) throw new Error('invalid geometry dimensions/decode limits');
    if (!Array.isArray(labels) || !Array.isArray(offsets) || offsets.length !== labels.length + 1 || offsets[0] !== 0 || offsets.at(-1) !== count ||
        labels.some((x, i) => !Number.isInteger(x) || x <= 0 || x > 4294967295 || (i && labels[i - 1] >= x)) ||
        offsets.some((x, i) => !Number.isInteger(x) || (i && offsets[i - 1] >= x))) throw new Error('invalid labels/run offsets');
    const compressed = Uint8Array.from(atob(geometry.data), x => x.charCodeAt(0));
    const reader = new Blob([compressed]).stream().pipeThrough(new DecompressionStream('deflate')).getReader();
    const chunks = []; let length = 0;
    try {
      while (true) {
        const {value, done} = await reader.read(); if (done) break;
        length += value.length;
        if (length > count * 12) throw new Error('compressed run length exceeds declaration');
        chunks.push(value);
      }
    } catch (err) { await reader.cancel().catch(() => {}); throw err; }
    if (length !== count * 12) throw new Error('compressed run length does not match declaration');
    const bytes = new Uint8Array(length); let cursor = 0;
    for (const chunk of chunks) {bytes.set(chunk, cursor); cursor += chunk.length;}
    const view = new DataView(bytes.buffer), runs = new Uint32Array(count*3), bounds = [],centers=[];
    for (let cell = 0; cell < labels.length; cell++) {
      let minX = width, minY = height, maxX = 0, maxY = 0, previous = null,area=0,sumX=0,sumY=0;
      for (let i = offsets[cell]; i < offsets[cell + 1]; i++) {
        const y = view.getUint32(i * 12, true), x0 = view.getUint32(i * 12 + 4, true), x1 = view.getUint32(i * 12 + 8, true);
        if (y >= height || x0 >= x1 || x1 > width || (previous && (y < previous[0] || (y === previous[0] && x0 <= previous[1])))) {
          throw new Error('invalid/unsorted pixel run');
        }
        previous = [y, x0]; minX = Math.min(minX, x0); minY = Math.min(minY, y);
        maxX = Math.max(maxX, x1); maxY = Math.max(maxY, y + 1);
        const length=x1-x0;area+=length;sumX+=length*(x0+x1)/2;sumY+=length*(y+.5);
        runs.set([y,x0,x1],i*3);
      }
      bounds.push([minX, minY, maxX, maxY]);
      centers.push([sumX/area,sumY/area]);
    }
    if (JSON.stringify(bounds) !== JSON.stringify(geometry.bounds)) throw new Error('cell bounds do not match runs');
    const order=Uint32Array.from({length:count},(_,i)=>i);
    order.sort((a,b)=>runs[a*3]-runs[b*3] || runs[a*3+1]-runs[b*3+1]);
    for(let i=1;i<order.length;i++) {
      const a=order[i-1]*3,b=order[i]*3;
      if(runs[a]===runs[b] && runs[b+1]<runs[a+2]) throw new Error('overlapping pixel runs');
    }
    return {width,height,labels:labels.slice(),offsets:offsets.slice(),bounds,centers,runs,order};
  }
  function cell(geometry,label) {
    if(!Number.isInteger(label)) throw new Error('mask label must be an integer');
    let low=0,high=geometry.labels.length;
    while(low<high){const mid=(low+high)>>>1; if(geometry.labels[mid]<label) low=mid+1; else high=mid;}
    if(geometry.labels[low]!==label) throw new Error('unknown mask label: '+label);
    return {bounds:geometry.bounds[low].slice(),runs:geometry.runs.subarray(geometry.offsets[low]*3,geometry.offsets[low+1]*3)};
  }
  function hit(geometry,x,y) {
    if(!Number.isFinite(x)||!Number.isFinite(y)) throw new Error('hit coordinates must be finite');
    if(x<0||y<0||x>=geometry.width||y>=geometry.height) return 0;
    x=Math.floor(x); y=Math.floor(y);
    let low=0,high=geometry.order.length;
    while(low<high){const mid=(low+high)>>>1,r=geometry.order[mid]*3; if(geometry.runs[r]<y||(geometry.runs[r]===y&&geometry.runs[r+1]<=x)) low=mid+1; else high=mid;}
    if(!low) return 0;
    const run=geometry.order[low-1],r=run*3;
    if(geometry.runs[r]!==y||x>=geometry.runs[r+2]) return 0;
    low=0; high=geometry.labels.length;
    while(low<high){const mid=(low+high)>>>1; if(geometry.offsets[mid+1]<=run) low=mid+1; else high=mid;}
    return geometry.labels[low];
  }
  async function decode(geometry,limits) {
    const decoded=await decodeRuns(geometry,limits),mask=new Uint32Array(decoded.width*decoded.height);
    for(let c=0;c<decoded.labels.length;c++) for(let i=decoded.offsets[c];i<decoded.offsets[c+1];i++) {
      const [y,x0,x1]=decoded.runs.subarray(i*3,i*3+3); mask.fill(decoded.labels[c],y*decoded.width+x0,y*decoded.width+x1);
    }
    return {...decoded,mask};
  }
  function polygon(points){
    if(!Array.isArray(points)||points.length<3||points.length>512||points.some(p=>!Array.isArray(p)||p.length!==2||p.some(n=>!Number.isFinite(n))))throw new Error('polygon needs 3-512 finite native [x,y] vertices');
    let area=0;for(let i=0;i<points.length;i++){const a=points[i],b=points[(i+1)%points.length];area+=a[0]*b[1]-b[0]*a[1];}
    if(!Number.isFinite(area)||Math.abs(area)<1e-12)throw new Error('polygon has zero or invalid area');
    return points;
  }
  function inside(point,points){
    let result=false;const [x,y]=point;
    for(let i=0,j=points.length-1;i<points.length;j=i++){
      const [ax,ay]=points[j],[bx,by]=points[i],dx=bx-ax,dy=by-ay;
      if(Math.abs(dx*(y-ay)-dy*(x-ax))<=1e-9*Math.hypot(dx,dy)&&x>=Math.min(ax,bx)-1e-9&&x<=Math.max(ax,bx)+1e-9&&y>=Math.min(ay,by)-1e-9&&y<=Math.max(ay,by)+1e-9)return true;
      if((ay>y)!==(by>y)&&x<(bx-ax)*(y-ay)/(by-ay)+ax)result=!result;
    }return result;
  }
  function polygonLabels(geometry,points){
    polygon(points);return new Set(geometry.labels.filter((label,i)=>inside(geometry.centers[i],points)));
  }
  V.geometry = {decode,decodeRuns,cell,hit,polygon,inside,polygonLabels};
})(window);
