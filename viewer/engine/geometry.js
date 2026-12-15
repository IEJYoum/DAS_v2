(function (root) {
  'use strict';
  const V = root.DASV, C = V.contracts;
  async function decode(geometry, {maxPixels = 100000000, maxRuns = 100000000} = {}) {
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
    const view = new DataView(bytes.buffer), mask = new Uint32Array(width * height), bounds = [];
    for (let cell = 0; cell < labels.length; cell++) {
      let minX = width, minY = height, maxX = 0, maxY = 0, previous = null;
      for (let i = offsets[cell]; i < offsets[cell + 1]; i++) {
        const y = view.getUint32(i * 12, true), x0 = view.getUint32(i * 12 + 4, true), x1 = view.getUint32(i * 12 + 8, true);
        if (y >= height || x0 >= x1 || x1 > width || (previous && (y < previous[0] || (y === previous[0] && x0 <= previous[1])))) {
          throw new Error('invalid/unsorted pixel run');
        }
        previous = [y, x0]; minX = Math.min(minX, x0); minY = Math.min(minY, y);
        maxX = Math.max(maxX, x1); maxY = Math.max(maxY, y + 1);
        for (let x = x0; x < x1; x++) {
          const pixel = y * width + x;
          if (mask[pixel]) throw new Error('overlapping pixel runs');
          mask[pixel] = labels[cell];
        }
      }
      bounds.push([minX, minY, maxX, maxY]);
    }
    if (JSON.stringify(bounds) !== JSON.stringify(geometry.bounds)) throw new Error('cell bounds do not match runs');
    return {width, height, labels: labels.slice(), mask, bounds};
  }
  V.geometry = {decode};
})(window);
