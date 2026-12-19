// Transcript replay: re-execute a recorded session in an isolated engine.
// Used by the headless pilot (`--replay`, scientific verification). Watching a session uses the
// recording player (apps/player.js), which shows recorded output and never re-executes.
// Nothing outside the sandbox is touched: saves land in an in-memory store, loads
// return exactly the records the transcript says were loaded.
(function (root) {
  'use strict';
  const V = root.DASV, C = V.contracts, copy = x => structuredClone(x);
  const HEADER = ['session', 'app', 'parent', 'dataset', 'cell_index_rev', 'fingerprint', 'engine_api', 'browser', 'baseline'];

  function validate(transcript) {
    C.fields(transcript, ['contract', 'version', 'header', 'entries', 'records', 'missing', ...(C.own(transcript,'images')?['images']:[])], 'transcript');
    if(C.own(transcript,'images')&&!C.dictionary(transcript.images))throw new Error('invalid transcript images');
    if (transcript.contract !== 'dasv.transcript' || transcript.version !== 1) throw new Error('unsupported transcript contract/version');
    C.fields(transcript.header, HEADER, 'transcript header');
    if (!Array.isArray(transcript.entries) || !C.dictionary(transcript.records) || !Array.isArray(transcript.header.baseline)) throw new Error('invalid transcript body');
    transcript.entries.forEach((e, i) => {
      if (!Number.isSafeInteger(e.n) || typeof e.name !== 'string' || typeof e.ok !== 'boolean') throw new Error('invalid transcript entry ' + i);
      if (i && e.n <= transcript.entries[i - 1].n) throw new Error('transcript entries are not in command order');
    });
    return transcript;
  }

  async function pngHash(dataURL) {
    const bytes = Uint8Array.from(atob(dataURL.split(',', 2)[1]), c => c.charCodeAt(0));
    return Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256', bytes)), v => v.toString(16).padStart(2, '0')).join('');
  }

  const withoutTime = record => { const out = copy(record); delete out.at; return out; };

  // bundle = {context, scenes, columns, columnRoot}; options.captures=false skips view.capture (player).
  async function create(input, bundle, {captures = true} = {}) {
    const transcript = validate(copy(input)), header = transcript.header, entries = transcript.entries, records = transcript.records;
    const fingerprint = await V.files.hash(V.transcripts.fingerprintText(bundle.context, bundle.scenes, bundle.columns || []));
    const problems = [];
    const images=transcript.images||{};
    const required=new Set(entries.filter(e=>e.ok&&!e.dryRun).map(e=>e.name==='evidence.image'?e.args.sha256:['view.capture','review.next','review.previous'].includes(e.name)&&C.own(transcript,'images')?e.summary?.sha256:null).filter(Boolean));
    for(const hash of required){
      try{
        if(typeof images[hash]!=='string'||!images[hash].startsWith('data:image/png;base64,')||await pngHash(images[hash])!==hash)throw new Error('missing/corrupt');
      }catch(_){problems.push('recorded image missing or corrupt: '+hash);}
    }
    if (header.dataset !== bundle.context.dataset) problems.push('transcript dataset ' + header.dataset + ' differs from this viewer (' + bundle.context.dataset + ')');
    else if (header.fingerprint !== fingerprint) problems.push('viewer data differ from the recording (bundle fingerprint changed)');
    if (header.engine_api !== 1) problems.push('transcript engine API ' + header.engine_api + ' is not supported');
    const missing = header.baseline.filter(id => !C.own(records, id));
    let engine = null, position = 0, current = null, results = [];

    function reset() {
      engine = V.createSession(bundle.context, {
        records: header.baseline.filter(id => C.own(records, id)).map(id => copy(records[id])),
        session: header.session, app: header.app, parent: header.parent,
        columns: bundle.columns || [], scenes: bundle.scenes, columnRoot: bundle.columnRoot,
        // Reproduce the recorded outcome of external effects without performing them.
        publish: async batch => {
          if (current && !current.ok) throw new Error('recorded failure: ' + (current.error || 'save did not complete'));
          return {status: 'written', ids: batch.map(r => r.id)};
        },
        readStore: async () => ({records: (current?.loaded || []).map(id => {
          if (!C.own(records, id)) throw new Error('transcript lacks loaded record ' + id);
          return copy(records[id]);
        }), errors: [], pending: []})
      });
      position = 0; results = [];
    }

    async function compare(recorded, replayed) {
      const mismatches = [], notes = [];
      if (recorded.duplicate) {
        // A retry returns its original outcome; what matters is that it is again recognised as one.
        if (!replayed.duplicate) mismatches.push({field: 'duplicate', recorded: true, replayed: false});
        return {mismatches, notes, summary: null};
      }
      if (recorded.ok !== replayed.ok) mismatches.push({field: 'ok', recorded: recorded.ok, replayed: replayed.ok});
      if ((recorded.error || null) !== (replayed.error || null)) mismatches.push({field: 'error', recorded: recorded.error || null, replayed: replayed.error || null});
      const summary = V.transcripts.summarize(replayed);
      if (['view.capture','review.next','review.previous'].includes(recorded.name) && summary) {
        const png = engine.captures()[recorded.operation];
        if (png) { summary.sha256 = await pngHash(png); engine.releaseCapture(recorded.operation); }
        // Pixel identity is informational: it depends on browser/version, not only on the data.
        if (recorded.summary?.sha256 && summary.sha256 !== recorded.summary.sha256) notes.push({field: 'capture', recorded: recorded.summary.sha256, replayed: summary.sha256});
        delete summary.sha256;
      }
      const expected = recorded.summary ? copy(recorded.summary) : null;
      if (expected && ['view.capture','review.next','review.previous'].includes(recorded.name)) delete expected.sha256;
      if (!C.equal(expected, summary)) mismatches.push({field: 'summary', recorded: expected, replayed: summary});
      if (!C.equal(recorded.created || [], replayed.created || [])) mismatches.push({field: 'created', recorded: recorded.created || [], replayed: replayed.created || []});
      for (const id of replayed.created || []) {
        const made = engine.snapshot().pending.concat(engine.snapshot().committed).find(r => r.id === id);
        if (C.own(records, id) && made && !C.equal(withoutTime(records[id]), withoutTime(made))) mismatches.push({field: 'record', id});
      }
      return {mismatches, notes, summary};
    }

    async function step() {
      if (position >= entries.length) return null;
      const recorded = entries[position];
      current = recorded;
      let out;
      if (recorded.name === 'view.capture' && !captures) {
        // Still issue it (as a dry run, storing no image) so command numbers, and thus IDs, stay aligned.
        await engine.do(recorded.name, recorded.args, {operation: recorded.operation, dryRun: true});
        out = {n: recorded.n, entry: recorded, skipped: true, mismatches: [], notes: []};
      } else {
        const options = {operation: recorded.operation, dryRun: recorded.dryRun || false};
        if (C.own(recorded, 'note')) options.note = recorded.note;
        const replayed = await engine.do(recorded.name, recorded.args, options);
        out = {n: recorded.n, entry: recorded, replayed: {ok: replayed.ok, error: replayed.error || null}, ...await compare(recorded, replayed)};
      }
      current = null; results.push(out); position++;
      return out;
    }

    // Stepping back rebuilds from the start: the only state is what the commands produced.
    async function seek(target) {
      if (!Number.isInteger(target) || target < 0 || target > entries.length) throw new Error('replay position out of range');
      if (target < position) reset();
      while (position < target) await step();
    }

    function status() {
      if (problems.length) return 'INCOMPATIBLE_INPUT';
      if (missing.length) return 'INCOMPLETE_BASELINE';
      return results.some(r => r.mismatches.length) ? 'MISMATCH' : 'CLEAN';
    }

    reset();
    return {header, entries, images, fingerprint, problems, missing, step, seek, reset, status,
      position: () => position, results: () => results, engine: () => engine};
  }

  V.replay = {create, validate};
})(window);
