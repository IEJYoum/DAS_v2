(async function () {
  'use strict';
  const status = document.getElementById('status');
  const finish = result => {
    const output = document.createElement('pre'); output.id = 'DASV_RESULT';
    output.textContent = JSON.stringify(result); document.body.appendChild(output);
  };
  try {
    const request = window.DASV_REQUEST;
    if (!request) throw new Error('No request supplied. Launch this core host through viewer.pilot.');
    if (request.replay) {
      // Evaluation: re-execute a transcript in a sandbox; nothing is published.
      const replay = await DASV.replay.create(request.replay, {context: request.context, scenes: request.scenes || {},
        columns: request.columns || [], columnRoot: request.column_root || document.baseURI});
      if (!replay.problems.length && !replay.missing.length) await replay.seek(replay.entries.length);
      const results = replay.results().map(r => ({n: r.n, name: r.entry.name, operation: r.entry.operation,
        recorded_ok: r.entry.ok, replayed_ok: r.replayed ? r.replayed.ok : null, skipped: !!r.skipped, mismatches: r.mismatches, notes: r.notes}));
      const outcome = replay.status();
      status.textContent = outcome;
      finish({ok: outcome === 'CLEAN', status: outcome, problems: replay.problems, missing_baseline: replay.missing,
        fingerprint: replay.fingerprint, recorded_fingerprint: replay.header.fingerprint, entries: results});
      return;
    }
    const publications = [];
    const engine = DASV.createSession(request.context, {
      records: request.records || [], snapshot: request.snapshot || null, errors: request.errors || [],
      columns:request.columns || [], columnRoot:request.column_root || document.baseURI,
      scenes:request.scenes || {}, app: 'pilot',
      publish: async records => {
        publications.push(records);
        return {status: 'publication_requested', ids: records.map(r => r.id)};
      }
    });
    window.DASV_SESSION = engine;
    const commands = [];
    for (const command of request.commands) {
      const options = {operation: command.operation, dryRun: command.dryRun || false};
      if (command.note !== undefined) options.note = command.note;
      const result = await engine.do(command.name, command.args, options);
      commands.push(result);
      if (!result.ok) break;
    }
    await engine.ready();
    const result = {ok: commands.every(c => c.ok), commands, publications,captures:engine.captures(),
      snapshot: engine.snapshot(), read: engine.read(), inspect: engine.inspect(), transcript: await engine.transcript()};
    status.textContent = JSON.stringify(result.read, null, 2);
    finish(result);
  } catch (err) {
    status.textContent = String(err.message || err);
    finish({ok: false, error: status.textContent});
  }
})();
