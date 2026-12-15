(async function () {
  'use strict';
  const status = document.getElementById('status');
  try {
    const request = window.DASV_REQUEST;
    if (!request) throw new Error('No request supplied. Launch this core host through viewer.pilot.');
    const publications = [];
    const engine = DASV.createSession(request.context, {
      records: request.records || [], snapshot: request.snapshot || null, errors: request.errors || [],
      columns:request.columns || [], columnRoot:request.column_root || document.baseURI,
      scenes:request.scenes || {},
      publish: async records => {
        publications.push(records);
        return {status: 'publication_requested', ids: records.map(r => r.id)};
      }
    });
    window.DASV_SESSION = engine;
    const commands = [];
    for (const command of request.commands) {
      const result = await engine.do(command.name, command.args, {
        operation: command.operation, dryRun: command.dryRun || false
      });
      commands.push(result);
      if (!result.ok) break;
    }
    await engine.ready();
    const result = {ok: commands.every(c => c.ok), commands, publications,captures:engine.captures(),
      snapshot: engine.snapshot(), read: engine.read(), inspect: engine.inspect()};
    status.textContent = JSON.stringify(result.read, null, 2);
    const output = document.createElement('pre'); output.id = 'DASV_RESULT';
    output.textContent = JSON.stringify(result); document.body.appendChild(output);
  } catch (err) {
    status.textContent = String(err.message || err);
    const output = document.createElement('pre'); output.id = 'DASV_RESULT';
    output.textContent = JSON.stringify({ok: false, error: status.textContent}); document.body.appendChild(output);
  }
})();
