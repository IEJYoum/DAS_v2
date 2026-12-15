Fresh viewer core - first review batch
======================================
Not a replacement viewer UI yet. No old viewer/classifier imports or compatibility
reader. Existing DAS entry points and original viewer files are untouched.

Implemented
  Exact loaded-cell context and immutable typed column records (version 1).
  Sequential edits, sibling conflict versions, semantic retry deduplication.
  Python filesystem publication; Python/JS record materialization parity.
  Lossless pixel-run geometry, deflated on disk, verified in Python and JS.
  Serialized commands, real dry-run validation, inspect/read/undo, snapshot restore.
  Headless label/save/reopen through an installed Chromium browser; no folder grant.
  Explicit small-scene/channel/cell preparation and shared derivative cache.

Run focused tests from DAS_v2, in the DAS environment:
  python -m unittest discover -s tests -p "test_viewer_engine_*.py" -v
Browser tests need Chrome/Chromium/Edge. Set DASV_BROWSER or pass --browser if it
is not discovered. Missing browser skips browser tests; it is not a browser pass.

Run the supplied synthetic agent request, choosing explicit output locations:
  python -m viewer.pilot --request tests/fixtures/viewer_engine_request.json
    --store C:/Temp/dasv-core/store --session C:/Temp/dasv-core/session.json
    --out C:/Temp/dasv-core/result.json
The command is one line; line breaks above are for readability. This writes only
the supplied store/session/result. Repeating with the same session and operation
IDs does not repeat a successful save. A different edit needs a new operation ID.

Core APIs
  contracts.validate_context / validate_record: strict loaded-universe validation.
  records.make_record / materialize: exact scoped changes and all branch tips.
  records.write_record / load_store: complete envelopes in reserved record dirs.
  geometry.encode_mask / decode_mask: pixel-exact labeled runs; zero background.
  build.build_bundle(context, sources, selection, cache_root, out): explicit
    source paths and obs->mask-label mapping, not file-pattern discovery.
  build.preflight_tree_triplet(run, scenes): streaming read-only input check.
  engine: DASV.createSession(context, options), then inspect/do/read/pending/snapshot.
  pilot.execute: browser engine operations plus Python publication receipts.

Initial records have parent=null. Further edits identify their exact parent
revision. Same-parent competing versions remain separate; aliases are not identity.
Null explicitly unsets a value; omitted IDs remain unchanged. Text, numeric zero,
empty text, booleans and missingness are not coerced into one another.

Not implemented or claimed
  Tissue renderer, image LOD, capture/PNG pilot output, selection predicates,
  blinding, mail, app extension manifests, live follow, browser folder writer,
  complete real-data build adapter and production bundle loader.
  Command-log execution replay is deliberately not exposed. Sessions restore
  validated state without rerunning historical commands or external effects.

Review limits / physical assumptions
  Python reserves a unique record directory with mkdir and publishes record.json
  inside it. Interrupted reservations remain pending; no automatic lock stealing,
  deletion or compaction. A future browser writer must honor this publication
  protocol or propose a reviewed replacement, not overwrite existing records.
  Actual SMB/browser grants and OS-crash durability are not established by local
  tests. fsync is applied to file content, not a cross-platform directory protocol.
  Pilot snapshots have one owner. A .busy directory refuses competing processes
  rather than losing unsaved state; a crashed reservation needs explicit recovery.
  Different people/agents should use different session snapshot paths.
  The prepared-asset cache uses path/size/mtime_ns source signatures, and SHA-256
  for artifact integrity; it is not a raw-source content hash. Annotation changes
  do not affect channel/geometry cache keys.
  Full scene geometry can be reused across selected cell sets. Loaded context and
  session snapshots are currently explicit selected-row data, not final columnar
  large-study storage. Validation/materialization costs need later profiling.
  Core bundle preparation currently emits full-resolution PNGs, not image LOD.

See _planning/viewer_core_review_v1.txt for review instructions and test evidence.
