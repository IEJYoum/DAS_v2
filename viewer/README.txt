Fresh viewer core
=================
Not a replacement viewer UI yet. No old viewer/classifier imports or compatibility
reader. Existing DAS entry points and original viewer files are untouched.

Implemented
  Exact loaded-cell context and immutable typed column records (version 1).
  Sequential edits, sibling conflict versions, semantic retry deduplication.
  Scope-independent records; visible per-lineage quarantine rather than store outage.
  Python filesystem publication; Python/JS record materialization parity.
  Lossless pixel-run geometry, deflated on disk, verified in Python and JS.
  Serialized commands, real dry-run validation, inspect/read/undo, snapshot restore.
  Headless label/save/reopen through an installed Chromium browser; no folder grant.
  Typed cell queries, pinned selections, seeded samples and bounded column/history reads.
  Explicit small-scene/channel/cell preparation and shared derivative cache.

Run focused tests from DAS_v2, in the DAS environment:
  python -m unittest discover -s tests -p "test_viewer_engine_*.py" -v
Browser tests need Chrome/Chromium/Edge. Set DASV_BROWSER or pass --browser if it
is not discovered. Missing browser skips browser tests; it is not a browser pass.

Run the supplied synthetic agent request, choosing explicit output locations:
  python -m viewer.pilot --bundle tests/fixtures/viewer_engine_bundle
    --request tests/fixtures/viewer_engine_request.json
    --store C:/Temp/dasv-core/store --session C:/Temp/dasv-core/session.json
    --out C:/Temp/dasv-core/result.json
The command is one line; line breaks above are for readability. This writes only
the supplied store/session/result. Repeating with the same session and operation
IDs does not repeat a successful save. A different edit needs a new operation ID.
Requests contain only contract/version/commands. The bundle supplies cell IDs and
scope; requests cannot inject unpublished records as committed. --strict makes any
store error fatal. Normally healthy columns remain usable, with errors/degraded
and error_count visible in the result. The browser uses normal file:// security.

Core APIs
  contracts.validate_context / validate_record: strict loaded-cell edit validation;
    allow_external=True is for importing records of the same dataset.
  records.make_record / materialize: exact scoped changes and all branch tips.
  records.write_record / load_store: complete envelopes in reserved record dirs.
  geometry.encode_mask / decode_mask: pixel-exact labeled runs; zero background.
  build.build_bundle(context, sources, selection, cache_root, out): explicit
    source paths and obs->mask-label mapping, not file-pattern discovery.
  build.preflight_tree_triplet(run, scenes): streaming read-only input check.
  engine: DASV.createSession(context, options), then inspect/do/read/pending/snapshot.
  pilot.execute: browser engine operations plus Python publication receipts.

cells.label {column, changes} continues the current tip by name or stable ID.
For a new column, also provide value_type. Alternatively use {column, obs, value}.
Scope is derived from loaded obs IDs; receipts identify resolved column/parent/tip.
cells.patch is the explicit low-level form for deliberate branch selection/forks.
Ambiguous stable IDs fail instead of choosing a fork. Same-parent competing
versions remain separate; display aliases are not identity. At a collision, the
earlier root/divergence timestamp wins the base name (ID breaks same-millisecond
ties, never arrival order). Clock skew
may change display suffixes, never stable identity.
Null explicitly unsets a value; omitted IDs remain unchanged. Text, numeric zero,
empty text, booleans and missingness are not coerced into one another.

Dataset identity is the compatibility boundary; cell_index_rev is provenance.
Imports retain all record assignments, but materialize only loaded IDs and report
out_of_scope counts. A subset cannot prove external IDs belong to the source
universe: the producer must reuse dataset identity only for the same cell identity
scheme. Resegmentation/rekeying needs a new dataset and explicit migration.
Malformed records, ID/operation conflicts and missing/cyclic ancestry quarantine
the affected revisions/descendants, not unrelated columns. read()/inspect() expose
the errors. materialize(..., strict=True) is available for validation gates.
The disk store, not the snapshot, establishes committed status. Missing previously
saved records are retained as pending with a warning; never republished on restore.

Agent Queries
  cells.select {scope:["A"], predicate:[{column:"predicted_class",op:"eq",value:"EPI"}]}
    with operation="pick" stores a pinned selection named "pick". Optional
    sample:{count:5,seed:0} selects a repeatable sample (fails if fewer than 5 match).
  cells.label {column:"Review",selection:"pick",value:"checked",value_type:"text"}
    labels every pinned ID, not just the bounded preview. Then store.save.
  columns.read / columns.count {column:"Review",scope:"all",offset:0,limit:100}
    return exact counts and next_offset. read distinguishes absent from explicit null;
    count reports typed non-null values plus unset/unassigned totals separately.
  columns.history {column:"Review",limit:100} reads current-tip edit provenance,
    newest first, not command replay. It follows semantic parent aliases.
Predicate terms are ANDed; operators: eq, in, gt/gte/lt/lte, missing, present.
Use explicit "all" for all loaded scenes or all cells. No eval, string coercion,
regex or implicit empty=all. missing includes absent/null; eq:null only matches
explicit null. Zero, false and empty text are present. Ordered comparisons are numeric.
Selections pin exact IDs and source revisions, persist with session version 2,
and are not recomputed on restore. Changed source revisions or out-of-scope IDs
block selection-based edits: select again. Superset rebuilds do not expand old pins.
Old version-1 core snapshots are intentionally rejected; use a fresh session path.
cells.forget {selection:"pick"} releases a pin, not records or edit history. Use a
new selection operation ID if choosing again; retrying an old operation returns
its historical receipt, not a new pin. Scene/all-cell order is indexed once per session.
Queries currently use record-store test/input columns. Triplet sources will be
read-only per-scene columnar chunks, with sparse records reading through to the
chunk revision they edit. Do not serialize full triplet columns into edit records.
That integration is the next pass; no claim of a complete viewer UI.

Not implemented or claimed
  Tissue renderer, image LOD, capture/PNG pilot output, spatial selection tools,
  blinding, mail, app extension manifests, live follow, browser folder writer,
  complete real-data build adapter and production bundle loader.
  Chunk-backed source columns/edit-over-built are next, not implemented yet.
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
  Cache identity is full source SHA-256/size plus settings/codec, not native paths
  or mtimes. Digests are memoized by native path/stat facts; a new alias/OS reads
  source bytes once to establish identity but reuses identical prepared assets.
  build_bundle(..., verify_sources=True) forces fresh source hashing. Stat-memoized
  reads assume source bytes have not changed while all recorded stat facts remain
  identical. Source changes observed during hashing/decoding/build abort explicitly.
  Artifact integrity is checked on reuse; no hardlink or weaker verification added.
  Pilot/tests share browser.run_html: explicit DOM result readiness, file capture,
  per-launch profile, bounded shutdown of its own headless process. Browser exit
  and inherited pipe EOF are not readiness. No larger timeout or command retry.
  Pilot results include browser timing/exit diagnostics. Unreleased scratch locks
  warn explicitly, without masking a completed command or its original failure.
  Full scene geometry can be reused across selected cell sets. Loaded context and
  session snapshots are currently explicit selected-row data, not final columnar
  large-study storage. Validation/materialization costs need later profiling.
  Core bundle preparation currently emits full-resolution PNGs, not image LOD.

See _planning/viewer_core_review_v4.txt for the latest review scope and evidence.
