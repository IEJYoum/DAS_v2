Fresh viewer core
=================
Agent output default: viewer.pilot --project PROJECT --request REQUEST.json
creates PROJECT/viewer_sessions/<UTC stamp>_<label> with a preloaded watch.html,
transcript, continuation snapshot and numbered evidence. See
_usage_guides/viewer_recipes_v0.txt for continuation, scratch paths and replay.

Separate main/ROI/threshold apps share one engine. Project-aware generation and
piloting use the existing support.project_config owner, not a browser preference
store. Browser folder permission is separate from knowing a configured path.
The production legacy HTML menu has not been switched to this engine; original
viewer files and classifier behavior are unchanged. See the viewer recipe guide
for the current input/output contracts.

Implemented
  Seeded source-blind single-cell review, two new output columns, additive marker
  presets, human keyboard/hover app and agent batch captures. See
  _usage_guides/cell_annotation_review_v0.txt; setup is home.viewer_cell_review.
  Exact loaded-cell context and immutable typed column records (version 1).
  Sequential edits, sibling conflict versions, semantic retry deduplication.
  Scope-independent records; visible per-lineage quarantine rather than store outage.
  Python/browser flat-file publication; Python/JS record materialization parity.
  Lossless pixel-run geometry, deflated on disk, verified in Python and JS.
  Serialized commands, real dry-run validation, inspect/read/undo, snapshot restore.
  Headless label/save/reopen through an installed Chromium browser; no folder grant.
  Typed cell queries, pinned selections, seeded samples and bounded column/history reads.
  Explicit small-scene/channel/cell preparation and shared derivative cache.
  Read-only scene column chunks; lazy Float64/categorical reads and sparse edits over built sources.
  Tiled channel LOD, lossless per-cell runs, shared native-camera screen/PNG renderer.
  Polygon ROI selection, threshold histograms/previews and sparse DAS mailbox export.

Run focused tests from DAS_v2, in the DAS environment:
  python -m unittest discover -s tests -p "test_viewer_engine_*.py" -v
Browser tests need Chrome/Chromium/Edge. Set DASV_BROWSER or pass --browser if it
is not discovered. Missing browser skips browser tests; it is not a browser pass.
Headless operation also needs websocket-client>=1.8,<2 (included in environment.yml).
The disk-opened human page does not require that Python dependency.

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
  records.write_record / load_store: complete envelopes in flat ID+payload-hash files.
  geometry.encode_mask / decode_mask: pixel-exact labeled runs; zero background.
  build.build_bundle(context, sources, selection, cache_root, out): explicit
    source paths and obs->mask-label mapping, not file-pattern discovery.
  build.preflight_tree_triplet(run, scenes): streaming read-only input check.
  columns.build_table_bundle(paths, scenes, columns, dataset=...,cache_root=...,out=...):
    aligned CSV input -> table-only bundle; no TIFF/image processing.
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
Selections pin exact IDs and source revisions, persist with session version 3,
and are not recomputed on restore. Changed source revisions or out-of-scope IDs
block selection-based edits: select again. Superset rebuilds do not expand old pins.
Old version-1/2 core snapshots are intentionally rejected; use a fresh session path.
cells.forget {selection:"pick"} releases a pin, not records or edit history. Use a
new selection operation ID if choosing again; retrying an old operation returns
its historical receipt, not a new pin. Scene/all-cell order is indexed once per session.
Queries use one value accessor over read-only scene chunks plus sparse record edits.
Numeric chunks are Float64 arrays; text/boolean chunks are Uint32 codes/categories.
Chunks are compressed, content-hashed classic-script sidecars loaded on demand
under ordinary file:// permissions. No bulk source data in records or snapshots.
cells.label on a built column pins its built revision as parent; unchanged cells
read through, while null explicitly clears. read().columns values_are="overrides"
for built columns: use columns.read/count for source-inclusive values. read().built
reports loaded chunks/array bytes without triggering more loads.

Prepare tables (one line, line breaks for readability):
  python -m viewer.columns --obs DATA_obs.csv --df DATA_df.csv --dfxy DATA_dfxy.csv
    --scene SCENE_ID --column obs:text:predicted_class --column df:number:Signal
    --dataset EXPLICIT_DATASET_ID --cache CACHE_DIR --out NEW_BUNDLE_DIR
Use that bundle with the same viewer.pilot CLI. Source column hashes cover the
full requested columns, not selected scenes; subset->superset keeps base identity.
CSV blanks mean missing; literal empty text remains supported by the chunk codec
and edit records, but CSV blanks cannot distinguish it. Types are explicit.
Changed source revisions do not silently rebase edits. Missing old bases quarantine
those edits until an explicit migration/reference is supplied. No compatibility reader.

Rendering / Review App
  python -m viewer.render_build --assets PREPARED_IMAGE_BUNDLE --tables TABLE_BUNDLE
    --cache CACHE_DIR --out NEW_REVIEW_BUNDLE
The exact dataset/scene/obs-row scope must match; no guessed joins. Packaging reads
prepared assets, not original TIFFs. Open NEW_REVIEW_BUNDLE/index.html. Scene/channel
controls include none, gain/color, categorical overlays, wheel zoom, drag pan,
filter-based annotation, direct granted-folder saving and native edit download.
In Edge/Chrome, choose a dedicated, empty annotation store folder (not the bundle
root), then Save Annotations. Reload Annotations reads that folder explicitly.
On reopening the page choose the same folder; edits remain independent of DAS.
Folder grants require a real user click and may depend on browser/OS policy. The
physical grant/write must be checked on the target workstation. Native export and
Python import remain available when grants are unavailable:
  python -m viewer.import_records --file EXPORT.json --bundle BUNDLE --store STORE
Both writers share the same file layout; neither save/import alters DAS obs.

view.set {panels:[{id,scene,region:"full"|[x,y,w,h],size:[w,h],slots:[{channel,color,gain}],
  overlay:null|{column,opacity,revision?,colors?:[{value,color}]},
  highlight?:null|LAYER|[LAYER,...up to 16]}],columns:1}
  LAYER={selection,color,opacity,style?:"fill"|"outline"}; outlines are a 2 output px band inside
  each cell's mask edge. meta.highlighted counts distinct cells; meta.highlights counts per layer.
view.refresh follows the selected annotation branch; an ambiguous fork fails rather
than selecting another. view.capture {panel:"all"|id,token?:exact_render_token} uses
the same canvases as the human page. Captures are native-region/LOD/revision aware.
During mouse gestures the host transforms the existing canvas+polygon immediately,
then coalesces wheel input into a settled render after 120 ms (pan settles on release).
Apps mark this transient state with session.preview(panelID,nativeRegion), clearing
with null or a successful view.set. read().view exposes previewing/preview_regions
and ready=false; capture refuses unsettled pixels instead of returning an old image.
Coordinate tools settle the camera before accepting points. Save/Reload cancel the
transient preview, so annotation persistence never waits on image-tile I/O.
Pass --capture-dir to the pilot (CLI defaults beside --out); PNGs are content-addressed,
not stored in history/snapshots. Capture delivery failures do not discard save receipts.
Snapshots restore view definitions, not external saves/imports. Camera padding is
10 output pixels; the UI rescales pointer coordinates through the actual canvas
rectangle. The interactive viewport adds a fixed 10 CSS-pixel clickable border;
polygon vertices can be outside the native image, at any zoom.
Optional explicit palettes support DAS/allcolors handoff. Defaults are deterministic,
not a copy of the old viewer's palette. Selection previews use the same mask-fill
layer whether selected by ROI, a text filter or a numeric threshold.

ROI / Threshold Workspaces
  Focus / ROI on a scene opens its larger view. Start Polygon, click vertices,
  Preview Polygon, then Label Selected Cells. Optional exact-text filtering limits
  the ROI to that annotation subset. Empty selection never means all cells.
  cells.select accepts polygon:[[x,y],...] with exactly one scene in scope. The
  rule is mask pixel-area centroid inside/on polygon, not any-boundary overlap or
  exported dfxy coordinates. Only explicitly loaded obs->mask-label mappings count.
  Polygons use even/odd filling; zero-area/invalid polygons are rejected.
  Thresholds select numeric triplet values >= the chosen value, not image pixels
  or display gain. columns.histogram {column,scope,bins?,threshold?} is the same
  bounded histogram/count API for agents. Null/unassigned cells are excluded.
  Set / Preview saves this scene's threshold; Set All explicitly replaces it for
  all loaded scenes. Blank is unset, zero is valid. Label Above Saved Thresholds
  labels above-threshold cells only; below/missing cells are unchanged.
  Threshold JSON keeps exact column revisions and per-scene values. CSV exports
  Markers-by-slide_scene for existing DAS study-threshold tooling. No auto-restore
  or defaults overwrite loaded values. Download thresholds before closing.
  Apply View changes channels/overlay without leaving the focused workspace.

Annotations / Mail Out
  Download Pending Edits preserves native revisions. Reopen that JSON in this
  page, or records.import {records:[native_envelope_strings]}, to stage healthy
  lineages without rebuilding images. Duplicate IDs/content are not staged twice;
  bad entries are reported, local conflicts rejected. This is not disk publication.
  Download Annotation Mail CSV exports sparse changes of the annotation column
  named in the input, with column,index,label and exact obs indexes. Move it into
  the intended project's mailbox, then explicitly check mail in DAS. No live DAS
  mutation or delivery is implied by a browser download.
  For agents, publish native records via Python first, then export that column:
    python -m viewer.mail --bundle BUNDLE --store STORE --column "ROI annotation"
      --out PROJECT/_roi_mailbox/ifa_roi_patch_0001.csv
  --out is explicit and replaceable; choose a new numbered name to retain old mail.
  Only changed text annotations are exported, not all untouched built values.
  Padded column/index names and explicit nulls are rejected: the existing DAS
  reader trims names/indexes and cannot preserve typed nulls. Native JSON remains
  available. Mail CSV is not a lossless substitute for the native record store.

Not implemented or claimed
  Independent ROI/threshold windows, advanced spatial tools,
  blinding, mail-in/live DAS updates, app extension manifests, live follow,
  complete real-data build adapter and production bundle loader.
  Command-log execution replay is deliberately not exposed. Sessions restore
  validated state without rerunning historical commands or external effects.

Review limits / physical assumptions
  Store format: <record-id>.<payload-sha256>.json, one native envelope per file.
  Different payloads with the same ID cannot overwrite each other. Both survive
  and the materializer reports/quarantines the conflict. Equivalent JSON numeric
  serializations may produce multiple physical files but not duplicate edits.
  Python uses the shared atomic-file writer; browser acknowledges after close
  and verified readback. An empty browser-created placeholder is not committed
  and can be retried at its exact content address. Corrupt nonempty files are
  reported, never silently overwritten. Temporary files are ignored.
  No reader for the old directory-per-record prototype; choose a fresh store.
  Save batches are parent-first and stop at the first failed record in both browser
  and Python pilot; a failed parent cannot leave a newly published hidden child.
  Store reload indexes by ID before comparing content, retaining conflicting bodies
  without quadratic comparisons across unrelated records.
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
  Pilot/tests share browser.run_html: loopback CDP reads the LIVE result element,
  with an isolated per-launch profile and bounded shutdown. --dump-dom could freeze
  an empty result before async sidecars completed, so it is no longer used. No larger
  timeout or command retry, and no relaxed file/canvas security permissions.
  Pilot results include browser timing/exit diagnostics. Unreleased scratch locks
  warn explicitly, without masking a completed command or its original failure.
  Full scene geometry can be reused across selected cell sets. Loaded context and
  session selections still retain explicit IDs; source columns are columnar and not
  stored in snapshots. Materialization merges sparse changes at tips, not full data
  per revision. Full-study query costs, pin compaction and eviction need profiling.
  Base preparation caches full-resolution grayscale PNGs; render packaging builds
  power-of-two pixel-block pyramids and hash-verified data-URL tile scripts. Thus
  file:// canvases stay pixel-readable without a server. Tile cache: 96, geometry:
  8, verified text sidecars: 128 completed entries. Source-column array eviction is
  still deferred. Capture mosaics are bounded to 4096/16M pixels; batch PNG payloads
  are capped at 96 MiB. Larger-study profiling is not implied by a one-scene smoke.
  Tile reads use batches of at most six, preserving deterministic painting order.
  Channel composites are cached separately from overlays (16M pixels / 64 entries
  maximum); stats expose base_builds/base_hits/base_pixels. Exact unchanged panel
  definitions/revisions reuse their final canvases, and the host retains panel DOM.

See _planning/viewer_browser_save_review_v8.txt for saving evidence/physical test
instructions, and viewer_app_parity_v0.txt for the binding separate-app contract.
Current performance/save corrections: _planning/viewer_latency_update_v9.txt.

Transcripts and replay
----------------------
Every engine session can produce a transcript: its header (session ID, app, parent
session, dataset, bundle fingerprint, engine API, browser, baseline record IDs), one
compact entry per command (operation, args, dryRun, optional note, ok/error, retries,
created/loaded record IDs, result summary) and every record needed to re-execute it.
Record and column IDs derive from (session, command number, ordinal), so a replay
reproduces them exactly.
  Agents:  viewer.pilot ... --transcript T.json    (rewritten each call; covers the session)
           command entries may carry "note": "why this step" (<= 500 chars)
           viewer.pilot --replay T.json --bundle B --out R.json
             re-executes in an isolated engine; status CLEAN | MISMATCH |
             INCOMPATIBLE_INPUT | INCOMPLETE_BASELINE; exit 0 only when CLEAN.
             Capture hash differences are informational notes, not mismatches.
  Humans:  apps: "Export Transcript" (in memory until exported; not written otherwise).
           player.html in every bundle / watch.html in every managed session: a
           recording player (log, recorded images, notes, narration; play, step,
           scrub, keyboard, hide housekeeping). It never re-executes commands and
           never reports CLEAN; use viewer.pilot --replay for that.
           Narration: python -m viewer.narrate (see _usage_guides/viewer_recipes_v0.txt).
           app_pilot defaults to the same automatic session output; use --session-dir
           to append app screenshots, or pilot --image PNG --note CAPTION to attach
           an image from another tool. This records requests, not proof of inspection.
           Panels can carry a committed polygon outline
           (panel.polygon {points,color}); the ROI app records its closed polygon this way.
