Legacy viewer archive - 2026-12-15
=================================
The old viewer backup directory was moved here from visualization/old viewer/.
These files are historical reference, not runnable modules or dependencies of the
new engine. Contents were not changed during the move.

The replacement starts fresh under viewer/. It does not import, wrap or provide
compatibility with these files or the active old viewer.

The currently callable legacy files remain frozen at their existing paths until
cutover because IFA and other unrelated DAS code currently import them:
  visualization/call_visu_html_7.py
  visualization/visu_html_functions7.py
  visualization/roi_mailbox_helper.py
  visualization/refresh_viewer_overlays.py
They will be removed at cutover, not adapted into the new engine. Their exact
pre-rework contents are also preserved by Git commit dade2cb. No extra copied
implementation or import shim was added just to archive them.

Current implementation plan: _planning/CODEX_final_plan_v1.txt (repository root).
Superseded recent design files: _planning/_archive/viewer_engine_20261215/.
