"""Headless core pilot. No permission dialog, old viewer, or web server.

python -m viewer.pilot --bundle BUNDLE --request REQUEST.json --store STORE --out RESULT.json
    [--session SESSION.json] [--browser PATH]

Runs registered core commands, including selection/render/capture, with explicit
Python record publication. Mail export is the separate viewer.mail adapter.
"""
from __future__ import annotations

import argparse
import base64
import io
import hashlib
import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from PIL import Image

from support.filesystem_utils import atomic_write_json, atomic_write_with_retry
from .browser import run_html
from .contracts import text, validate_context
from .columns import bases, validate_columns
from .records import load_store, materialize, write_record

ROOT = Path(__file__).resolve().parent


def browser_request(request, *, browser=None, timeout=60):
    with tempfile.TemporaryDirectory(prefix="dasv_pilot_") as temporary:
        root = Path(temporary)
        shutil.copytree(ROOT / "engine", root / "engine", ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copyfile(ROOT / "apps/core_review.html", root / "index.html")
        shutil.copyfile(ROOT / "apps/core_review.js", root / "core_review.js")
        payload = json.dumps(request, ensure_ascii=False, allow_nan=False)
        script = "window.DASV_REQUEST = JSON.parse(" + json.dumps(payload, ensure_ascii=False).replace("</", "<\\/") + ");\n"
        (root / "request.js").write_text(script, encoding="utf-8")
        diagnostics = {}
        result = run_html(root / "index.html", "DASV_RESULT", browser=browser, timeout=timeout, diagnostics=diagnostics)
        result["browser"] = diagnostics
        return result


def load_bundle(bundle):
    """Bundle owns identity/scope; a command request never copies its cell index."""
    if bundle is None:
        raise ValueError("pilot requires an explicit bundle")
    path = Path(bundle)
    path = (path / "index.json" if path.is_dir() else path).resolve()
    index = json.loads(path.read_text(encoding="utf-8"))
    required={"contract", "version", "context", "scenes", "capabilities"}
    if (not isinstance(index, dict) or not required <= set(index) <= required | {"columns","project","figures"}
            or index["contract"] != "dasv.bundle" or type(index["version"]) is not int or index["version"] != 1):
        raise ValueError("invalid bundle index contract")
    context = validate_context(index["context"])
    if not isinstance(index["scenes"], dict) or set(index["scenes"]) != set(context["scenes"]):
        raise ValueError("bundle scene index differs from context")
    validate_columns(index.get("columns",[]),context)
    return index,path


def _execute_session(request, store, *, bundle=None, session_path=None, browser=None, strict=False,capture_dir=None):
    required = {"contract", "version", "commands"}
    if not isinstance(request, dict) or set(request) != required or request["contract"] != "dasv.pilot" or type(request["version"]) is not int or request["version"] != 1:
        raise ValueError("invalid pilot request contract")
    index,index_path = load_bundle(bundle)
    context=index["context"]
    columns=index.get("columns",[])
    base_refs=bases(columns)
    if not isinstance(request["commands"], list):
        raise ValueError("pilot commands must be an array")
    for command in request["commands"]:
        if not isinstance(command, dict) or not {"name", "args", "operation"} <= set(command) <= {"name", "args", "operation", "dryRun"}:
            raise ValueError("invalid command request fields")
        text(command["operation"], "command operation", opaque=True)
        if "dryRun" in command and type(command["dryRun"]) is not bool:
            raise ValueError("dryRun must be boolean")
    if capture_dir is None and any(c["name"]=='view.capture' and not c.get('dryRun') for c in request["commands"]):
        raise ValueError("view.capture requires capture_dir")
    disk = load_store(store, context)
    diagnostics = list(disk["errors"])
    current = disk["records"]
    snapshot = None
    if session_path and Path(session_path).exists():
        snapshot = json.loads(Path(session_path).read_text(encoding="utf-8"))
        if (not isinstance(snapshot, dict) or not isinstance(snapshot.get("committed"), list)
                or not isinstance(snapshot.get("pending"), list)):
            raise ValueError("invalid saved session")
        disk_ids = {r["id"] for r in current}
        missing = [r for r in snapshot["committed"] if not isinstance(r, dict) or r.get("id") not in disk_ids]
        if missing:
            diagnostics.append({"reason": "previously committed records missing from store; retained as pending for explicit save",
                                "records": [r.get("id") if isinstance(r, dict) else None for r in missing]})
            snapshot["pending"].extend(missing)
        snapshot["committed"] = current
        current = snapshot["committed"] + snapshot["pending"]
    materialize(current, context, strict=strict,bases=base_refs)
    if strict and diagnostics:
        raise ValueError("store errors: " + str(diagnostics))
    # Do not deduplicate conflicting IDs before the browser can quarantine them.
    result = browser_request({**request, "context": context, "records": current,
                              "snapshot": snapshot, "errors": diagnostics,"columns":columns,
                              "scenes":index["scenes"],
                              "column_root":index_path.as_uri()}, browser=browser)
    if "snapshot" not in result:
        return result
    receipts, written = [], {}
    for publication in result["publications"]:
        for position,record in enumerate(publication):
            try:
                receipt = write_record(store, record, context)
                written[record["id"]] = record
            except (ValueError, OSError) as exc:
                receipt = {"status": "failed", "id": record["id"], "error": str(exc)}
                result["ok"] = False
            receipts.append(receipt)
            if receipt['status']=='failed':
                receipts.extend({'status':'failed','id':r['id'],'error':'not attempted: earlier record in save batch failed'} for r in publication[position+1:])
                break
    state = result["snapshot"]
    state["committed"].extend(written.values())
    state["pending"] = [r for r in state["pending"] if r["id"] not in written]
    # Keep exact per-command delivery outcomes for retries, not just a window-local signature.
    for entry in state["history"]:
        outcome = entry.get("result", {})
        if entry["name"] == "store.save" and outcome.get("status") == "publication_requested":
            previous = {r["id"]: r for r in outcome.get("receipts", [])}
            previous.update({r["id"]: r for r in receipts if r["id"] in outcome["ids"]})
            matching = list(previous.values())
            if matching:
                outcome["receipts"] = matching
                outcome["status"] = "written" if len(matching) == len(outcome["ids"]) and all(r["status"] != "failed" for r in matching) else "partial_failure"
                if outcome["status"] == "partial_failure":
                    entry["ok"] = False
    for entry in result["commands"]:
        updated = next((e for e in state["history"] if e["n"] == entry["n"]), None)
        if updated is not None:
            entry.update(updated)
    result["read"]["pending"] = len(state["pending"])
    result["read"]["history"] = state["history"][-100:]
    result["receipts"] = receipts
    result["store_pending"] = disk["pending"]
    result["saved_state"] = materialize(state["committed"] + state["pending"], context,bases=base_refs)
    result["errors"] = diagnostics + result["saved_state"]["errors"]
    result["error_count"] = len(result["errors"])
    result["degraded"] = bool(result["errors"])
    captures={}
    for key,data in result.get("captures",{}).items():
        try:
            text(key,"capture",opaque=True)
            if not isinstance(data,str) or not data.startswith('data:image/png;base64,'):
                raise ValueError("invalid capture PNG envelope")
            raw=base64.b64decode(data.split(',',1)[1],validate=True)
            with Image.open(io.BytesIO(raw)) as image:
                if image.format!='PNG' or max(image.size)>4096 or image.width*image.height>16777216:
                    raise ValueError("invalid/oversized capture")
                image.verify()
            target=Path(capture_dir).resolve()/(hashlib.sha256(raw).hexdigest()+".png")
            if target.exists() and target.read_bytes()!=raw:
                raise ValueError('immutable capture artifact has different contents: '+str(target))
            if not target.exists():atomic_write_with_retry(target,lambda p:Path(p).write_bytes(raw),retry_seconds=1,max_minutes=1,require_nonempty=True)
            captures[key]=str(target)
            for entry in state['history']:
                if entry.get('result',{}).get('capture')==key:
                    entry['result']['path']=str(target)
        except (ValueError,OSError) as exc:
            result['ok']=False
            result['errors'].append({'capture':key,'error':str(exc)})
    result["captures"]=captures
    result['error_count']=len(result['errors']);result['degraded']=bool(result['errors'])
    if session_path:
        atomic_write_json(session_path, state)
    return result


def execute(request, store, *, bundle=None, session_path=None, browser=None, strict=False,capture_dir=None):
    """One owner per mutable pilot snapshot; shared records remain lock-free.

    Refuse a competing process rather than overwrite its unsaved session state.
    Crash-left reservations require explicit recovery, never automatic stealing.
    """
    if session_path is None:
        return _execute_session(request, store, bundle=bundle, browser=browser, strict=strict,capture_dir=capture_dir)
    path = Path(session_path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    reservation = path.with_name(path.name + ".busy")
    try:
        reservation.mkdir()
    except FileExistsError:
        raise ValueError("pilot session is busy or needs explicit recovery: " + str(path))
    try:
        return _execute_session(request, store, bundle=bundle, session_path=path, browser=browser, strict=strict,capture_dir=capture_dir)
    finally:
        reservation.rmdir()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", required=True)
    parser.add_argument("--bundle")
    parser.add_argument("--store")
    parser.add_argument('--project')
    parser.add_argument("--out", required=True)
    parser.add_argument("--session")
    parser.add_argument("--browser")
    parser.add_argument("--capture-dir")
    parser.add_argument("--strict", action="store_true", help="Fail on any store/lineage error instead of operating on healthy columns")
    parser.add_argument('--summary', action='store_true', help='Print command results, not state/arguments. Full evidence is still written to --out.')
    args = parser.parse_args(argv)
    try:
        if args.project:
            from .project import project_locations
            configured=project_locations(args.project,bundle=args.bundle)
            args.bundle=args.bundle or str(configured['bundle']);args.store=args.store or str(configured['store'])
            index,_=load_bundle(args.bundle)
            if index['context']['dataset']!=configured['dataset']:raise ValueError('bundle differs from configured DAS dataset')
        if not args.bundle or not args.store:raise ValueError('provide --project or explicit --bundle and --store')
        result = execute(json.loads(Path(args.request).read_text(encoding="utf-8-sig")),
                         args.store, bundle=args.bundle, session_path=args.session, browser=args.browser, strict=args.strict,
                         capture_dir=args.capture_dir or str(Path(args.out).resolve().parent/'captures'))
    except (ValueError, OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
        result = {"ok": False, "error": str(exc)}
    atomic_write_json(args.out, result)
    summary={"ok": result["ok"], "out": str(Path(args.out).resolve())}
    if args.summary:
        summary.update(commands=[{k:c[k] for k in ('name','operation','ok','result','error','duplicate') if k in c} for c in result.get('commands',[])],
                       errors=result.get('errors',[]),captures=result.get('captures',{}))
        if 'error' in result:summary['error']=result['error']
    print(json.dumps(summary))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
