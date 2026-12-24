"""Headless core pilot. No permission dialog, old viewer, or web server.

python -m viewer.pilot --bundle BUNDLE --request REQUEST.json --store STORE --out RESULT.json
    [--session SESSION.json] [--browser PATH] [--transcript T.json]
python -m viewer.pilot --replay T.json --bundle BUNDLE --out RESULT.json

Runs registered core commands, including selection/render/capture, with explicit
Python record publication. Mail export is the separate viewer.mail adapter.
"""
from __future__ import annotations

import argparse
import base64
import json
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from uuid import uuid4

from support.filesystem_utils import atomic_write_json
from .browser import run_html
from .contracts import text, validate_context
from .columns import bases, validate_columns
from .records import load_store, materialize, write_record
from . import sessions as evidence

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


def _execute_session(request, store, *, bundle=None, session_path=None, browser=None, strict=False,capture_dir=None,transcript_path=None,freeze_store=False,local_capture_dir=None):
    started=checkpoint=time.perf_counter();timings={}
    def mark(name):
        nonlocal checkpoint
        now=time.perf_counter();timings[name]=round(now-checkpoint,6);checkpoint=now
    required = {"contract", "version", "commands"}
    if not isinstance(request, dict) or set(request) != required or request["contract"] != "dasv.pilot" or type(request["version"]) is not int or request["version"] != 1:
        raise ValueError("invalid pilot request contract")
    index,index_path = load_bundle(bundle)
    context=index["context"]
    columns=index.get("columns",[])
    base_refs=bases(columns)
    mark('bundle_seconds')
    if not isinstance(request["commands"], list):
        raise ValueError("pilot commands must be an array")
    for command in request["commands"]:
        if not isinstance(command, dict) or not {"name", "args", "operation"} <= set(command) <= {"name", "args", "operation", "dryRun", "note"}:
            raise ValueError("invalid command request fields")
        text(command["operation"], "command operation", opaque=True)
        if "dryRun" in command and type(command["dryRun"]) is not bool:
            raise ValueError("dryRun must be boolean")
        if "note" in command and (not isinstance(command["note"], str) or len(command["note"]) > 500):
            raise ValueError("note must be text up to 500 characters")
        if command['name']=='evidence.image' and not command.get('dryRun'):
            if not isinstance(command['args'],dict):raise ValueError('image arguments must be an object')
            digest=command['args'].get('sha256','')
            if not isinstance(digest,str) or len(digest)!=64 or any(c not in '0123456789abcdef' for c in digest):raise ValueError('invalid image hash')
            if capture_dir is None or evidence.image_bytes((Path(capture_dir)/(digest+'.png')).read_bytes())!=digest:
                raise ValueError('image evidence requires matching pixels in capture_dir')
    if capture_dir is None and any((c["name"]=='view.capture' or (c['name'] in ('review.next','review.previous') and c.get('args',{}).get('capture',True))) and not c.get('dryRun') for c in request["commands"]):
        raise ValueError("view.capture requires capture_dir")
    mark('validation_seconds')
    disk = load_store(store, context)
    mark('store_read_seconds')
    diagnostics = list(disk["errors"])
    current = disk["records"]
    snapshot = None
    if session_path and Path(session_path).exists():
        snapshot = json.loads(Path(session_path).read_text(encoding="utf-8"))
        if (not isinstance(snapshot, dict) or not isinstance(snapshot.get("committed"), list)
                or not isinstance(snapshot.get("pending"), list)):
            raise ValueError("invalid saved session")
        if freeze_store:
            ordered=lambda records:sorted(records,key=lambda r:r['id'])
            if ordered(current)!=ordered(snapshot['committed']):
                raise ValueError('Native store changed outside this session; start a fresh session. Existing pending edits are retained in session.json.')
        disk_ids = {r["id"] for r in current}
        missing = [r for r in snapshot["committed"] if not isinstance(r, dict) or r.get("id") not in disk_ids]
        if missing:
            diagnostics.append({"reason": "previously committed records missing from store; retained as pending for explicit save",
                                "records": [r.get("id") if isinstance(r, dict) else None for r in missing]})
            snapshot["pending"].extend(missing)
        snapshot["committed"] = current
        current = snapshot["committed"] + snapshot["pending"]
    mark('restore_seconds')
    materialize(current, context, strict=strict,bases=base_refs)
    if strict and diagnostics:
        raise ValueError("store errors: " + str(diagnostics))
    # Do not deduplicate conflicting IDs before the browser can quarantine them.
    mark('materialize_seconds')
    result = browser_request({**request, "context": context, "records": current,
                              "snapshot": snapshot, "errors": diagnostics,"columns":columns,
                              "scenes":index["scenes"],
                              "column_root":index_path.as_uri()}, browser=browser)
    mark('browser_seconds')
    timings.update(result.pop('runtime_timings',{}));result['timings']=timings
    if "snapshot" not in result:
        timings['execute_seconds']=round(time.perf_counter()-started,6)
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
    mark('publication_seconds')
    result["read"]["pending"] = len(state["pending"])
    result["read"]["history"] = state["history"][-100:]
    result["receipts"] = receipts
    result["store_pending"] = disk["pending"]
    result["saved_state"] = materialize(state["committed"] + state["pending"], context,bases=base_refs)
    result["errors"] = diagnostics + result["saved_state"]["errors"]
    result["error_count"] = len(result["errors"])
    result["degraded"] = bool(result["errors"])
    mark('projection_seconds')
    captures={};capture_pixels={}
    local_captures={}
    for key,data in result.get("captures",{}).items():
        try:
            text(key,"capture",opaque=True)
            if not isinstance(data,str) or not data.startswith('data:image/png;base64,'):
                raise ValueError("invalid capture PNG envelope")
            raw=base64.b64decode(data.split(',',1)[1],validate=True)
            target=evidence.save_image(raw,capture_dir)
            captures[key]=str(target)
            if local_capture_dir is not None:capture_pixels[key]=raw
            for entry in state['history']:
                if entry.get('result',{}).get('capture')==key:
                    entry['result']['path']=str(target)
        except (ValueError,OSError) as exc:
            result['ok']=False
            result['errors'].append({'capture':key,'error':str(exc)})
            for entry in state['history']+result['commands']:
                if entry.get('result',{}).get('capture')==key:
                    entry.update(ok=False,error='Capture delivery failed: '+str(exc))
    mark('capture_seconds')
    if local_capture_dir is not None:
        for key,raw in capture_pixels.items():
            try:
                local_captures[key]=str(evidence.save_image(raw,local_capture_dir))
            except (ValueError,OSError) as exc:
                result['ok']=False;result['errors'].append({'local_capture':key,'error':str(exc)})
        result['local_captures']=local_captures
    mark('local_capture_seconds')
    result["captures"]=captures
    transcript=result.pop("transcript",None)
    # Evidence export must not strand edits/receipts that the engine already produced.
    if session_path:atomic_write_json(session_path,state)
    mark('snapshot_seconds')
    if transcript_path and transcript is not None:
        try:
            write_transcript(transcript_path,transcript,state,disk["records"],capture_dir=capture_dir)
            result["transcript"]=str(Path(transcript_path).resolve())
        except (ValueError,OSError) as exc:
            result['ok']=False;result['errors'].append({'transcript':str(transcript_path),'error':str(exc)})
    mark('transcript_seconds')
    timings['execute_seconds']=round(time.perf_counter()-started,6)
    result['error_count']=len(result['errors']);result['degraded']=bool(result['errors'])
    return result


def write_transcript(path,transcript,state,disk_records,*,capture_dir=None):
    """Complete the browser's transcript with outcomes only Python knows, then publish it.

    The browser reports a save as publication_requested; the receipt written here is
    the real outcome. Capture identity is the content-addressed file name.
    """
    by_n={entry["n"]:entry for entry in state["history"]}
    for entry in transcript["entries"]:
        final=by_n.get(entry["n"])
        if final is None:continue
        outcome=final.get("result") or {}
        if entry["name"]=="store.save":
            entry["ok"]=final["ok"]
            if final["ok"]:entry["summary"]={"status":outcome.get("status"),"ids":len(outcome.get("ids",[]))}
            else:entry["summary"]=None;entry["error"]=final.get("error") or "save did not complete: "+str(outcome.get("status"))
        if entry["name"] in ('view.capture','review.next','review.previous'):
            if not final['ok']:entry.update(ok=False,summary=None,error=final.get('error','Capture delivery failed'))
            elif entry.get("summary") and isinstance(outcome.get("path"),str):
                entry["summary"]["sha256"]=Path(outcome["path"].replace('\\','/')).stem
    known={record["id"]:record for record in disk_records}
    for record in state["committed"]+state["pending"]:known.setdefault(record["id"],record)
    still=[]
    for record_id in transcript["missing"]:
        if record_id in known:transcript["records"][record_id]=known[record_id]
        else:still.append(record_id)
    transcript["missing"]=still
    if capture_dir is not None:evidence.transcript_images(transcript,path,capture_dir)
    atomic_write_json(path,transcript)


def replay(transcript_path, *, bundle, browser=None, timeout=300):
    """Re-execute a transcript in an isolated browser engine and report per-command differences."""
    index,index_path=load_bundle(bundle)
    transcript=json.loads(Path(transcript_path).read_text(encoding="utf-8-sig"))
    request={"contract":"dasv.pilot","version":1,"commands":[],"replay":transcript,"context":index["context"],
             "columns":index.get("columns",[]),"scenes":index["scenes"],"column_root":index_path.as_uri()}
    return browser_request(request,browser=browser,timeout=timeout)


def execute(request, store, *, bundle=None, session_path=None, browser=None, strict=False,capture_dir=None,transcript_path=None,local_capture_dir=None):
    """One owner per mutable pilot snapshot; shared records remain lock-free.

    Refuse a competing process rather than overwrite its unsaved session state.
    Crash-left reservations require explicit recovery, never automatic stealing.
    """
    if session_path is None:
        return _execute_session(request, store, bundle=bundle, browser=browser, strict=strict,capture_dir=capture_dir,transcript_path=transcript_path,local_capture_dir=local_capture_dir)
    path = Path(session_path).resolve()
    with evidence.reservation(path):
        return _execute_session(request, store, bundle=bundle, session_path=path, browser=browser, strict=strict,capture_dir=capture_dir,transcript_path=transcript_path,local_capture_dir=local_capture_dir)


def main(argv=None,*,report=None):
    started=time.perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request")
    parser.add_argument('--image',help='Attach a PNG to the session timeline (no scientific edit)')
    parser.add_argument('--note',help='Caption/source for --image')
    parser.add_argument("--replay", help="Re-execute this transcript in a sandbox and diff it (no store needed or written)")
    parser.add_argument("--transcript", help="Write this session's transcript here (rewritten each call; it covers the whole session)")
    parser.add_argument("--bundle")
    parser.add_argument("--store")
    parser.add_argument('--project')
    parser.add_argument("--out")
    parser.add_argument("--session")
    parser.add_argument('--session-dir',help='Continue an explicit folder/name under PROJECT/viewer_sessions; never chooses the latest session')
    parser.add_argument('--label',help='Label for a fresh automatic project session')
    parser.add_argument("--browser")
    parser.add_argument("--capture-dir")
    parser.add_argument('--local-capture-dir',help='Disposable local PNG copies; defaults to the system temp cache for --review-agent. Canonical evidence stays in the session.')
    parser.add_argument("--strict", action="store_true", help="Fail on any store/lineage error instead of operating on healthy columns")
    parser.add_argument('--summary', action='store_true', help='Print command results, not state/arguments. Full evidence is still written to --out.')
    parser.add_argument('--review-agent',action='store_true',help='Print only source-blind review observations/receipts and capture paths; private evidence stays in the session')
    args = parser.parse_args(argv)
    result=None;folder=None;meta=None;written=False;image_path=None
    try:
        if sum(bool(v) for v in (args.request,args.replay,args.image))!=1:raise ValueError('provide exactly one of --request, --replay or --image')
        if args.note and not args.image:raise ValueError('--note requires --image')
        local_capture_dir=None
        if args.local_capture_dir or args.review_agent:
            local_capture_dir=Path(args.local_capture_dir or Path(tempfile.gettempdir())/'dasv_review_captures').resolve()
            if local_capture_dir.drive.startswith('\\\\'):raise ValueError('choose a local capture cache, not a network share')
            local_capture_dir.mkdir(parents=True,exist_ok=True)
        manual=any((args.out,args.store,args.session,args.transcript,args.capture_dir))
        managed=bool(args.project and (args.request or args.image) and (args.session_dir or not manual))
        if args.session_dir and (not managed or manual):raise ValueError('--session-dir requires --project with --request/--image and cannot mix with explicit output/store/session paths')
        if args.label and (not managed or args.session_dir):raise ValueError('--label labels a fresh automatic project session')
        pinned=None;replay_folder=None;replay_meta=None
        if args.session_dir:
            from support.project_config import select_project_path
            project=select_project_path(args.project,'DAS project',must_exist=True,kind='directory')
            folder,meta=evidence.locate(project,args.session_dir);pinned=(folder/meta['viewer']).resolve()
        elif args.replay and args.project:
            from support.project_config import select_project_path
            project=select_project_path(args.project,'DAS project',must_exist=True,kind='directory')
            transcript=select_project_path(args.replay,'transcript',must_exist=True,kind='file')
            if transcript.name=='transcript.json' and transcript.parent.parent==project/'viewer_sessions':
                replay_folder,replay_meta=evidence.locate(project,transcript.parent)
                pinned=(replay_folder/replay_meta['viewer']).resolve()
        if args.project:
            from .project import project_locations
            configured=project_locations(args.project,bundle=args.bundle or pinned)
            args.bundle=args.bundle or str(configured['bundle']);args.store=args.store or str(configured['store'])
            index,_=load_bundle(args.bundle)
            if index['context']['dataset']!=configured['dataset']:raise ValueError('bundle differs from configured DAS dataset')
        if args.replay:
            if not args.bundle:raise ValueError('replay needs --bundle or --project')
            if not args.out:
                if replay_folder is None:raise ValueError('external replay requires --out; automatic evidence paths require a managed project transcript')
                from datetime import datetime,timezone
                args.out=replay_folder/'results'/('replay_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'.json')
                with evidence.reservation(replay_folder/'session.json'):
                    result=replay(args.replay,bundle=args.bundle,browser=args.browser)
                    evidence.checked_replay(replay_folder,replay_meta,result,args.out);written=True
                folder=replay_folder
            else:result=replay(args.replay,bundle=args.bundle,browser=args.browser)
        else:
            if not args.bundle or not args.store:raise ValueError('provide --project or explicit --bundle and --store')
            raw=Path(args.image).read_bytes() if args.image else None
            request={'contract':'dasv.pilot','version':1,'commands':[{'name':'evidence.image','operation':'image_'+uuid4().hex,
                'args':{'sha256':evidence.image_bytes(raw),'label':args.note or Path(args.image).name}}]} if args.image else json.loads(Path(args.request).read_text(encoding='utf-8-sig'))
            if args.review_agent and (not isinstance(request,dict) or not isinstance(request.get('commands'),list) or any(not isinstance(c,dict) or c.get('name') not in ('review.next','review.preview','review.submit','review.previous','store.save') for c in request['commands'])):
                raise ValueError('Review workers may only request review observations/decisions and store.save')
            if managed:
                folder,meta=evidence.prepare(configured['root'],configured['bundle'],configured['store'],index,
                    directory=args.session_dir,label=args.label or Path(args.request or args.image).stem)
                with evidence.reservation(folder/'session.json'):
                    args.out=evidence.begin(folder,meta,request)
                    try:
                        if raw is not None:image_path=evidence.save_image(raw,folder/'captures')
                        result=_execute_session(request,args.store,bundle=args.bundle,session_path=folder/'session.json',browser=args.browser,
                            strict=args.strict,capture_dir=folder/'captures',transcript_path=folder/'transcript.json',freeze_store=True,local_capture_dir=local_capture_dir)
                    except (ValueError,OSError,RuntimeError,subprocess.TimeoutExpired) as exc:result={'ok':False,'error':str(exc)}
                    except KeyboardInterrupt:
                        result={'ok':False,'error':'Interrupted; inspect session evidence before continuing'}
                        evidence.finish(folder,meta,result,args.out)
                        raise
                    evidence.finish(folder,meta,result,args.out);written=True
            else:
                if not args.out:raise ValueError('explicit/scratch runs require --out')
                args.capture_dir=args.capture_dir or str(Path(args.out).resolve().parent/'captures')
                if raw is not None:image_path=evidence.save_image(raw,args.capture_dir)
                result = execute(request,args.store,bundle=args.bundle,session_path=args.session,browser=args.browser,strict=args.strict,
                    capture_dir=args.capture_dir or str(Path(args.out).resolve().parent/'captures'),transcript_path=args.transcript,local_capture_dir=local_capture_dir)
    except (ValueError, OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
        if result is None:result={'ok':False,'error':str(exc)}
        else:result.update(ok=False,evidence_error=str(exc))
    if args.out and not written:atomic_write_json(args.out, result)
    summary={"ok": result["ok"]}
    timings={**result.get('timings',{}),'wall_seconds':round(time.perf_counter()-started,6)}
    summary['timings']=timings
    if args.out:summary['out']=str(Path(args.out).resolve())
    if image_path:summary['image']=str(image_path)
    if folder:summary.update(session_dir=str(folder),watch=str(folder/'watch.html'),transcript=str(folder/'transcript.json'),notes_file=str(folder/'notes.md'))
    if 'error' in result:summary['error']=result['error']
    if 'evidence_error' in result:summary['evidence_error']=result['evidence_error']
    if args.replay and "status" in result:
        summary.update(status=result["status"],problems=result.get("problems",[]),missing_baseline=result.get("missing_baseline",[]),
                       mismatches=[{"n":e["n"],"name":e["name"],"mismatches":e["mismatches"]} for e in result.get("entries",[]) if e["mismatches"]],
                       notes=[{"n":e["n"],"notes":e["notes"]} for e in result.get("entries",[]) if e["notes"]])
    if args.summary:
        summary.update(commands=[{k:c[k] for k in ('name','operation','ok','result','error','duplicate') if k in c} for c in result.get('commands',[])],
                       errors=result.get('errors',[]),captures=result.get('captures',{}))
        if 'error' in result:summary['error']=result['error']
    if args.review_agent:
        allowed=('review.next','review.preview','review.submit','review.previous')
        capture_ops={c['operation'] for c in result.get('commands',[]) if c['name'] in ('review.next','review.previous')}
        summary={'ok':result['ok'],'commands':[],
                 'captures':{op:path for op,path in result.get('local_captures',{}).items() if op in capture_ops},'timings':timings}
        for command in result.get('commands',[]):
            if command['name'] in allowed:
                public={k:command[k] for k in ('name','ok','result') if k in command}
                if command['name'] in ('review.next','review.previous') and isinstance(public.get('result'),dict):
                    public['result']={k:v for k,v in public['result'].items() if k!='path'}
                summary['commands'].append(public)
            if command['name']!='store.save':continue
            outcome=command.get('result') or {};receipts=outcome.get('receipts',[])
            summary['commands'].append({'name':'store.save','ok':command['ok'],'result':{
                'status':outcome.get('status','failed') if not command.get('dryRun') else 'validated_only',
                'requested':len(outcome.get('ids',[])),
                'written':sum(r.get('status') in ('written','already_written') for r in receipts),
                'failed':sum(r.get('status')=='failed' for r in receipts)}})
        if not result['ok']:summary['error']='Review request refused; ask the operator to inspect private session evidence.'
    if report is None:print(json.dumps(summary))
    else:report(summary)
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
