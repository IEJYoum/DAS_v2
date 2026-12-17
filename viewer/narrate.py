"""Narrate a recorded viewer session, or regenerate its presentation.

    python -m viewer.narrate --project PROJECT --session-dir NAME --file NARRATION.json
    python -m viewer.narrate --project PROJECT --session-dir NAME --refresh
    python -m viewer.narrate --project PROJECT --all --refresh

Narration is written afterwards for people watching: chapters, notes, findings and
decisions anchored to exact recorded steps (n + operation). It lives in narration.json
beside transcript.json and never changes the transcript, session.json, run.json, records,
captures or the project's data. --refresh rewrites only watch.html and notes.md with the
current player, e.g. after a player upgrade.
"""
import argparse
import json
from pathlib import Path
import sys

from support.filesystem_utils import atomic_write_json
from support.project_config import select_project_path
from . import sessions


def narrate(project,session_dir,narration):
    folder,meta=sessions.locate(project,session_dir)
    with sessions.reservation(folder/'session.json'):
        transcript=json.loads((folder/'transcript.json').read_text(encoding='utf-8'))
        sessions.validate_narration(narration,transcript)
        atomic_write_json(folder/'narration.json',narration)
        sessions.present(folder,meta)
    return {'session':folder.name,'items':len(narration['items']),'watch':str(folder/'watch.html')}


def refresh(project,session_dir=None):
    root=Path(project)/'viewer_sessions'
    names=[session_dir] if session_dir else sorted(p.name for p in root.iterdir() if (p/'run.json').is_file())
    done=[]
    for name in names:
        folder,meta=sessions.locate(project,name)
        with sessions.reservation(folder/'session.json'):sessions.present(folder,meta)
        done.append(folder.name)
    return {'refreshed':done}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--project',required=True);parser.add_argument('--session-dir')
    parser.add_argument('--file',help='narration JSON to validate and install');parser.add_argument('--refresh',action='store_true',help='regenerate watch.html/notes.md only')
    parser.add_argument('--all',action='store_true',help='with --refresh: every session in the project')
    args=parser.parse_args(argv)
    try:
        project=select_project_path(args.project,'DAS project folder',must_exist=True,kind='directory')
        if bool(args.file)==bool(args.refresh):raise ValueError('use exactly one of --file or --refresh')
        if args.file:
            if not args.session_dir or args.all:raise ValueError('--file needs one --session-dir')
            result=narrate(project,args.session_dir,json.loads(Path(args.file).read_text(encoding='utf-8-sig')))
        else:
            if bool(args.session_dir)==bool(args.all):raise ValueError('--refresh needs --session-dir or --all')
            result=refresh(project,args.session_dir)
        print(json.dumps({'ok':True,**result}));return 0
    except (ValueError,OSError,KeyError,json.JSONDecodeError) as exc:
        print(json.dumps({'ok':False,'error':str(exc)}));return 1


if __name__=='__main__':sys.exit(main())
