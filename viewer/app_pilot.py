"""Open a real viewer application headlessly and capture its human-facing pixels."""
import argparse
import json
from pathlib import Path
import tempfile

from support.filesystem_utils import atomic_write_json
from .project import project_locations
from .browser import run_html


def capture_app(project,app,*,scene=None,launch=None,out,browser=None,bundle=None):
    if app not in ('main','roi','threshold','cell_review'):raise ValueError('unknown application')
    locations=project_locations(project,bundle=bundle);bundle=locations['bundle'];index=json.loads((bundle/'index.json').read_text(encoding='utf-8'))
    if index['context']['dataset']!=locations['dataset']:raise ValueError('configured viewer dataset differs')
    if scene is not None and scene not in index['context']['scenes']:raise ValueError('unknown exact slide_scene')
    data={**(launch or {}),'scene':scene,'dataset':locations['dataset']}
    output=Path(out);output.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='dasv_app_') as tmp:
        path=Path(tmp)/'index.html';shell=(bundle/('index.html' if app=='main' else app+'.html')).read_text(encoding='utf-8')
        payload=json.dumps(json.dumps(data,ensure_ascii=False),ensure_ascii=False).replace('</','<\\/')
        shell=shell.replace('<title>', '<base href="'+bundle.as_uri()+'/"/><script>window.DASV_LAUNCH=JSON.parse('+payload+');</script><title>',1)
        path.write_text(shell,encoding='utf-8');diagnostics={}
        result=run_html(path,'DASV_APP_READY',browser=browser,timeout=90,diagnostics=diagnostics,capture_path=output/(app+'.png'))
    result['browser']=diagnostics;atomic_write_json(output/(app+'.json'),result);return result


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--project',required=True);parser.add_argument('--app',choices=['main','roi','threshold','cell_review'],required=True)
    parser.add_argument('--scene');parser.add_argument('--out',help='Explicit scratch capture directory (no automatic session)');parser.add_argument('--browser')
    parser.add_argument('--session-dir',help='Append capture to this project viewer session');parser.add_argument('--label');args=parser.parse_args(argv)
    if args.out and (args.session_dir or args.label):parser.error('scratch --out cannot mix with --session-dir/--label')
    if args.session_dir and args.label:parser.error('--label is only for a fresh session')
    if args.out:
        result=capture_app(args.project,args.app,scene=args.scene,out=args.out,browser=args.browser)
        print(json.dumps({'ok':result['ok'],'out':args.out}));return 0 if result['ok'] else 1
    from . import pilot,sessions
    from support.project_config import select_project_path
    bundle=None
    if args.session_dir:
        root=select_project_path(args.project,'DAS project',must_exist=True,kind='directory')
        folder,meta=sessions.locate(root,args.session_dir);bundle=(folder/meta['viewer']).resolve()
    with tempfile.TemporaryDirectory(prefix='dasv_app_capture_') as tmp:
        result=capture_app(args.project,args.app,scene=args.scene,out=tmp,browser=args.browser,bundle=bundle)
        caption=args.app+' app | scene: '+(args.scene or 'default')+(' | APP FAILED' if not result['ok'] else '')
        argv=['--project',args.project,'--image',str(Path(tmp)/(args.app+'.png')),'--note',caption]
        for flag,value in (('--session-dir',args.session_dir),('--label',args.label),('--browser',args.browser)):
            if value:argv.extend([flag,value])
        summary={};status=pilot.main(argv,report=summary.update)
        if summary.get('out'):
            out=Path(summary['out']);receipt=out.with_name(out.stem+'_'+args.app+'.json');atomic_write_json(receipt,result)
            summary['application_result']=str(receipt)
        summary['ok']=summary['ok'] and result['ok'];print(json.dumps(summary))
        return status or int(not result['ok'])


if __name__=='__main__':raise SystemExit(main())
