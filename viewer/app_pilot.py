"""Open a real viewer application headlessly and capture its human-facing pixels."""
import argparse
import json
from pathlib import Path
import tempfile

from support.filesystem_utils import atomic_write_json
from .project import project_locations
from .browser import run_html


def capture_app(project,app,*,scene=None,launch=None,out,browser=None):
    if app not in ('main','roi','threshold'):raise ValueError('unknown application')
    locations=project_locations(project);bundle=locations['bundle'];index=json.loads((bundle/'index.json').read_text(encoding='utf-8'))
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
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--project',required=True);parser.add_argument('--app',choices=['main','roi','threshold'],required=True)
    parser.add_argument('--scene');parser.add_argument('--out',required=True);parser.add_argument('--browser');args=parser.parse_args(argv)
    result=capture_app(args.project,args.app,scene=args.scene,out=args.out,browser=args.browser)
    print(json.dumps({'ok':result['ok'],'out':args.out}));return 0 if result['ok'] else 1


if __name__=='__main__':raise SystemExit(main())
