"""Project-owned pilot evidence; annotation/data publication stays with its owners."""
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import html
import io
import base64
import json
import os
from pathlib import Path
import re
import shutil
from urllib.parse import quote
from PIL import Image

from support.filesystem_utils import atomic_write_json, atomic_write_with_retry, retry_io
from .columns import write_lf

SOURCE=Path(__file__).resolve().parent


def image_bytes(raw):
    with Image.open(io.BytesIO(raw)) as image:
        if image.format!='PNG' or max(image.size)>4096 or image.width*image.height>16777216:
            raise ValueError('evidence requires a PNG no larger than 4096 pixels per side / 16 megapixels')
        image.verify()
    return hashlib.sha256(raw).hexdigest()


def save_image(raw,directory):
    target=Path(directory).resolve()/(image_bytes(raw)+'.png')
    if target.exists() and target.read_bytes()!=raw:raise ValueError('immutable capture has different contents: '+str(target))
    if not target.exists():atomic_write_with_retry(target,lambda p:Path(p).write_bytes(raw),retry_seconds=1,max_minutes=1,require_nonempty=True)
    return target


def image_digest(entry):
    if not entry.get('ok') or entry.get('dryRun'):return None
    if entry['name']=='view.capture':return (entry.get('summary') or {}).get('sha256')
    if entry['name']=='evidence.image':return entry['args'].get('sha256')
    return None


def transcript_images(transcript,path,capture_dir):
    """Embed exact pixels once per hash; command arguments stay small and replayable."""
    previous=json.loads(Path(path).read_text(encoding='utf-8')).get('images',{}) if Path(path).exists() else {}
    images={}
    for entry in transcript['entries']:
        digest=image_digest(entry)
        if not digest or digest in images:continue
        target=Path(capture_dir)/(digest+'.png')
        if target.is_file():
            raw=target.read_bytes()
            if image_bytes(raw)!=digest:raise ValueError('recorded image hash mismatch: '+str(target))
            images[digest]='data:image/png;base64,'+base64.b64encode(raw).decode('ascii')
        elif digest in previous:images[digest]=previous[digest]
        else:raise ValueError('recorded image is missing: '+str(target))
    transcript['images']=images


def now():
    return datetime.now(timezone.utc).isoformat()


def relative(path,base):
    return Path(os.path.relpath(path,base)).as_posix()


def fingerprint(index):
    """Same scientific-input identity as engine V.transcripts.fingerprintText."""
    context=index['context'];parts=[context['dataset'],context['cell_index_rev']]
    for name,scene in sorted(index['scenes'].items()):
        parts.extend(['scene',name,scene.get('geometry',{}).get('sha256','')])
        for channel,ref in sorted(scene.get('channels',{}).items()):parts.extend([channel,ref.get('sha256','')])
    for column in sorted(index.get('columns',[]),key=lambda c:c['column']):parts.extend(['column',column['column'],column['revision']])
    return hashlib.sha256('\n'.join(parts).encode('utf-8')).hexdigest()


def engine_digest():
    files=[*sorted((SOURCE/'engine').glob('*.js')),SOURCE/'apps/core_review.js',SOURCE/'apps/core_review.html',SOURCE/'apps/player.js',SOURCE/'apps/player.html']
    return hashlib.sha256(b''.join(p.relative_to(SOURCE).as_posix().encode()+b'\0'+p.read_bytes() for p in files)).hexdigest()


@contextmanager
def reservation(path,error=ValueError):
    """One writer per snapshot/index; crash-left reservations need explicit recovery."""
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    lock=path.with_name(path.name+'.busy')
    try:lock.mkdir()
    except FileExistsError:raise error('Session/index is busy or needs explicit recovery: '+str(lock)) from None
    try:yield
    finally:lock.rmdir()


def locate(project,directory):
    parent=Path(project)/'viewer_sessions';path=Path(directory)
    folder=(path if path.is_absolute() else parent/path).resolve()
    if folder.parent!=parent.resolve():raise ValueError('session directory must be directly inside this project/viewer_sessions')
    meta=json.loads((folder/'run.json').read_text(encoding='utf-8'))
    if meta.get('contract')!='dasv.viewer_session' or meta.get('version')!=1:raise ValueError('invalid viewer session metadata')
    return folder,meta


def prepare(project,bundle,store,index,*,directory=None,label='agent'):
    project=Path(project);bundle=Path(bundle);store=Path(store)
    if not bundle.is_relative_to(project) or not store.is_relative_to(project):raise ValueError('managed viewer and store must be inside the project; use explicit --out/--store for scratch runs')
    if directory:
        folder,meta=locate(project,directory)
        if (folder/meta['viewer']).resolve()!=bundle or (folder/meta['store']).resolve()!=store:raise ValueError('session viewer/store differs; start a new session')
        if meta['fingerprint']!=fingerprint(index):raise ValueError('viewer data changed; start a new session instead of appending incompatible commands')
        if meta['engine_digest']!=engine_digest():raise ValueError('viewer engine changed; start a new session instead of mixing runtimes')
        return folder,meta
    label=re.sub(r'[^A-Za-z0-9_-]+','_',label).strip('_')[:64] or 'agent'
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    folder=project/'viewer_sessions'/(stamp+'_'+label);folder.mkdir(parents=True)
    for name in ('requests','results','captures'):(folder/name).mkdir()
    shutil.copytree(SOURCE/'engine',folder/'runtime/engine')
    shutil.copy2(SOURCE/'apps/player.js',folder/'runtime/player.js')
    shutil.copy2(SOURCE/'apps/player.html',folder/'runtime/player.html')
    meta={'contract':'dasv.viewer_session','version':1,'label':label,'created_utc':now(),'updated_utc':now(),
          'viewer':relative(bundle,folder)+'/','store':relative(store,folder),'dataset':index['context']['dataset'],
          'fingerprint':fingerprint(index),'engine_digest':engine_digest(),'calls':0,'status':'new','replay_status':'NOT_CHECKED'}
    atomic_write_json(folder/'run.json',meta)
    return folder,meta


def begin(folder,meta,request):
    number=meta['calls']+1;name=str(number).zfill(4)+'.json'
    if (folder/'requests'/name).exists() or (folder/'results'/name).exists():raise ValueError('call evidence already exists; inspect/recover the session instead of overwriting it')
    meta.update(calls=number,status='running',replay_status='NOT_CHECKED',replay_result=None,updated_utc=now())
    atomic_write_json(folder/'requests'/name,request)
    atomic_write_json(folder/'run.json',meta)
    update_index(folder,meta)
    return folder/'results'/name


def write_watch(folder,meta,transcript):
    bundle=(folder/meta['viewer']).resolve()
    base=quote(meta['viewer'],safe='/._-')
    runtime=quote(relative(folder/'runtime',bundle),safe='/._-')
    page=(folder/'runtime/player.html').read_text(encoding='utf-8')
    page=page.replace('<meta charset="utf-8">','<meta charset="utf-8"><base href="'+html.escape(base,quote=True)+'">',1)
    page=page.replace('src="engine/','src="'+runtime+'/engine/').replace('src="player.js"','src="'+runtime+'/player.js"')
    if transcript is not None:
        encoded=json.dumps(json.dumps(transcript,ensure_ascii=False),ensure_ascii=False).replace('</','<\\/')
        page=page.replace('<script src="bundle.js">','<script>window.DASV_TRANSCRIPT=JSON.parse('+encoded+');</script><script src="bundle.js">',1)
    else:
        failure='No transcript was produced. Check this session\'s results directory for the error.'
        page=page.replace('</body>','<script>document.getElementById("problems").textContent='+json.dumps(failure)+';</script></body>')
    atomic_write_with_retry(folder/'watch.html',lambda p:write_lf(p,page),retry_seconds=1,max_minutes=1,require_nonempty=True)


def write_notes(folder,meta,transcript):
    lines=['## Execution summary', '', 'Status: '+meta['status']+'; replay: '+meta['replay_status']+'.',
           'Calls: '+str(meta['calls'])+'. [Watch this session](watch.html).','']
    if meta.get('result'):lines.append('[Latest execution result]('+meta['result']+').')
    if meta.get('error'):lines.append('Error: '+meta['error'].replace('\n',' '))
    entries=(transcript or {}).get('entries',[])
    for entry in entries[-12:]:
        if entry.get('note'):lines.append('- '+entry['note'].replace('\n',' '))
        summary=entry.get('summary') or {}
        if entry['name']=='columns.count':
            counts='; '.join(str(row['value'])+': '+str(row['count']) for row in summary.get('rows',[])[:8])
            lines.append('- '+str(entry['args'].get('column','Column'))+' ('+str(summary.get('total','?'))+' cells): '+counts)
        if entry['name']=='cells.select' and 'count' in summary:lines.append('- Selected '+str(summary['count'])+' cells.')
        if entry['name']=='thresholds.apply':
            for scene,counts in summary.get('counts',{}).items():lines.append('- '+entry['args']['column']+' / '+scene+': '+str(counts['positive'])+' positive, '+str(counts['negative'])+' negative.')
        if not entry['ok']:lines.append('- Failed '+entry['name']+': '+str(entry.get('error','unknown error')))
    lines.extend(['','## Captures',''])
    if meta.get('replay_result'):lines.append('[Replay verification]('+meta['replay_result']+').')
    for entry in [e for e in entries if image_digest(e)][-12:]:
        digest=image_digest(entry);label=entry['args']['label'] if entry['name']=='evidence.image' else entry['operation']
        if (folder/'captures'/(digest+'.png')).is_file():lines.append('- ['+label+'](captures/'+digest+'.png)')
    start='<!-- DASV GENERATED START -->';end='<!-- DASV GENERATED END -->'
    generated=start+'\n'+'\n'.join(lines)+'\n'+end
    path=folder/'notes.md'
    old=path.read_text(encoding='utf-8') if path.exists() else '# '+meta['label']+'\n\nAdd human interpretation here; generated evidence follows.\n\n'
    if start in old and end in old:content=old.split(start,1)[0]+generated+old.split(end,1)[1]
    else:content=old.rstrip()+'\n\n'+generated+'\n'
    atomic_write_with_retry(path,lambda p:write_lf(p,content),retry_seconds=1,max_minutes=1,require_nonempty=True)


def update_index(folder,meta):
    path=folder.parent/'index.jsonl'
    # A short exclusive rewrite keeps one current line per session, including resumes.
    def publish():
        with reservation(path,FileExistsError):
            rows=[json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()] if path.exists() else []
            row={k:meta[k] for k in ('label','dataset','status','replay_status','created_utc','updated_utc')}
            project=folder.parent.parent
            row.update(session=folder.name,viewer=relative((folder/meta['viewer']).resolve(),project),
                       transcript=relative(folder/'transcript.json',project),watch=relative(folder/'watch.html',project))
            row['replay_result']=relative(folder/meta['replay_result'],project) if meta.get('replay_result') else None
            rows=[r for r in rows if r['session']!=folder.name]+[row]
            atomic_write_with_retry(path,lambda p:write_lf(p,''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows)),retry_seconds=1,max_minutes=1,require_nonempty=True)
    # Only lock contention is retried; malformed evidence and I/O errors stay visible.
    retry_io(publish,description='viewer session index',retry_seconds=1,max_minutes=1,exceptions=(FileExistsError,))


def finish(folder,meta,result,out):
    atomic_write_json(out,result)
    meta.update(status='ok' if result['ok'] else 'failed',updated_utc=now(),result=relative(out,folder),
                error=result.get('error') or next((c.get('error','Command failed') for c in result.get('commands',[]) if not c.get('ok')),None))
    atomic_write_json(folder/'run.json',meta)
    transcript=json.loads((folder/'transcript.json').read_text(encoding='utf-8')) if (folder/'transcript.json').is_file() else None
    write_watch(folder,meta,transcript)
    write_notes(folder,meta,transcript)
    update_index(folder,meta)


def checked_replay(folder,meta,result,out):
    atomic_write_json(out,result)
    meta.update(replay_status=result.get('status','ERROR'),replay_result=relative(out,folder),updated_utc=now())
    atomic_write_json(folder/'run.json',meta)
    transcript=json.loads((folder/'transcript.json').read_text(encoding='utf-8'))
    write_watch(folder,meta,transcript)
    write_notes(folder,meta,transcript)
    update_index(folder,meta)
