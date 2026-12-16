"""Headless Chromium with live CDP readiness; normal file:// permissions."""
from __future__ import annotations

import json
import base64
import os
import shutil
import subprocess
import tempfile
import time
import urllib.parse
import urllib.request
import warnings
from pathlib import Path


def find_browser(explicit=None):
    candidates=[explicit] if explicit else [os.environ.get('DASV_BROWSER'),
        r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe',
        r'C:\Program Files\Google\Chrome\Application\chrome.exe',r'C:\Program Files (x86)\Google\Chrome\Application\chrome.exe']
    if not explicit:candidates += [shutil.which(name) for name in ('chromium','chromium-browser','google-chrome','microsoft-edge')]
    for candidate in candidates:
        if candidate and Path(candidate).is_file():return str(Path(candidate).resolve())
    raise ValueError('No Chromium browser found; pass --browser or set DASV_BROWSER')


def _rpc(connection,request_id,method,params,deadline):
    connection.send(json.dumps({'id':request_id,'method':method,'params':params}))
    while True:
        if time.monotonic()>=deadline:raise RuntimeError('DevTools response deadline exceeded')
        connection.settimeout(max(0.01,deadline-time.monotonic()))
        message=json.loads(connection.recv())
        if message.get('id')!=request_id:continue
        if 'error' in message:raise RuntimeError('DevTools command failed: '+json.dumps(message['error']))
        return message['result']


def _connect_page(profile,uri,process,deadline,report):
    import websocket
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    port_file=profile/'DevToolsActivePort'
    while time.monotonic()<deadline:
        if process.poll() is not None:raise RuntimeError('browser exited during startup')
        if port_file.is_file():
            try:
                port=int(port_file.read_text().splitlines()[0])
                with opener.open('http://127.0.0.1:'+str(port)+'/json/list',timeout=min(2,max(.01,deadline-time.monotonic()))) as response:targets=json.load(response)
                target=next((t for t in targets if t.get('type')=='page' and t.get('url')==uri),None)
                if target:
                    url=target['webSocketDebuggerUrl'];parsed=urllib.parse.urlsplit(url)
                    if parsed.scheme!='ws' or parsed.hostname not in ('127.0.0.1','localhost') or parsed.port!=port:raise RuntimeError('DevTools endpoint is not this loopback browser')
                    report['phase']='page';return websocket.create_connection(url,timeout=max(.01,deadline-time.monotonic()),suppress_origin=True,http_no_proxy=['127.0.0.1','localhost'])
            except (OSError,ValueError,IndexError):pass
        time.sleep(.05)
    raise RuntimeError('browser startup deadline exceeded')


def run_html(path,result_id,*,browser=None,timeout=45,diagnostics=None,capture_path=None):
    try:import websocket
    except ImportError as exc:raise RuntimeError('Headless viewer requires websocket-client>=1.8,<2 (environment.yml)') from exc
    browser=find_browser(browser);started=time.monotonic();deadline=started+timeout
    report=diagnostics if diagnostics is not None else {};report.update(phase='startup',transport='cdp')
    temporary=tempfile.TemporaryDirectory(prefix='dasv_browser_');root=Path(temporary.name);connection=None;process=None
    try:
        with (root/'stderr.txt').open('wb') as log:
            command=[browser,'--headless','--disable-gpu','--no-first-run','--remote-debugging-port=0','--remote-debugging-address=127.0.0.1',
                     '--user-data-dir='+str(root/'profile'),Path(path).resolve().as_uri()]
            process=subprocess.Popen(command,stdout=subprocess.DEVNULL,stderr=log,creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
            try:
                connection=_connect_page(root/'profile',Path(path).resolve().as_uri(),process,deadline,report)
                request_id=0;expression='document.getElementById('+json.dumps(result_id)+')?.textContent || ""'
                while time.monotonic()<deadline:
                    request_id+=1;report['phase']='result'
                    response=_rpc(connection,request_id,'Runtime.evaluate',{'expression':expression,'returnByValue':True},deadline)
                    if 'exceptionDetails' in response:raise RuntimeError('Result reader exception: '+json.dumps(response['exceptionDetails']))
                    value=response.get('result',{}).get('value')
                    if not isinstance(value,str):raise RuntimeError('Result reader returned non-text')
                    if value:
                        result=json.loads(value);report.update(phase='complete',seconds=round(time.monotonic()-started,3),output_bytes=len(value.encode('utf-8')));break
                    time.sleep(.05)
                else:raise RuntimeError('request result deadline exceeded')
                if capture_path is not None:
                    from support.filesystem_utils import atomic_write_with_retry
                    request_id+=1;_rpc(connection,request_id,'Emulation.setDeviceMetricsOverride',{'width':1500,'height':1050,'deviceScaleFactor':1,'mobile':False},deadline)
                    request_id+=1;capture=_rpc(connection,request_id,'Page.captureScreenshot',{'format':'png','captureBeyondViewport':False},deadline)
                    pixels=base64.b64decode(capture['data'],validate=True)
                    atomic_write_with_retry(capture_path,lambda p:Path(p).write_bytes(pixels),retry_seconds=1,max_minutes=1,require_nonempty=True)
                    report['screenshot']=str(Path(capture_path).resolve())
                connection.send(json.dumps({'id':request_id+1,'method':'Browser.close','params':{}}))
                try:process.wait(timeout=2);report['terminated_after_result']=False
                except subprocess.TimeoutExpired:report['terminated_after_result']=True
            finally:
                if connection is not None:connection.close()
                if process.poll() is None:process.kill()
                process.wait(timeout=5);report['exit_returncode']=process.returncode
        return result
    except (RuntimeError,OSError,ValueError,websocket.WebSocketException) as exc:
        report.update(seconds=round(time.monotonic()-started,3),stderr_tail=(root/'stderr.txt').read_text(encoding='utf-8',errors='replace')[-1500:])
        raise RuntimeError(str(exc)+' | '+json.dumps(report)) from exc
    finally:
        cleanup_deadline=time.monotonic()+2
        while True:
            try:temporary.cleanup();break
            except OSError:
                if time.monotonic()>=cleanup_deadline:report['retained_scratch']=temporary.name;warnings.warn('Browser scratch is still locked: '+temporary.name);break
                time.sleep(.05)
