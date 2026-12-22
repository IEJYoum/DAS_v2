"""Package prepared assets/tables into a portable disk-opened review application."""
from __future__ import annotations

import base64
import argparse
import hashlib
import io
import json
import math
import re
import shutil
from pathlib import Path

from PIL import Image

from support.filesystem_utils import atomic_write_json, atomic_write_with_retry
from .columns import canonical, validate_columns, write_lf
from .contracts import validate_context
from .build import file_digest

ROOT=Path(__file__).resolve().parent


def write_sidecar(payload,cache_root):
    text=canonical(payload)
    key=hashlib.sha256(text.encode("utf-8")).hexdigest()
    script="DASV.files.receive("+json.dumps(key)+","+json.dumps(text,ensure_ascii=False).replace("</","<\\/")+");\n"
    path=Path(cache_root)/"render"/(key+".js")
    if not path.is_file() or path.read_text(encoding="utf-8")!=script:
        atomic_write_with_retry(path,lambda p:write_lf(p,script),retry_seconds=1,max_minutes=1,require_nonempty=True)
    return {"path":"assets/"+key+".js","sha256":key},path


def pyramid(source,cache_root,*,tile_size=512):
    """Tiled normalized PNG pyramid; original scientific measurements are untouched."""
    if type(tile_size) is not int or not 16<=tile_size<=1024:
        raise ValueError("tile size must be 16-1024")
    source=Path(source)
    digest=file_digest(source)
    cache_key=hashlib.sha256(canonical([digest,tile_size,"box-block-v2"]).encode()).hexdigest()
    manifest=Path(cache_root)/"pyramids"/(cache_key+".json")
    if manifest.is_file():
        try:
            saved=json.loads(manifest.read_text(encoding="utf-8"))
            if any(not re.fullmatch(r'[0-9a-f]{64}\.js',entry['name']) for entry in saved['files']):raise ValueError('invalid cached sidecar name')
            parts=[Path(cache_root)/'render'/p['name'] for p in saved['files']]
            if all(p.is_file() and file_digest(p)==entry['sha256'] for p,entry in zip(parts,saved['files'])):
                return saved["ref"],parts
        except (ValueError,TypeError,KeyError,OSError):pass
    with Image.open(source) as opened:
        if opened.mode!="L":
            raise ValueError("pyramid source must be a prepared grayscale PNG")
        native=opened.copy()
    width,height=native.size
    files=[];levels=[];scale=1
    while True:
        size=(math.ceil(width/scale),math.ceil(height/scale))
        image=native if scale==1 else native.reduce(scale)
        tiles=[]
        for y in range(0,size[1],tile_size):
            for x in range(0,size[0],tile_size):
                tile=image.crop((x,y,min(x+tile_size,size[0]),min(y+tile_size,size[1])))
                stream=io.BytesIO();tile.save(stream,format="PNG")
                ref,path=write_sidecar({"contract":"dasv.tile","version":1,"size":list(tile.size),
                    "data":"data:image/png;base64,"+base64.b64encode(stream.getvalue()).decode("ascii")},cache_root)
                files.append(path);tiles.append(ref["sha256"])
        levels.append({"scale":scale,"size":list(size),"tiles":tiles})
        if max(size)<=tile_size:
            break
        scale*=2
    ref,path=write_sidecar({"contract":"dasv.pyramid","version":1,"size":[width,height],"tile_size":tile_size,"levels":levels},cache_root)
    files.append(path)
    files=list(dict.fromkeys(files))
    atomic_write_json(manifest,{"ref":ref,"files":[{'name':p.name,'sha256':file_digest(p)} for p in files]})
    return ref,files


def package_bundle(asset_bundle,*,table_bundle=None,cache_root,out,tile_size=512,project=None):
    asset_root=Path(asset_bundle).resolve()
    asset_index=json.loads((asset_root/"index.json").read_text(encoding="utf-8"))
    source_report=json.loads((asset_root/'build_report.json').read_text(encoding='utf-8'))
    prepared={a['key']:a for a in source_report['assets']}
    context=validate_context(asset_index["context"])
    columns=[];table_root=None
    if table_bundle is not None:
        table_root=Path(table_bundle).resolve()
        table_index=json.loads((table_root/"index.json").read_text(encoding="utf-8"))
        other=validate_context(table_index["context"])
        if other["dataset"]!=context["dataset"] or other["scenes"]!=context["scenes"]:
            raise ValueError("asset/table dataset or exact scene-row scope differs")
        context=other;columns=validate_columns(table_index.get("columns",[]),context)
    out=Path(out)
    if out.resolve().is_relative_to(ROOT/'engine') or out.resolve().is_relative_to(ROOT/'apps'):
        raise ValueError('review output cannot be inside its source engine/apps directory')
    if out.exists():
        raise ValueError("output already exists; choose a new review bundle")
    scenes={};files={}
    for scene,ids in context["scenes"].items():
        original=asset_index["scenes"][scene]
        if set(original)!={"size","geometry","channels","labels"} or len(original["labels"])!=len(ids):
            raise ValueError("invalid prepared scene: "+scene)
        def owned(relative):
            path=(asset_root/relative).resolve()
            if not path.is_relative_to(asset_root):
                raise ValueError("prepared asset escapes bundle")
            if path.stem not in prepared or file_digest(path)!=prepared[path.stem]['sha256']:
                raise ValueError('prepared asset changed or is not in its report: '+relative)
            return path
        geometry=json.loads(owned(original["geometry"]).read_text(encoding="utf-8"))
        ref,path=write_sidecar(geometry,cache_root);files[path.name]=path
        channels={}
        for name,relative in original["channels"].items():
            channel,parts=pyramid(owned(relative),cache_root,tile_size=tile_size)
            dependency=prepared[Path(relative).stem]['dependencies']
            channel={**channel,'source':dependency['source'],'normalization':dependency['settings']}
            channels[name]=channel
            for part in parts:
                files[part.name]=part
        scenes[scene]={"size":original["size"],"geometry":ref,"channels":channels,"labels":original["labels"]}
    out.mkdir(parents=True);(out/"assets").mkdir()
    for name,path in files.items():
        shutil.copyfile(path,out/"assets"/name)
    if columns:
        (out/"columns").mkdir()
        for column in columns:
            for ref in column["scenes"].values():
                shutil.copyfile(table_root/ref["path"],out/ref["path"])
    index={"contract":"dasv.bundle","version":1,"context":context,"scenes":scenes,"columns":columns,
           "capabilities":{"prepared_assets":True,"prepared_tables":bool(columns),"renderer":True}}
    if project is not None:
        index['project']={k:v for k,v in project.items() if k!='figures'};index['figures']=[]
        (out/'figures').mkdir()
        for raw in project.get('figures',[]):
            source=Path(raw);name=file_digest(source)+source.suffix.lower();shutil.copyfile(source,out/'figures'/name)
            index['figures'].append({'path':'figures/'+name,'title':source.stem,'source':str(source),'view_id':'all','subset_id':'all'})
    write_runtime(out,index)
    report={"scenes":len(scenes),"assets":len(files),"bytes":sum(p.stat().st_size for p in files.values()),
            "note":"Portable review app. No original TIFF read or geometry reconstruction during packaging."}
    atomic_write_json(out/"render_report.json",report)
    return {"index":index,"out":str(out.resolve()),"report":report}


def write_runtime(out,index):
    """Write only bundle metadata, app shells and engine code; never touch data assets."""
    out=Path(out)
    atomic_write_json(out/"index.json",index)
    script="window.DASV_BUNDLE=JSON.parse("+json.dumps(canonical(index),ensure_ascii=False).replace("</","<\\/")+");\n"
    atomic_write_with_retry(out/"bundle.js",lambda p:write_lf(p,script),retry_seconds=1,max_minutes=1)
    shutil.copytree(ROOT/"engine",out/"engine",dirs_exist_ok=True)
    shutil.copyfile(ROOT/"apps/review.html",out/"index.html")
    shutil.copyfile(ROOT/"apps/review.js",out/"review.js")
    shutil.copyfile(ROOT/'apps/panels.js',out/'panels.js')
    for name in ('player.html','player.js'):shutil.copyfile(ROOT/'apps'/name,out/name)
    if 'project' in index:
        for name in ('cell_review.html','cell_review.js','marker_controls.js'):shutil.copyfile(ROOT/'apps'/name,out/name)
        if not (out/'cell_review_settings.js').exists():
            from .cell_review import DEFAULT_SETTINGS
            write_lf(out/'cell_review_settings.js','window.DASV_CELL_REVIEW_SETTINGS='+canonical(DEFAULT_SETTINGS)+';\n')
        for name in ('common.js','project_io.js','main.js','roi.js','threshold.js','apps.css'):shutil.copyfile(ROOT/'apps'/name,out/name)
        shell=(ROOT/'apps/shell.html').read_text(encoding='utf-8')
        for app,name in (('main','index.html'),('roi','roi.html'),('threshold','threshold.html')):
            (out/name).write_text(shell.replace('__APP__',app),encoding='utf-8')


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets',required=True);parser.add_argument('--tables');parser.add_argument('--cache',required=True);parser.add_argument('--out',required=True)
    parser.add_argument('--tile-size',type=int,default=512);args=parser.parse_args(argv)
    try:
        result=package_bundle(args.assets,table_bundle=args.tables,cache_root=args.cache,out=args.out,tile_size=args.tile_size)
        print(json.dumps({'ok':True,'out':result['out'],**result['report']}));return 0
    except (ValueError,OSError,KeyError) as exc:print(json.dumps({'ok':False,'error':str(exc)}));return 1


if __name__=='__main__':raise SystemExit(main())
