"""Refresh a generated project viewer's code/metadata without reading source images.

An explicit fresh backup directory is required. Existing spatial assets, table
chunks and figure files are neither copied nor rebuilt.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil

from support.filesystem_utils import atomic_write_json
from support.project_config import load_project_settings,save_project_settings,select_project_path,project_config_filename
from support.study_thresholds import read_study_threshold_csv
from .pilot import load_bundle
from .project import project_locations
from .render_build import write_runtime


def refresh(project,backup,*,bundle=None):
    locations=project_locations(project,bundle=bundle);root=locations['root'];out=locations['bundle']
    index,_=load_bundle(out);backup=select_project_path(backup,'viewer runtime backup')
    if backup.exists() or backup==out or backup.is_relative_to(out):raise ValueError('choose a fresh backup folder outside the viewer')
    settings,_=load_project_settings(root);local,_=load_project_settings(root,inherit=False)
    project_id=local.get('viewer_project_id') or hashlib.sha256(str(root).encode('utf-8')).hexdigest()
    mailbox=select_project_path(settings.get('roi_mailbox_dir',root/'_roi_mailbox'),'ROI mailbox')
    thresholds=root/'resources'/'studythresholds.csv';initial={}
    if thresholds.is_file():
        table=read_study_threshold_csv(thresholds)
        for marker,row in table.iterrows():
            values={s:float(v) for s,v in row.items() if str(v).strip()}
            if not all(math.isfinite(v) for v in values.values()):raise ValueError('nonfinite saved threshold')
            initial[marker]=values
    store=locations['store']
    if not store.is_relative_to(root) or store==root:raise ValueError('annotation store must be a directory inside the project')
    index['project']={**index['project'],'project_id':project_id,'config_file':project_config_filename(),
        'store_relative':store.relative_to(root).as_posix(),'thresholds_relative':'resources/studythresholds.csv',
        'initial_thresholds':initial,'mailbox_relative':mailbox.relative_to(root).as_posix() if mailbox.is_relative_to(root) else None}
    index['project'].pop('config_sha256',None)
    backup.mkdir(parents=True)
    # Back up only the small runtime, never the potentially large assets/columns trees.
    for source in out.iterdir():
        if source.is_file() and source.suffix in ('.html','.js','.css','.json'):shutil.copy2(source,backup/source.name)
    shutil.copytree(out/'engine',backup/'engine')
    config=root/project_config_filename()
    if config.is_file():shutil.copy2(config,backup/('original_'+config.name))
    report={'status':'started','viewer':str(out),'backup':str(backup),'source_images_read':0,'data_assets_changed':False}
    atomic_write_json(backup/'refresh_report.json',report)
    save_project_settings(root,{'viewer_project_id':project_id,'roi_mailbox_dir':str(mailbox),
        'study_thresholds_path':str(thresholds),'viewer_last_html':str(out/'index.html')})
    write_runtime(out,index)
    report['status']='complete';atomic_write_json(backup/'refresh_report.json',report)
    return report


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project',required=True);parser.add_argument('--backup',required=True);parser.add_argument('--bundle')
    args=parser.parse_args(argv)
    try:result=refresh(args.project,args.backup,bundle=args.bundle)
    except (ValueError,OSError) as exc:print(json.dumps({'ok':False,'error':str(exc)}));return 1
    print(json.dumps({'ok':True,**result}));return 0


if __name__=='__main__':raise SystemExit(main())
