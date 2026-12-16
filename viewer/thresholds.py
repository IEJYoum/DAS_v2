"""Agent adapter: explicit viewer cutoffs -> DAS's existing study-threshold CSV.

This saves numbers only. thresholds.apply and viewer.mail remain the explicit
annotation/publication steps; neither source triplets nor labels are changed here.
"""
import argparse
import json
import math
from pathlib import Path
import tempfile

import pandas as pd

from support.project_config import select_project_path
from support.study_thresholds import merge_study_threshold_files, write_merged_study_thresholds
from .pilot import load_bundle
from .project import project_locations


def save_thresholds(project, values, *, bundle=None):
    root=select_project_path(project,'DAS project',must_exist=True,kind='directory')
    if bundle is None:bundle=project_locations(root)['bundle']
    index,path=load_bundle(bundle)
    owner=select_project_path(index.get('project',{}).get('root'),'viewer project',must_exist=True,kind='directory')
    if owner!=root:raise ValueError('viewer belongs to a different DAS project')
    measurements=index['project'].get('measurements',{})
    numeric={column['name'] for column in index.get('columns',[]) if column['value_type']=='number'}
    if not isinstance(values,dict) or not values:raise ValueError('thresholds require marker -> slide_scene -> finite cutoff')
    for marker,scenes in values.items():
        if marker not in measurements:raise ValueError('marker has no numeric viewer measurement: '+str(marker))
        if measurements[marker] not in numeric:raise ValueError('viewer measurement column is unavailable: '+measurements[marker])
        if not isinstance(scenes,dict) or not scenes:raise ValueError('each marker needs explicit scene cutoffs')
        for scene,value in scenes.items():
            if scene not in index['context']['scenes']:raise ValueError('unknown viewer slide_scene: '+str(scene))
            if type(value) not in (int,float) or abs(value)>2**53-1 or not math.isfinite(value):raise ValueError('cutoff must be a finite safe number')
    destination=root/'resources'/'studythresholds.csv'
    frame=pd.DataFrame.from_dict(values,orient='index').fillna('');frame.index.name='Markers'
    with tempfile.TemporaryDirectory(prefix='dasv_thresholds_') as tmp:
        patch=write_merged_study_thresholds(frame,Path(tmp)/'cutoffs.csv')
        merged,summary=merge_study_threshold_files(([destination] if destination.is_file() else [])+[patch])
        write_merged_study_thresholds(merged,destination)
    return {'status':'written','path':str(destination),'bundle':str(path.parent),'values':values,
            'updated':sum(map(len,values.values())),'marker_count':summary['marker_count'],'scene_count':summary['scene_count']}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project',required=True);parser.add_argument('--bundle');parser.add_argument('--values',required=True)
    args=parser.parse_args(argv)
    try:result=save_thresholds(args.project,json.loads(Path(args.values).read_text(encoding='utf-8-sig')),bundle=args.bundle)
    except (ValueError,OSError) as exc:print(json.dumps({'ok':False,'error':str(exc)}));return 1
    print(json.dumps({'ok':True,**result}));return 0


if __name__=='__main__':raise SystemExit(main())
