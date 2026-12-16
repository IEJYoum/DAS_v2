"""Explicit sparse annotation export for DAS's existing ROI mailbox CSV reader.

This is a replaceable CSV export, not immutable record publication or a DAS save.
"""
import argparse
import csv
import json
import time
import uuid
from pathlib import Path

from support.filesystem_utils import atomic_write_with_retry
from support.project_config import load_project_settings,select_project_path
from .columns import bases
from .pilot import load_bundle
from .records import load_store, materialize


def send_patch(project,column,*,bundle=None,store=None):
    """Explicit send to the same configured mailbox the DAS menu reads."""
    from .project import project_locations
    locations=project_locations(project,bundle=bundle);settings,_=load_project_settings(locations['root'])
    folder=select_project_path(settings.get('roi_mailbox_dir',locations['root']/'_roi_mailbox'),'ROI mailbox')
    folder.mkdir(parents=True,exist_ok=True)
    out=folder/('ifa_roi_patch_'+str(int(time.time()*1000))+'_'+uuid.uuid4().hex+'.csv')
    return export_patch(locations['bundle'],store or locations['store'],column,out)


def patch_rows(bundle,store,column):
    index,_=load_bundle(bundle);context=index['context'];disk=load_store(store,context)
    state=materialize(disk['records'],context,bases=bases(index.get('columns',[])))
    matches=[c for c in state['columns'] if c['column']==column]
    if not matches:matches=[c for c in state['columns'] if c['name']==column]
    if len(matches)!=1:raise ValueError('choose one healthy exact column alias; ambiguous/missing column')
    source=matches[0];name=source['name'];values=source['values']
    if source['value_type']!='text' or not values:raise ValueError('mail requires text annotation changes; unchanged source values are not exported')
    if name!=name.strip():raise ValueError('DAS mailbox reader trims column names; padded name is unsafe')
    rows=[]
    for obs,value in sorted(values.items()):
        if obs!=obs.strip():raise ValueError('DAS mailbox reader trims indexes; padded ID is unsafe')
        if value is None:raise ValueError('DAS mailbox cannot distinguish null from empty text; resolve explicit nulls before export')
        rows.append({'column':name,'index':obs,'label':value})
    return rows,disk['errors']+state['errors']


def export_patch(bundle,store,column,out):
    rows,errors=patch_rows(bundle,store,column);out=Path(out)
    if not out.parent.is_dir() or out.suffix.lower()!='.csv':raise ValueError('choose an explicit CSV in an existing folder')
    def write(path):
        with open(path,'w',encoding='utf-8',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=['column','index','label']);writer.writeheader();writer.writerows(rows)
    atomic_write_with_retry(out,write,retry_seconds=1,max_minutes=1,require_nonempty=True)
    return {'status':'exported','path':str(out.resolve()),'column':rows[0]['column'],'rows':len(rows),'errors':errors}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project')
    for name in ('bundle','store','column','out'):parser.add_argument('--'+name,required=name=='column')
    args=parser.parse_args(argv)
    try:
        if args.project and not args.out:result=send_patch(args.project,args.column,bundle=args.bundle,store=args.store)
        else:
            if args.project:
                from .project import project_locations
                locations=project_locations(args.project,bundle=args.bundle)
                args.bundle=locations['bundle'];args.store=args.store or locations['store']
            if not args.bundle or not args.store or not args.out:raise ValueError('provide --project, or explicit --bundle, --store and --out')
            result=export_patch(args.bundle,args.store,args.column,args.out)
    except (ValueError,OSError) as exc:print(json.dumps({'ok':False,'error':str(exc)}));return 1
    print(json.dumps({'ok':True,**result}));return 0


if __name__=='__main__':raise SystemExit(main())
