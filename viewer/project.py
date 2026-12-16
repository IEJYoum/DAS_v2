"""Project-aware viewer build using DAS config, exact slide_scene and shared sources."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

from support.project_config import load_project_settings,save_project_settings,select_project_path,project_config_filename
from support.image_conventions import viewer_marker_label_from_path
from support.filesystem_utils import atomic_write_json
from .build import build_bundle
from .columns import build_table_bundle
from .render_build import package_bundle


def project_locations(root,bundle=None):
    root=select_project_path(root,'DAS project',must_exist=True,kind='directory');settings,_=load_project_settings(root)
    if bundle is None:
        html=select_project_path(settings.get('viewer_last_html'),'configured viewer',must_exist=True,kind='file');bundle=html.parent
    path=select_project_path(bundle,'viewer bundle',must_exist=True)
    index_path=path/'index.json' if path.is_dir() else path
    index=json.loads(index_path.read_text(encoding='utf-8'))
    metadata=index.get('project',{})
    owner=select_project_path(metadata.get('root'),'viewer project',must_exist=True,kind='directory')
    if owner!=root:raise ValueError('viewer belongs to a different DAS project')
    store=select_project_path(metadata.get('annotation_store'),'viewer annotation store')
    return {'root':root,'bundle':index_path.parent,'store':store,'dataset':index['context']['dataset']}


def project_inputs(root,*,scenes=None,markers=None,dataset=None,out=None,store=None):
    root=select_project_path(root,'DAS project folder',must_exist=True,kind='directory')
    settings,origins=load_project_settings(root)
    directory=select_project_path(settings.get('viewer_triplet_dir',root/'das_triplet'),'triplet folder',must_exist=True,kind='directory')
    export_path=directory/'export.json'
    export=json.loads(export_path.read_text(encoding='utf-8')) if export_path.is_file() else {}
    stem=settings.get('viewer_stem') or export.get('stem')
    if not stem:raise ValueError('configure viewer_stem and viewer_triplet_dir for a saved DAS triplet')
    paths={key:select_project_path(directory/(stem+'_'+key+'.csv'),key+' CSV',must_exist=True,kind='file') for key in ('df','obs','dfxy')}
    scenes=scenes or json.loads(settings.get('viewer_scenes','[]'));markers=markers or json.loads(settings.get('viewer_markers','[]'))
    dataset=dataset or settings.get('viewer_dataset_id')
    if not scenes or not markers or not dataset:raise ValueError('first build needs explicit scenes, markers and stable dataset identity')
    if len(set(scenes))!=len(scenes) or len(set(markers))!=len(markers):raise ValueError('scene/marker selections must be distinct')
    mask_paths=json.loads(settings.get('viewer_mask_sources_json','{}'))
    channels=json.loads(settings.get('viewer_channel_sources_json','{}'))
    labels={s:{} for s in scenes};label_column=settings.get('viewer_label_column','cellid')
    with paths['obs'].open(encoding='utf-8-sig',newline='') as stream:
        reader=csv.DictReader(stream);headers=reader.fieldnames
        if 'slide_scene' not in headers or (label_column!='index_suffix' and label_column not in headers):raise ValueError('obs needs slide_scene and configured viewer_label_column')
        for row in reader:
            scene=row['slide_scene'];obs=row[headers[0]]
            if scene in labels:
                label=int(obs.rsplit('_',1)[-1] if label_column=='index_suffix' else row[label_column])
                if obs in labels[scene] or label<=0:raise ValueError('invalid/duplicate cell identity: '+obs)
                labels[scene][obs]=label
    sources={}
    for scene in scenes:
        if not labels[scene]:raise ValueError('selected slide_scene has no cells: '+scene)
        mask=select_project_path(mask_paths.get(scene) or export.get('source_masks',{}).get(scene),'mask for '+scene,must_exist=True,kind='file')
        choices=channels.get(scene,{})
        # The explicit mask directory owns scene identity; only marker labels are parsed.
        candidates=None;selected={}
        for marker in markers:
            if marker in choices:selected[marker]=select_project_path(choices[marker],marker,must_exist=True,kind='file');continue
            if candidates is None:candidates=[p for p in mask.parent.iterdir() if p.suffix.lower() in ('.tif','.tiff') and not p.name.lower().startswith(('label_','tiff_'))]
            matches=[p for p in candidates if viewer_marker_label_from_path(p).casefold()==marker.casefold()]
            paired=mask.with_name(mask.name.removeprefix('label_'))
            if marker.casefold()==viewer_marker_label_from_path(mask).casefold() and paired in matches:matches=[paired]
            if len(matches)!=1:raise ValueError('need one explicit '+marker+' channel for '+scene+'; found '+str(len(matches)))
            selected[marker]=matches[0]
        sources[scene]={'mask':mask,'channels':selected,'labels':labels[scene]}
    with paths['df'].open(encoding='utf-8-sig',newline='') as stream:features=next(csv.reader(stream))
    measurements={}
    for marker in markers:
        matches=[name for name in features[1:] if name in (marker,marker+'_Cell_Intensity_Average')]
        if len(matches)>1:raise ValueError('ambiguous measurement column for '+marker)
        if matches:measurements[marker]=matches[0]
    columns=[{'table':'obs','name':name,'value_type':'text'} for name in headers[1:] if name!=label_column]
    columns.extend({'table':'df','name':name,'value_type':'number'} for name in measurements.values())
    viewer_root=select_project_path(settings.get('viewer_v2_root',root),'viewer root')
    out=select_project_path(out or viewer_root/'viewer_v2','viewer output')
    if out.exists():raise ValueError('output already exists; choose a new output folder')
    store=select_project_path(store or settings.get('viewer_annotation_store',root/'_viewer_annotations'),'annotation store')
    if not store.is_relative_to(root):raise ValueError('project folder grants require viewer_annotation_store inside the DAS project')
    cache=select_project_path(settings.get('viewer_cache_root',root/'_viewer_cache'),'viewer cache')
    return dict(root=root,paths=paths,scenes=scenes,markers=markers,dataset=dataset,out=out,store=store,cache=cache,sources=sources,columns=columns,measurements=measurements,export=export,settings=settings,origins=origins,stem=stem)


def build_project(root,*,scenes=None,markers=None,dataset=None,out=None,store=None,config_changed=None):
    p=project_inputs(root,scenes=scenes,markers=markers,dataset=dataset,out=out,store=store)
    log=lambda message:print('Viewer project: '+message,flush=True)
    work=p['cache']/'builds'/p['out'].name
    if work.exists():raise ValueError('build workspace already exists; choose a new output name')
    work.mkdir(parents=True)
    log('preparing aligned tables for '+', '.join(p['scenes']))
    try:
        tables=build_table_bundle(p['paths'],p['scenes'],p['columns'],dataset=p['dataset'],cache_root=p['cache'],out=work/'tables')
    except BaseException:
        # Only remove our own empty workspace; preserve partial products and other runs.
        try:
            if work.is_dir() and not any(work.iterdir()):work.rmdir()
        except OSError as exc:log('could not remove empty workspace '+str(work)+': '+str(exc))
        raise
    log('preparing selected channels/masks (immutable cache reused where valid)')
    assets=build_bundle(tables['index']['context'],p['sources'],{'scenes':p['scenes'],'channels':p['markers']},p['cache'],work/'images')
    # Save through the existing owner, preserving unrelated/inherited project settings.
    threshold_path=p['root']/'resources'/'studythresholds.csv'
    current,_=load_project_settings(p['root'])
    local,_=load_project_settings(p['root'],inherit=False)
    project_id=local.get('viewer_project_id') or hashlib.sha256(str(p['root']).encode('utf-8')).hexdigest()
    mailbox=select_project_path(current.get('roi_mailbox_dir',p['root']/'_roi_mailbox'),'ROI mailbox')
    updates={'viewer_triplet_dir':str(p['paths']['obs'].parent),'viewer_stem':p['stem'],'viewer_dataset_id':p['dataset'],'study_thresholds_path':str(threshold_path),'roi_mailbox_dir':str(mailbox),
      'viewer_v2_root':str(p['out'].parent),'viewer_project_id':project_id,'viewer_annotation_store':str(p['store']),'viewer_cache_root':str(p['cache']),
      'viewer_scenes':json.dumps(p['scenes']),'viewer_markers':json.dumps(p['markers']),
      'viewer_label_column':p['settings'].get('viewer_label_column','cellid'),'viewer_last_html':str(p['out']/'index.html'),
      'viewer_mask_sources_json':json.dumps({**json.loads(p['settings'].get('viewer_mask_sources_json','{}')),**{s:str(v['mask']) for s,v in p['sources'].items()}}),
      'viewer_channel_sources_json':json.dumps({**json.loads(p['settings'].get('viewer_channel_sources_json','{}')),**{s:{m:str(path) for m,path in v['channels'].items()} for s,v in p['sources'].items()}})}
    save_project_settings(p['root'],updates,on_update=config_changed)
    config=p['root']/project_config_filename();p['store'].mkdir(parents=True,exist_ok=True)
    project={'root':str(p['root']),'project_id':project_id,'config_file':config.name,
      'annotation_store':str(p['store']),'store_relative':p['store'].relative_to(p['root']).as_posix(),
      'thresholds_relative':threshold_path.relative_to(p['root']).as_posix(),'initial_thresholds':{},
      'mailbox_relative':mailbox.relative_to(p['root']).as_posix() if mailbox.is_relative_to(p['root']) else None,
      'measurements':p['measurements'],'measurement_note':p['export'].get('df','Numeric measurements from the DAS triplet.'),
      'figures':[]}
    if threshold_path.is_file():
        with threshold_path.open(encoding='utf-8-sig',newline='') as stream:
            reader=csv.DictReader(stream)
            if not reader.fieldnames or reader.fieldnames[0]!='Markers':raise ValueError('study threshold CSV requires Markers first')
            for row in reader:project['initial_thresholds'][row['Markers']]={s:float(v) for s,v in row.items() if s!='Markers' and v.strip()}
    figure_root=select_project_path(p['settings'].get('figure_folder',p['root']),'figure folder',must_exist=True,kind='directory')
    project['figures']=[str(path) for path in sorted(figure_root.glob('*.png'))]
    log('packaging separate applications')
    result=package_bundle(assets['out'],table_bundle=tables['out'],cache_root=p['cache'],out=p['out'],project=project)
    report={'project':str(p['root']),'config_file':str(config),'dataset':p['dataset'],'scenes':{s:len(ids) for s,ids in tables['index']['context']['scenes'].items()},
      'markers':p['markers'],'measurements':p['measurements'],'annotation_store':str(p['store']),'html':str(p['out']/'index.html'),
      'input_tables':{k:str(v) for k,v in p['paths'].items()},'source_assets':{s:{'mask':str(v['mask']),'channels':{m:str(path) for m,path in v['channels'].items()}} for s,v in p['sources'].items()}}
    atomic_write_json(p['out']/'project_build_report.json',report);log('complete: '+report['html'])
    return {**result,'project_report':report}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--project',required=True)
    for name in ('scene','marker'):parser.add_argument('--'+name,action='append')
    for name in ('dataset','out','store'):parser.add_argument('--'+name)
    parser.add_argument('--preflight',action='store_true');a=parser.parse_args(argv)
    kwargs=dict(scenes=a.scene,markers=a.marker,dataset=a.dataset,out=a.out,store=a.store)
    try:
        if a.preflight:
            p=project_inputs(a.project,**kwargs);print(json.dumps({'scenes':{s:len(v['labels']) for s,v in p['sources'].items()},'measurements':p['measurements'],'out':str(p['out'])}));return 0
        result=build_project(a.project,**kwargs);print(json.dumps({'ok':True,'out':result['out']}));return 0
    except (ValueError,OSError,KeyError) as exc:print(json.dumps({'ok':False,'error':str(exc)}));return 1


if __name__=='__main__':raise SystemExit(main())
