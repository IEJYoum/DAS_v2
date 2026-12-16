"""Central IDE launcher: edit settings below, then press Run.

Adapters translate source files to scene manifests. The shared engine consumes
only that contract. MODE: predict, prepare, train_test (fresh), tune_test (parent weights).
"""
import argparse
from copy import deepcopy
import json
import re
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pandas as pd

from CLASSIFIER import adapters, data, infer, report, run, summary, streaming
from CLASSIFIER.config import CONFIG
from CLASSIFIER.outputs import new_run_folder, write_json
from support import io_adapter as io
from support.project_config import load_project_settings, save_project_settings, select_project_path
from CLASSIFIER import project_controls, source_inputs, deployment

# USER SETTINGS: I/O locations, selections and run controls live here.
MODE = 'tune_test'               # 'prepare', 'predict', 'train_test', or 'tune_test'
DATASET = 'bcc'                  # 'bcc', 'ah08', or 'manifest'
# Locations (output root, checkpoint) come from PROJECT_ROOT/project_config.txt on
# Windows and project_config_posix.txt on Linux. Re-wire a setting by editing those
# files or pointing PROJECT_ROOT at another project folder; do not hard-code here.
PROJECT_ROOT = r'\\rdsdcw.ohsu.edu\Coussens-secure\Multiplex_IHC_studies\Isaac_Youm\CLASSIFIER_PROJECT'
INTERACTIVE_SETUP = False       # use shared use/change prompts when True
OUTPUT_ROOT = None              # fallback only when no project config supplies classifier_output_root
CHECKPOINT = None               # fallback only when no project config supplies classifier_checkpoint
EPOCHS = 10                     # full primary-training tile passes; replay is extra
TUNE_LR = 1e-4
REPLAY_FRACTION = 0.25          # share of training samples from old TRAIN ROIs
SPLIT_SEED = 7                 # saved allocation; do not change between comparisons
DEVICE = 'cpu'
PREDICT_SPLIT = 'test'
TRAIN_SETTINGS = {'steps': 500, 'batch_size': 2, 'validate_every': 125,
                  'target_um_per_px': 0.5, 'inference_tile_px': 256, 'inference_overlap': 64,
                  'bounded_memory': True}

_BCC_IMAGES = r'\\rdsdcw.ohsu.edu\Coussens-secure\Multiplex_IHC_studies\BCC\BCC_matched_TMAs_and_resections\Slides\Analyzing\Lung_Liver'
DATASETS = {
    'bcc': {
        'adapter': 'bcc',
        'discover_for_training': True,  # all CSV-matched ROIs; save splits, reserve half
        'image_root': _BCC_IMAGES,
        'mask_root': _BCC_IMAGES,
        'csv_root': r'\\rdsdcw.ohsu.edu\Coussens-secure\Multiplex_IHC_studies\BCC\BCC_matched_TMAs_and_resections\Slides\Analyzing\Liver_Lung_Project\Analysis\LiverLung_DBT_analysis\LiverLLung_DBT_CSV\Classified_CSV',
        # dsDNA follows the segmentation filename because some ROIs have two cycles.
        # Other markers have different cycle/channel assignments across slides;
        # select by marker identity and require exactly one match.
        'marker_patterns': {'DSDNA': '{slide}/Processed/{roi}/{nuclear_filename}',
                            **{m: '{slide}/Processed/{roi}/V*_' + m + '_{roi}.tif'
                               for m in ['CD45', 'CD3', 'PANCK']}},
        'mask_pattern': '{slide}/Processed/{roi}/label*_DSDNA_{roi}.tif',
        'csv_pattern': 'LiverLungBCCNuclei_{slide}{roi}.csv',
        'marker_groups': {'NUC': ['DSDNA'], 'IMMUNE': ['CD45', 'CD3'], 'EPI': ['PANCK']},
        'source_um_per_px': 0.5028,
        'resolution_note': 'MPP inferred from cycle-13 SVS; assumes registered ROI retains source pixel grid.',
        'scenes': [{'scene_id': '001127ROI01', 'slide': '001127', 'roi': 'ROI01', 'split': 'test'}],
    },
    'ah08': {
        'adapter': 'ah08',
        'image_root': r'\\rdsdcw.ohsu.edu\Coussens-secure\Multiplex_IHC_studies\AlexGuimaraes\D10\Slides\ColorDecon',
        'mask_root': r'\\rdsdcw.ohsu.edu\Coussens-secure\Multiplex_IHC_studies\AlexGuimaraes\D10\Slides\ColorDecon',
        'csv_root': r'\\rdsdcw.ohsu.edu\Coussens-secure\Multiplex_IHC_studies\AlexGuimaraes\D10\Analysis\IY\DAS\subset_001',
        'marker_patterns': {m: '{slide}/Processed/{roi}/V*_' + m + '_{roi}.tif*' for m in ['H2B', 'CD45', 'PANCK']},
        'mask_pattern': '{slide}/Processed/{roi}/label*.tif*',
        'csv_pattern': 'AH_08.1_obs - Copy.csv',
        'label_column': 'auto',
        'marker_groups': {'NUC': ['H2B'], 'IMMUNE': ['CD45'], 'EPI': ['PANCK']},
        'source_um_per_px': 0.5,
        'resolution_note': 'Provisional 0.5 um/px assumption inherited from original AH08 preparation.',
        'scenes': [{'scene_id': s + 'ROI01', 'slide': s, 'roi': 'ROI01', 'split': split}
                   for s, split in [('BTK153', 'train'), ('BTK162', 'val'), ('BTK172', 'test')]],
    },
    # Future DAS output bypasses disposable source adapters entirely.
    'manifest': {'adapter': 'manifest', 'manifest': r'D:\EDIT_ME\manifest.csv',
                 'marker_groups': {'NUC': ['H2B'], 'IMMUNE': ['CD45'], 'EPI': ['PANCK']}},
}


def project_default(key, fallback=None):
    """A classifier_* location from PROJECT_ROOT's config for this OS, else fallback."""
    if not PROJECT_ROOT:
        return fallback
    values, _ = load_project_settings(PROJECT_ROOT)
    return values.get(key, fallback)


def completed_run_checkpoint(output_root, name):
    """best.pt of the newest COMPLETE run named `name` under output_root.

    Lets one recipe chain steps: a later step loads an earlier step's model by
    run name instead of a timestamped folder. Failed or running runs are skipped.
    """
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', name):
        raise ValueError(f'run:{name} needs a plain run name')
    complete = []
    for folder in sorted(Path(output_root).glob(f'{name}_*')):
        stamp = folder.name[len(name)+1:]
        if not re.fullmatch(r'\d{8}_\d{6}_\d{6}(_\d+)?', stamp) or not (folder/'result.json').is_file():
            continue
        result = json.loads((folder/'result.json').read_text(encoding='utf-8'))
        if result.get('status') == 'complete' and result.get('checkpoint'):
            complete.append(folder/'results'/'best.pt')
    if not complete:
        raise ValueError(f'No complete run named {name} under {output_root}')
    if not complete[-1].is_file():
        raise ValueError(f'Run {complete[-1].parent.parent} is complete but has no results/best.pt')
    return str(complete[-1])


def main(mode=None, dataset=None, *, project_root=None, interactive=None, settings=None,
         output_root=None, checkpoint=None, base_dir=None, config_changed=None,
         input_fn=None, print_fn=None, sources=None, training=None, inference=None, run_name=None,
         tree_model=None):
    """Same standalone/DAS entry; explicit settings override project path defaults.

    tree_model (train_test, one classified_csv source): project store source labels onto
    the model's outputs, then write model_manifest.json and register it (CLASSIFIER/tree).
    """
    input_fn, print_fn = input_fn or io.iget, print_fn or io.iprint
    # Only an explicitly supplied project remembers this run's choices; the default
    # PROJECT_ROOT location files are hand-edited and read-only here.
    remember_locations = project_root is not None
    project_root = PROJECT_ROOT if project_root is None else project_root
    interactive = INTERACTIVE_SETUP if interactive is None else interactive
    def emit(*parts, **kwargs):
        print_fn(*parts)
    training, inference = project_controls.controls(training, inference)
    explicit_sources = sources is not None
    mode, dataset = mode or MODE, dataset or ('recipe' if explicit_sources else DATASET)
    if mode not in {'prepare', 'predict', 'train_test', 'tune_test'}:
        raise ValueError('MODE must be prepare, predict, train_test, or tune_test')
    predict_all_after = inference.get('predict_all_after_training', False)
    export_triplet = inference.get('export_triplet', False)
    if predict_all_after and mode not in {'train_test','tune_test'}:
        raise ValueError('predict_all_after_training requires train_test or tune_test')
    if export_triplet and (mode=='prepare' or mode in {'train_test','tune_test'} and not predict_all_after):
        raise ValueError('export_triplet requires predict, or training with predict_all_after_training')
    include_reserved = predict_all_after or mode=='predict' and inference.get('prediction_split')=='all'
    tree_spec = tree_info = None
    if tree_model is not None:
        if mode not in {'train_test', 'tune_test'} or not explicit_sources:
            raise ValueError('tree_model trains with mode train_test or tune_test and explicit sources')
        from CLASSIFIER.tree import training as tree_training
        tree_spec = tree_training.check_spec(tree_model, base_dir)
    if training.get('warm_start') and (mode != 'train_test' or not explicit_sources):
        raise ValueError('warm_start is for train_test with explicit sources (tune_test uses checkpoint)')
    if explicit_sources and settings is not None:
        raise ValueError('Supply sources or legacy settings, not both')
    inventory = []
    if explicit_sources:
        sources = project_controls.source_settings(sources, DATASETS)
        if mode in {'prepare','train_test','tune_test'} and any(s['adapter']=='images' for s in sources):
            raise ValueError('images adapter has no truth; use it with predict only')
        sources, inventory = source_inputs.preflight(sources, mode, base_dir, include_reserved=include_reserved)
        if mode=='predict':
            selected_sources = []
            for source in sources:
                if source['adapter']!='manifest' and inference.get('prediction_split',PREDICT_SPLIT)!='all':
                    source['scenes'] = [s for s in source['scenes'] if s['split']==inference.get('prediction_split',PREDICT_SPLIT)]
                    if not source['scenes']:
                        continue
                selected_sources.append(source)
            sources = selected_sources
            if not sources:
                raise ValueError('No source ROIs in the requested prediction split')
        if tree_spec is not None:
            sources, training, tree_info = tree_training.prepare(tree_spec, sources, training, emit)
        if dataset=='recipe':
            dataset = sources[0]['id'] if len(sources)==1 else 'mixed'
        settings = sources[0]
    if export_triplet:
        if not explicit_sources:
            raise ValueError('export_triplet requires explicit sources with a das_triplet adapter')
        deployment.validate_export_sources(sources)
    supplied_settings = settings is not None
    settings = deepcopy(settings if supplied_settings else DATASETS[dataset])
    values, origins = load_project_settings(project_root) if project_root else ({}, {})
    prefix = f'classifier_{dataset}_'
    for key in ('image_root', 'mask_root', 'csv_root', 'manifest'):
        if key not in settings:
            continue
        value = settings[key] if supplied_settings else values.get(prefix+key, settings[key])
        settings[key] = str(select_project_path(value, key, base_dir=base_dir, must_exist=True,
            kind='file' if key == 'manifest' else 'directory', interactive=interactive,
            input_fn=input_fn, print_fn=print_fn))
    for key in ('mask_pattern', 'csv_pattern', 'label_column'):
        if not supplied_settings and prefix+key in values:
            settings[key] = values[prefix+key]
    if not supplied_settings and prefix+'marker_patterns' in values:
        settings['marker_patterns'] = json.loads(values[prefix+'marker_patterns'])
    output_root = str(select_project_path(output_root if output_root is not None else values.get('classifier_output_root', OUTPUT_ROOT),
        'classifier output root', base_dir=base_dir, kind='directory', interactive=interactive,
        input_fn=input_fn, print_fn=print_fn))
    if run_name is not None and not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', str(run_name)):
        raise ValueError('run_name must be a plain name (letters, digits, _ . -)')
    if mode in {'predict', 'tune_test'} and isinstance(checkpoint, str) and checkpoint.startswith('run:'):
        checkpoint = completed_run_checkpoint(output_root, checkpoint[4:])
        emit(f'Checkpoint from completed run {checkpoint}')
    ancestors = None
    if training.get('warm_start'):
        if training['warm_start'].startswith('run:'):
            training['warm_start'] = completed_run_checkpoint(output_root, training['warm_start'][4:])
        training['warm_start'] = str(select_project_path(training['warm_start'], 'warm-start checkpoint',
            base_dir=base_dir, must_exist=True, kind='file', interactive=False, input_fn=input_fn, print_fn=print_fn))
        from CLASSIFIER.tree import catalogue as tree_catalogue
        from CLASSIFIER.tree.training import scenes_by_split
        ancestors = tree_catalogue.check_lineage(scenes_by_split(sources), training['warm_start'])
        emit(f"Warm start {training['warm_start']}: no split overlap with its lineage")
    if tree_model is not None and mode == 'tune_test':
        if not checkpoint:
            raise ValueError('A tuned tree model needs checkpoint (the parent model, e.g. run:NAME)')
        from CLASSIFIER.tree import catalogue as tree_catalogue
        from CLASSIFIER.tree.training import scenes_by_split
        ancestors = tree_catalogue.check_lineage(scenes_by_split(sources), str(checkpoint))
        emit(f"Tune parent {checkpoint}: no split overlap with its lineage")
    if mode in {'predict', 'tune_test'}:
        checkpoint = str(select_project_path(checkpoint if checkpoint is not None else values.get('classifier_checkpoint', CHECKPOINT),
            'classifier checkpoint', base_dir=base_dir, must_exist=True, kind='file',
            interactive=interactive, input_fn=input_fn, print_fn=print_fn))
    launch = dict(entrypoint=str(Path(sys.argv[0]).resolve()), argv=list(sys.argv),
                  working_directory=str(Path.cwd()), mode=mode, dataset=dataset,
                  configured_mode=MODE, configured_dataset=DATASET,
                  project_root=str(project_root) if project_root else None, config_origins=origins,
                  parent_checkpoint=checkpoint if mode in {'predict', 'tune_test'} else None,
                  epochs=training.get('epochs', EPOCHS) if mode in {'train_test', 'tune_test'} else None)
    emit(f"RUN: dataset={dataset} | mode={mode} | epochs={launch['epochs']}")
    emit(f"Parent checkpoint: {launch['parent_checkpoint'] or 'none; fresh model'}")
    emit(f"Image input: {settings.get('image_root', settings.get('manifest'))}")
    model = None
    if mode == 'predict':
        model, cfg = infer.load_checkpoint(checkpoint, training.get('device', DEVICE))
        if 'threads' in training:
            import torch
            torch.set_num_threads(training['threads'])
            cfg['threads'] = training['threads']
        if list(cfg['marker_groups']) != list(settings.get('marker_groups',cfg['marker_groups'])):
            raise ValueError('Checkpoint channel semantics/order differ from adapter inputs')
    else:
        cfg = deepcopy(CONFIG)
        cfg.update(TRAIN_SETTINGS)
        cfg.update(training)
        cfg['model'] = {**CONFIG['model'], **training.get('model', {})}
        cfg['epochs'] = training.get('epochs', EPOCHS)
        if mode == 'tune_test':
            if 'model' in training:
                raise ValueError('tune_test inherits the parent architecture; remove training.model')
            parent_model, parent = infer.load_checkpoint(checkpoint, training.get('device', DEVICE))
            del parent_model
            # Architecture and input scaling come from the parent, not defaults.
            if tree_spec is not None and list(parent['class_names']) != list(tree_spec['outputs']):
                raise ValueError(f"Tune parent classes {parent['class_names']} differ from tree_model.outputs "
                                 f"{tree_spec['outputs']}; tuning keeps the head, so they must match in order")
            for key in ('model', 'class_names'):
                cfg[key] = deepcopy(parent[key])
            cfg.update(deepcopy(data.preprocessing(parent)))
            cfg.update(initial_checkpoint=checkpoint, lr=training.get('lr', TUNE_LR))
    for key, value in inference.items():
        if key not in project_controls.WORKFLOW_KEYS:
            if mode in {'predict','tune_test'} and key=='target_um_per_px' and value!=cfg[key]:
                raise ValueError('Parent checkpoint fixes target_um_per_px; resample sources to that scale')
            cfg[key] = value
    prediction_split = inference.get('prediction_split', PREDICT_SPLIT)
    groups = deepcopy(settings.get('marker_groups', cfg['marker_groups']))
    if explicit_sources:
        for source in sources[1:]:
            if list(source.get('marker_groups',groups)) != list(groups):
                raise ValueError('All sources must share ordered semantic input groups')
            groups = {key:list(dict.fromkeys(groups[key]+source.get('marker_groups',groups)[key])) for key in groups}
    cfg.update(marker_groups=groups, device=training.get('device', DEVICE), output_root=output_root,
               evaluation_scope='source', bounded_memory=True)
    if mode == 'train_test':
        cfg['model'].update(input_channels=len(groups), class_count=len(cfg['class_names']))
    if tree_spec is not None:
        cfg['tree_model'] = tree_spec
    tile, overlap = cfg['inference_tile_px'], cfg['inference_overlap']
    if tile % 2**cfg['model']['depth'] or not 0 <= overlap < tile:
        raise ValueError('Inference tile must match model divisor; overlap must be smaller than tile')
    if not set(cfg.get('report_classes') or []) <= set(cfg['class_names']):
        raise ValueError(f"report_classes {cfg['report_classes']} are not all model classes {cfg['class_names']}")
    for source in (sources if explicit_sources else []):
        if source.get('label_mode') == 'literal':
            stray = {v for v in source['label_mapping'].values() if v is not None} - set(cfg['class_names'])
            if stray:
                raise ValueError(f"Source {source['id']} maps labels to non-model classes: {sorted(stray)}")
    if not explicit_sources and mode in {'train_test', 'tune_test'} and settings['adapter'] != 'manifest' and not settings.get('discover_for_training'):
        if {s['split'] for s in settings['scenes']} != {'train', 'val', 'test'}:
            raise ValueError('train_test requires separate train, val, and test source ROIs')
    old = None
    if not explicit_sources and mode in {'tune_test', 'prepare'} and dataset == 'bcc' and training.get('replay_fraction',REPLAY_FRACTION):
        old = deepcopy(DATASETS['ah08'])
        for key in ('image_root', 'mask_root', 'csv_root'):
            old[key] = str(select_project_path(values.get('classifier_ah08_'+key, old[key]), key,
                base_dir=base_dir, must_exist=True, kind='directory', interactive=interactive,
                input_fn=input_fn, print_fn=print_fn))
        old['scenes'] = [{**s, 'dataset_role': 'replay'} for s in old['scenes'] if s['split'] == 'train']
    out = new_run_folder(output_root, prefix=f'{run_name}_' if run_name else f'{dataset}_{mode}_')
    emit(f'Output: {out}')
    (out / 'launch_context.json').write_text(json.dumps(launch, indent=2), encoding='utf-8')
    write_json(out/'workflow_settings.json', inference)
    (out / 'input_settings.json').write_text(json.dumps(settings, indent=2), encoding='utf-8')
    if tree_spec is not None:
        tree_training.write_projection(tree_spec, tree_info, out)
    if explicit_sources:
        (out / 'source_settings.json').write_text(json.dumps(sources, indent=2), encoding='utf-8')
        pd.DataFrame(inventory).to_csv(out/'source_inventory.csv',index=False)
        pd.DataFrame(inventory).to_csv(out/'roi_splits.csv',index=False)
    cfg.update(output_dir=str(out), run_type=mode)
    if mode not in {'train_test', 'tune_test'}:
        cfg['steps'] = 0
        cfg['epochs'] = None
    if mode == 'predict':
        cfg.update(source_checkpoint=checkpoint, report_source_run=str(Path(checkpoint).parent))
    (out / 'config.json').write_text(json.dumps(cfg, indent=2), encoding='utf-8')
    summary.write_debug_summary(out, status='running', phase='adapting source inputs')
    result = dict(status='running', mode=mode, run_directory=str(out), checkpoint=None,
                  predictions=None, metrics=None, verification=None,
                  source_checkpoint=checkpoint if mode in {'predict','tune_test'} else None,
                  config=str(out/'config.json'), recipe=None)
    write_json(out/'result.json',result)
    def complete(**products):
        for key in ('checkpoint','predictions','metrics','verification','deployment_predictions','deployment_metrics'):
            filename = products.get(key)
            if filename and not Path(filename).is_file():
                raise RuntimeError(f'Classifier completed without {key}: {filename}')
        if products.get('verification'):
            if not json.loads(Path(products['verification']).read_text(encoding='utf-8')).get('passed'):
                raise RuntimeError('Saved model/export verification did not pass')
        result.update(status='complete', **products)
        write_json(out/'result.json',result)
        summary.write_debug_summary(out, status='complete', phase='requested workflow complete')
        from support.shared_utils import append_artifact_manifest_row
        append_artifact_manifest_row(out, {'producer':'classifier', 'kind':'classifier_result',
            'status':'complete', 'path':str(out/'result.json'), 'mode':mode})
        return out
    def discover_source(source, directory):
        source['target_um_per_px'] = cfg['target_um_per_px']
        source['scenes'] = adapters.discover_bcc(source, directory, seed=training.get('seed',SPLIT_SEED),
                                                log=emit, include_reserved=include_reserved)
        if explicit_sources:
            assigned = pd.read_csv(directory/'roi_splits.csv')
            paths = pd.read_csv(directory/'source_inventory.csv')
            extra = [c for c in paths if c=='scene_id' or c not in assigned]
            joined = assigned.merge(paths[extra],on='scene_id',validate='one_to_one')
            joined['dataset'] = source['id']
            inventory.extend(joined.to_dict('records'))
            role = source.get('dataset_role','primary')
            source['scenes'] = [{**s,'dataset_role':role} for s in source['scenes']
                                if role!='replay' or s['split']=='train']
    stored = {}
    if cfg.get('cache_dir'):
        from CLASSIFIER.plane_store import PlaneStore
        from support.path_compat import resolve_native_path
        stored = dict(store=PlaneStore(resolve_native_path(cfg['cache_dir'])),
                      normalization=data.normalization(cfg))
    try:
        if mode != 'predict' and settings.get('discover_for_training'):
            discover_source(settings,out)
            (out / 'input_settings.json').write_text(json.dumps(settings, indent=2), encoding='utf-8')
        manifest = adapters.stage(settings, out / 'dataset', cfg['target_um_per_px'],
                                  training=mode in {'prepare', 'train_test', 'tune_test'},
                                  tile_px=cfg['inference_tile_px'], overlap=cfg['inference_overlap'], print_fn=print_fn,
                                  namespace=settings['id'] if explicit_sources and settings['adapter']!='manifest' else None,
                                  **stored)
        if explicit_sources:
            manifests = [manifest]
            sources[0] = settings
            for source in sources[1:]:
                if mode != 'predict' and source.get('discover_for_training'):
                    source_folder = out / ('inventory_'+source['id'])
                    source_folder.mkdir()
                    discover_source(source,source_folder)
                manifests.append(adapters.stage(source, out/('dataset_'+source['id']), cfg['target_um_per_px'],
                    training=mode in {'prepare','train_test','tune_test'}, tile_px=cfg['inference_tile_px'],
                    overlap=cfg['inference_overlap'], print_fn=print_fn,
                    namespace=source['id'] if source['adapter']!='manifest' else None, **stored))
            manifest = source_inputs.combine(manifests, out/'combined_manifest.csv')
            source_inputs.validate_inventory(inventory)
            pd.DataFrame(inventory).to_csv(out/'source_inventory.csv',index=False)
            pd.DataFrame(inventory).to_csv(out/'roi_splits.csv',index=False)
            (out/'source_settings.json').write_text(json.dumps(sources,indent=2),encoding='utf-8')
        if stored:
            emit(f"Plane store {stored['store'].root}: {stored['store'].hits} planes reused, "
                 f"{stored['store'].misses} computed")
        if old is not None:
            old_manifest = adapters.stage(old, out / 'old_training_dataset', cfg['target_um_per_px'],
                                         training=True, tile_px=cfg['inference_tile_px'], overlap=cfg['inference_overlap'], print_fn=print_fn)
            tables = []
            for source in (manifest, old_manifest):
                table = data.read_manifest(source)
                table['scene_json'] = [str((source.parent / p).resolve()) for p in table.scene_json]
                tables.append(table)
            manifest = out / 'combined_manifest.csv'
            pd.concat(tables, ignore_index=True).to_csv(manifest, index=False)
            data.read_manifest(manifest)
            cfg['marker_groups'] = {group: list(dict.fromkeys(settings['marker_groups'][group] + old['marker_groups'][group]))
                                    for group in settings['marker_groups']}
            cfg['replay_fraction'] = training.get('replay_fraction',REPLAY_FRACTION)
        cfg['manifest'] = str(manifest)
        if remember_locations and not explicit_sources:
            updates = {prefix+k: str(settings[k]) for k in ('image_root','mask_root','csv_root','manifest','mask_pattern','csv_pattern','label_column') if k in settings}
            updates.update(classifier_output_root=output_root)
            if 'marker_patterns' in settings:
                updates[prefix+'marker_patterns'] = json.dumps(settings['marker_patterns'])
            if old is not None:
                updates.update({'classifier_ah08_'+key: old[key] for key in ('image_root','mask_root','csv_root')})
            if checkpoint:
                updates['classifier_checkpoint'] = checkpoint
            save_project_settings(project_root, updates, on_update=config_changed)
        elif remember_locations:
            updates = {'classifier_output_root':output_root}
            if checkpoint:
                updates['classifier_checkpoint'] = checkpoint
            for source in sources:
                if source.get('preset'):
                    updates.update({f'classifier_{source["preset"]}_{key}':source[key]
                        for key in ('image_root','mask_root','csv_root','manifest') if key in source})
            save_project_settings(project_root,updates,on_update=config_changed)
        (out / 'config.json').write_text(json.dumps(cfg, indent=2), encoding='utf-8')
        if mode in {'train_test', 'tune_test'}:
            selected = data.read_manifest(manifest)
            if not {'train', 'val', 'test'} <= set(selected.split):
                raise ValueError('Training requires train, val and test ROIs')
            engine_cfg = {k: v for k, v in cfg.items() if k in CONFIG}
            engine_cfg['output_dir'] = str(out / 'results')
            run.main(cfg=engine_cfg, print_fn=print_fn)
            extra_products = {}
            if predict_all_after:
                summary.write_debug_summary(out, status='running', phase='whole-dataset deployment from selected checkpoint')
                engine = json.loads((out/'results'/'config.json').read_text(encoding='utf-8'))
                extra_products = deployment.predict_all_from_cache(Path(engine['normalized_cache']),
                    out/'results'/'best.pt', cfg, out/'deployment',
                    reports=inference.get('deployment_reports',False), log=emit)
                if export_triplet:
                    extra_products['triplet_exports'] = deployment.export_triplets(
                        extra_products['deployment_predictions'], sources, out/'das_exports',
                        checkpoint=out/'results'/'best.pt', log=emit)
            if tree_spec is not None:
                engine = json.loads((out/'results'/'config.json').read_text(encoding='utf-8'))
                extra_products['model_manifest'] = str(tree_training.finish(
                    tree_spec, tree_info, out, engine, sources, ancestors or {'train': [], 'val': [], 'test': []}, emit))
            if cfg.get('cache_dir'):
                cache = Path(json.loads((out/'results'/'config.json').read_text(encoding='utf-8'))['normalized_cache'])
                import shutil
                shutil.rmtree(cache.parent)
                emit(f'Removed local normalized cache {cache.parent} (derived data; the run succeeded)')
            summary.write_debug_summary(out, status='complete', phase='training/test complete; see results/debug_summary.txt')
            return complete(checkpoint=str(out/'results'/'best.pt'),
                predictions=str(out/'results'/'test'/'predictions.csv'), metrics=str(out/'results'/'test_metrics.json'),
                verification=str(out/'results'/'verification.json'), **extra_products)
        selection = data.read_manifest(manifest)
        if mode == 'predict' and prediction_split!='all':
            selection = selection.loc[selection.split.eq(prediction_split)]
            if selection.empty:
                raise ValueError(f'No {prediction_split} ROIs in manifest')
        if mode == 'prepare':
            statistics = []
            for row in selection.itertuples(index=False):
                emit(f'Inspect source ROI: {row.scene_id}')
                scene = data.prepare_scene(manifest.parent / row.scene_json, cfg)
                statistics.extend(scene['stats'])
                # A few previews suffice; still validate every selected ROI.
                if len(statistics) <= cfg['debug_scenes'] * len(scene['stats']):
                    report.write_debug(scene, scene, None, out / 'previews', cfg['class_names'],
                                       title=f'Prepared | {row.scene_id}', max_panel_px=cfg['preview_max_px'])
                del scene
            pd.DataFrame(statistics).to_csv(out / 'normalization.csv', index=False)
            summary.write_debug_summary(out, status='complete', phase='all inputs checked; no training')
            return complete()
        if mode == 'predict':
            cfg['epochs'] = None
            selected_split = None if prediction_split=='all' else prediction_split
            records = streaming.cache_manifest(manifest, cfg, out / 'normalized_cache', split=selected_split,
                                                training=False, log=emit)
            scenes = streaming.Scenes(records, cfg, selected_split, whole_sources=True)
            reports = inference.get('deployment_reports', prediction_split!='all')
            metrics = streaming.evaluate(model, scenes, cfg, out / 'test', render=reports, galleries=reports, log=emit)
            run.copy_bytes(out / 'test' / 'predictions.csv', out / 'predictions.csv')
            if settings['adapter'] == 'bcc':
                metrics['proxy_macro_f1'] = sum(metrics['per_class'][c]['f1'] for c in ['IMMUNE', 'EPI']) / 2
                metrics['interpretation'] = 'Agreement with workflow proxy labels including other cells; not independently verified truth.'
            if metrics['labelled_cells']==0:
                metrics.update(scored=False, accuracy=None, macro_f1=None,
                               interpretation='Unscored: predictions have no supplied truth labels.')
            else:
                metrics['scored'] = True
            if cfg.get('report_classes'):
                metrics['reporting'] = report.reporting_metrics(metrics, cfg['report_classes'])
            if prediction_split=='all':
                metrics.update(scope='all_configured_rois', independent_test=False,
                    interpretation='All configured ROIs, preserving original splits; pooled scores are not an independent test.')
            (out / 'metrics.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
            extra_products = {}
            if export_triplet:
                extra_products['triplet_exports'] = deployment.export_triplets(out/'predictions.csv',
                    sources, out/'das_exports', checkpoint=checkpoint, log=emit)
            summary.write_debug_summary(out, status='complete', phase='forward pass complete; no training')
            return complete(checkpoint=checkpoint, predictions=str(out/'predictions.csv'), metrics=str(out/'metrics.json'),
                            **extra_products)
    except BaseException as exc:
        result.update(status='interrupted' if isinstance(exc,(KeyboardInterrupt,io.UserAbortError)) else 'failed', error=str(exc))
        write_json(out/'result.json',result)
        summary.write_debug_summary(out, status='failed', phase=mode, error=str(exc))
        raise
    return out


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['prepare', 'predict', 'train_test', 'tune_test'])
    parser.add_argument('--dataset', choices=list(DATASETS))
    parser.add_argument('--project', default=PROJECT_ROOT, help='read/write shared project filepath defaults')
    parser.add_argument('--interactive', action='store_true', default=INTERACTIVE_SETUP, help='routed use/change setup')
    parser.add_argument('--output-root')
    parser.add_argument('--checkpoint')
    parser.add_argument('--base-dir', help='explicit anchor for relative input paths; default is cwd')
    parser.add_argument('--request', help='JSON object with mode/sources/training/inference/output_root/checkpoint')
    args = parser.parse_args()
    if args.request:
        request = json.loads(Path(args.request).read_text(encoding='utf-8-sig'))
        return main(project_root=args.project, base_dir=args.base_dir, **request)
    main(args.mode, args.dataset, project_root=args.project, interactive=args.interactive,
         output_root=args.output_root, checkpoint=args.checkpoint, base_dir=args.base_dir)


if __name__ == '__main__':
    cli()
