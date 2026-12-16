"""Tree forward pass: resolve -> lock -> stage -> per-scene routed inference -> scores + debug.

Per scene, markers are normalized once; each chosen model builds its own superstains from
the panel, predicts the whole scene (tiled), aggregates to cells, and keeps its call only
for cells routed to its applies_to population. Hard argmax at every node, no floor.
Truth (when supplied) is joined after prediction and never affects routing.
"""
from copy import deepcopy
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from CLASSIFIER import adapters, data, infer, project_controls, report, source_inputs
from CLASSIFIER.outputs import new_run_folder
from CLASSIFIER.tree import catalogue as cat
from CLASSIFIER.tree.populations import IN, OUT, UNKNOWN, Populations, read_label_map
from CLASSIFIER.tree.training import populations_path
from support.cell_reporting import COLORS, class_legend, metrics_from_confusion, write_classification_images, write_confusion_matrix
from support.path_compat import resolve_native_path

REQUEST_KEYS = {'sources', 'label_map', 'populations', 'catalogue', 'use_status', 'panel', 'output_root',
                'run_name', 'inference', 'dry_run'}
INFERENCE_KEYS = {'prediction_split', 'device', 'threads', 'inference_tile_px', 'inference_overlap', 'debug_scenes',
                  'cache_dir'}


def main(request, *, base_dir=None, print_fn=print):
    request = deepcopy(request)
    unknown = set(request) - REQUEST_KEYS
    if unknown or not {'sources', 'catalogue', 'panel', 'output_root'} <= set(request):
        raise ValueError(f'Tree request keys: sources, catalogue, panel, output_root required; optional '
                         f'{sorted(REQUEST_KEYS)}; unknown {sorted(unknown)}')
    inference = {'prediction_split': 'test', 'device': 'cpu', 'threads': 2, 'inference_tile_px': 256,
                 'inference_overlap': 64, 'debug_scenes': 2, **request.get('inference', {})}
    if set(inference) - INFERENCE_KEYS:
        raise ValueError(f'Unknown tree inference keys: {sorted(set(inference) - INFERENCE_KEYS)}')
    panel = request['panel']
    if set(panel) - {'superstains', 'pin', 'exclude_models', 'route'} or 'NUC' not in panel.get('superstains', {}):
        raise ValueError('panel keys: superstains (with NUC), pin, exclude_models')
    populations = Populations(populations_path(request.get('populations'), base_dir))
    catalogue = resolve_native_path(request['catalogue'], base_dir=base_dir, must_exist=True, kind='directory')
    statuses = request.get('use_status', ['active'])
    models = cat.load_catalogue(catalogue, set(statuses))
    if len(request['sources']) != 1:
        raise ValueError('Tree forward takes exactly one source per run (one graph per run)')
    source = deepcopy(request['sources'][0])
    graph = cat.resolve(models, panel, list(source.get('marker_patterns', {})), populations)
    if not graph['nodes']:
        raise ValueError(f'No applicable model for CELL; considered: {graph["rejected"]}')
    labelled = source.get('adapter') == 'classified_csv'
    label_map = None
    if labelled:
        if not request.get('label_map'):
            raise ValueError('A labelled source needs label_map (source_label -> population) for scoring')
        request['label_map'] = str(resolve_native_path(request['label_map'], base_dir=base_dir, must_exist=True, kind='file'))
        label_map = read_label_map(request['label_map'], populations)
        source.update(label_mode='literal', label_mapping=label_map)
    elif source.get('adapter') != 'images':
        raise ValueError('Tree forward sources: classified_csv (scored) or images (unscored)')
    if source.get('marker_groups') not in (None, panel['superstains']):
        raise ValueError('Source marker_groups differ from the panel; the panel defines the superstains')
    source['marker_groups'] = {s: m for s, m in panel['superstains'].items()
                               if s == 'NUC' or s not in graph['superstains_unused']}
    source['marker_patterns'] = {m: source['marker_patterns'][m] for m in graph['markers_used']}

    run_name = request.get('run_name', 'tree')
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', run_name):
        raise ValueError('run_name must be a plain name')
    out = new_run_folder(request['output_root'], prefix=f'{run_name}_')
    print_fn(f'Tree output: {out}')
    (out / 'request.json').write_text(json.dumps(request, indent=2), encoding='utf-8')
    (out / 'dry_run.txt').write_text(cat.dry_run_text(graph, panel), encoding='utf-8')
    cat.write_tree_png(graph, out / 'tree.png')
    cat.write_panel_table(graph, out / 'tree_panel')
    print_fn(cat.dry_run_text(graph, panel))
    sources = project_controls.source_settings([source], {})
    sources, inventory = source_inputs.preflight(sources, 'predict', base_dir)
    source = sources[0]
    split = inference['prediction_split']
    source['scenes'] = [s for s in source['scenes'] if split == 'all' or s['split'] == split]
    if not source['scenes']:
        raise ValueError(f'No {split} scenes in the source')
    lock = {'graph': graph, 'panel': panel, 'catalogue': str(catalogue), 'use_status': statuses,
            'populations': {'path': str(populations.path), 'version': populations.version, 'sha256': populations.sha256},
            'label_map': ({'path': request['label_map'], 'sha256': cat.sha256(request['label_map'])} if labelled else None),
            'labels_csv': ({'path': source['labels_csv'], 'sha256': cat.sha256(source['labels_csv'])} if labelled else None),
            'split_file': ({'path': source['split_file'], 'sha256': cat.sha256(source['split_file'])}
                           if source.get('split_file') else None),
            'scenes': [{'scene_id': s['scene_id'], 'split': s['split']} for s in source['scenes']],
            'inference': inference, **cat.code_commit()}
    (out / 'run_lock.json').write_text(json.dumps(lock, indent=2), encoding='utf-8')
    if request.get('dry_run'):
        return out
    pre = graph['preprocessing']
    stored = {}
    if inference.get('cache_dir'):
        from CLASSIFIER.plane_store import PlaneStore
        stored = dict(store=PlaneStore(resolve_native_path(inference['cache_dir'])),
                      normalization=data.normalization(pre))
    manifest = adapters.stage(source, out / 'dataset', pre['target_um_per_px'], training=False,
                              tile_px=inference['inference_tile_px'], overlap=inference['inference_overlap'],
                              print_fn=print_fn, namespace=source['id'], **stored)
    if stored:
        print_fn(f"Plane store {stored['store'].root}: {stored['store'].hits} planes reused, {stored['store'].misses} computed")
    import torch
    torch.set_num_threads(inference['threads'])
    loaded = {}
    for node in graph['nodes']:
        model, cfg = infer.load_checkpoint(node['checkpoint'], inference['device'])
        loaded[node['model_id']] = model
    torch.set_num_threads(inference['threads'])
    table = data.read_manifest(manifest)
    tables, features = [], []
    for ordinal, row in enumerate(table.itertuples(index=False)):
        print_fn(f'Tree forward ROI {ordinal + 1}/{len(table)}: {row.scene_id}')
        draw = ordinal < inference['debug_scenes']
        cells, means = forward_scene(Path(manifest).parent / row.scene_json, graph, loaded, pre, inference,
                                     populations, out / 'debug' if draw else None, print_fn)
        tables.append(cells)
        features.append(means)
    cells = pd.concat(tables, ignore_index=True)
    cells.to_csv(out / 'predictions.csv', index=False, encoding='utf-8-sig')
    write_das_triplet(cells, pd.concat(features, ignore_index=True), out / 'das_triplet', run_name, pre, print_fn)
    if labelled:
        metrics = score(cells, graph, populations, models, out)
        (out / 'metrics.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
        (out / 'report.txt').write_text(report_text(metrics, graph), encoding='utf-8')
        cat.write_tree_png(graph, out / 'tree_scored.png', scores=metrics)
        cat.write_panel_table(graph, out / 'tree_panel_scored', scores=metrics)
        print_fn(report_text(metrics, graph))
    print_fn(f'Tree forward complete: {out}')
    return out


def truth_outputs(concepts, outputs, populations):
    """Index of the single output each truth concept falls in; -1 when not exactly one."""
    result = np.full(len(concepts), -1, np.int64)
    for i, concept in enumerate(concepts):
        if isinstance(concept, str):
            hits = [j for j, o in enumerate(outputs) if populations.relation(concept, o) == IN]
            if len(hits) > 1:
                raise ValueError(f'Outputs {outputs} overlap for truth {concept}')
            if hits:
                result[i] = hits[0]
    return result


def forward_scene(scene_json, graph, loaded, pre, inference, populations, debug_dir, print_fn):
    markers, scaled, mask, labels, meta, stats = data.normalize_scene(scene_json, pre)
    del markers
    ids = np.unique(mask)
    ids = ids[ids > 0]
    cells = pd.DataFrame({'cell_id': ids, 'population': 'CELL', 'path': '', 'path_length': 0, 'path_score': 1.0})
    cells = cells.set_index('cell_id')

    def apply_routes():
        for route in graph.get('routes', []):
            moved = cells.population.eq(route['from'])
            cells.loc[moved, 'population'] = route['to']
            cells.loc[moved, 'path'] = cells.loc[moved, 'path'] + f" > route:{route['to']}"
    for node in graph['nodes']:
        apply_routes()
        routed = cells.index[cells.population.eq(node['applies_to'])]
        if not len(routed):
            print_fn(f"  {node['model_id']}: no cells routed to {node['applies_to']}; skipped")
            continue
        x, channels = data.build_superstains(scaled, node['composition'])
        probabilities = infer.predict_scene(loaded[node['model_id']], x, inference['device'],
                                            inference['inference_tile_px'], inference['inference_overlap'])
        calls = infer.aggregate_cells(probabilities, mask, node['class_names']).set_index('cell_id').loc[routed]
        outputs = np.asarray(node['outputs'])
        winners = np.asarray([node['class_names'].index(c) for c in calls.predicted_class])
        chosen = outputs[winners]
        probs = calls[[f'prob_{c}' for c in node['class_names']]].to_numpy()
        for j, output in enumerate(node['outputs']):
            cells.loc[routed, f"p|{node['model_id']}|{output}"] = probs[:, j]
        cells.loc[routed, node['task']] = chosen
        cells.loc[routed, 'population'] = chosen
        cells.loc[routed, 'path'] = cells.loc[routed, 'path'] + [f" > {node['model_id']}:{c}" for c in chosen]
        cells.loc[routed, 'path_length'] += 1
        cells.loc[routed, 'path_score'] *= probs[np.arange(len(routed)), winners]
        print_fn(f"  {node['model_id']} ({node['applies_to']}, {len(routed):,} cells): "
                 + ', '.join(f'{o} {int((chosen == o).sum()):,}' for o in node['outputs']))
        if debug_dir is not None:
            draw_node(node, x, channels, mask, routed, winners, labels, meta, populations, debug_dir)
        del probabilities, x
    apply_routes()
    stops = {leaf['population']: leaf['stop_reason'] for leaf in graph['leaves']}
    final = set(cells.population)
    if final - set(stops):
        raise AssertionError(f'Cells ended on non-leaf populations {sorted(final - set(stops))}')
    cells['stop_reason'] = cells.population.map(stops)
    cells['status'] = 'predicted'
    cells['artifact_qc'] = 'not_run'
    cells['path'] = cells.path.str.removeprefix(' > ')
    unvalidated = {n['model_id'] for n in graph['nodes'] if not n['validated_composition']}
    cells['unvalidated_on_path'] = [';'.join(s.split(':')[0] for s in path.split(' > ') if s.split(':')[0] in unvalidated)
                                    for path in cells.path]
    cells = cells.reset_index()
    truth = labels.rename(columns={'class': 'truth_population'})[['cell_id', 'truth_population']]
    cells = cells.merge(truth, on='cell_id', how='left', validate='one_to_one')
    cells.insert(0, 'scene_id', meta['scene_id'])
    cells.insert(1, 'original_scene_id', meta.get('original_scene_id', meta['scene_id']))
    cells.insert(2, 'split', meta['split'])
    means = cell_features(ids, scaled, mask, meta)
    if not np.array_equal(means.cell_id.to_numpy(), cells.cell_id.to_numpy()):
        raise AssertionError('Feature rows and call rows are not aligned by cell_id')
    cells['source_mask'] = meta['source_mask']
    return cells, means


def cell_features(ids, scaled, mask, meta):
    """Mean normalized intensity per marker (working grid) and centroids on the SOURCE mask grid
    (the grid of the raw images and masks a DAS viewer shows); one row per id, in id order."""
    inverse = np.searchsorted(ids, mask.ravel())
    inside = mask.ravel() > 0
    index, counts = inverse[inside], np.bincount(inverse[inside], minlength=len(ids))
    means = pd.DataFrame({'cell_id': ids, 'pixel_count': counts})
    for name, plane in scaled.items():
        means[name] = np.bincount(index, np.asarray(plane).ravel()[inside], len(ids)) / counts
    source = data.read_plane(meta['source_mask'])
    flat = source.ravel()
    keep = np.isin(flat, ids)
    present = np.unique(flat[keep])
    if len(present) != len(ids):
        raise ValueError(f"{meta['scene_id']}: {len(ids) - len(present)} working-grid cells absent from {meta['source_mask']}")
    where = np.searchsorted(ids, flat[keep])
    rows, cols = np.divmod(np.flatnonzero(keep), source.shape[1])
    source_counts = np.bincount(where, minlength=len(ids))
    means['DAPI_X'] = np.bincount(where, cols, len(ids)) / source_counts
    means['DAPI_Y'] = np.bincount(where, rows, len(ids)) / source_counts
    means['source_pixel_count'] = source_counts
    return means


def rewrite_triplet(run_dir, print_fn=print):
    """Re-export das_triplet of a finished tree run from predictions.csv and its staged dataset
    (no inference). The old das_triplet folder is moved aside to das_triplet_old_<n>."""
    run_dir = Path(run_dir)
    request = json.loads((run_dir / 'request.json').read_text(encoding='utf-8'))
    lock = json.loads((run_dir / 'run_lock.json').read_text(encoding='utf-8'))
    pre = lock['graph']['preprocessing']
    cells = pd.read_csv(run_dir / 'predictions.csv', dtype={'original_scene_id': str, 'scene_id': str})
    table = data.read_manifest(run_dir / 'dataset' / 'manifest.csv')
    parts, features = [], []
    for row in table.itertuples(index=False):
        print_fn(f'Features for {row.scene_id}')
        markers, scaled, mask, labels, meta, stats = data.normalize_scene(run_dir / 'dataset' / row.scene_json, pre)
        del markers
        part = cells.loc[cells.scene_id.eq(row.scene_id)].sort_values('cell_id').reset_index(drop=True)
        ids = np.unique(mask)
        ids = ids[ids > 0]
        if not np.array_equal(part.cell_id.to_numpy(), ids):
            raise ValueError(f'{row.scene_id}: predictions.csv cells differ from the staged mask')
        part['source_mask'] = meta['source_mask']
        parts.append(part)
        features.append(cell_features(ids, scaled, mask, meta))
    target = run_dir / 'das_triplet'
    if target.exists():
        n = 1
        while (run_dir / f'das_triplet_old_{n}').exists():
            n += 1
        target.rename(run_dir / f'das_triplet_old_{n}')
    write_das_triplet(pd.concat(parts, ignore_index=True), pd.concat(features, ignore_index=True), target,
                      request.get('run_name', 'tree'), pre, print_fn)
    return target


NOT_ROUTED = 'not routed'


def write_das_triplet(cells, means, folder, stem, pre, print_fn):
    """DAS (df, obs, dfxy) for the viewer and analysis machinery; written with DAS's save_triplet.

    Index <slide_scene>_<cellid>. obs holds discrete labels only, as strings with no blanks:
    slide_scene, cellid, split, predicted_class (final population), predicted_<task> per model
    ('not routed' where the cell never reached that model), predicted_path, predicted_stop_reason,
    unvalidated_on_path ('none'), truth_population ('unlabelled'). df holds numbers: per-marker mean
    of the NORMALIZED plane (<marker>_Cell_Intensity_Average; 0-1 per-ROI percentile scaling, not raw),
    pixel counts, path_score, path_length and prob_<model>_<class> for every node (0 where the cell
    never reached that model). dfxy: DAPI_X/DAPI_Y centroids in pixels of the source mask grid.
    """
    from controler import save_triplet
    index = (cells.original_scene_id.astype(str) + '_' + cells.cell_id.astype(str)).rename(None)
    if index.duplicated().any():
        raise ValueError('slide_scene_cellid is not unique across the exported scenes')
    prob_columns = [c for c in cells if c.startswith('p|')]
    tasks = [c for c in cells if c not in {'scene_id', 'original_scene_id', 'split', 'cell_id', 'population', 'path',
             'path_length', 'path_score', 'stop_reason', 'status', 'artifact_qc', 'unvalidated_on_path',
             'truth_population', 'source_mask'} and c not in prob_columns]
    obs = pd.DataFrame({'slide_scene': cells.original_scene_id.astype(str), 'cellid': cells.cell_id.astype(str),
                        'split': cells.split.astype(str), 'predicted_class': cells.population.astype(str)})
    for task in tasks:
        obs[f'predicted_{task}'] = cells[task].fillna(NOT_ROUTED).astype(str)
    obs['predicted_path'] = cells.path.astype(str)
    obs['predicted_stop_reason'] = cells.stop_reason.astype(str)
    obs['unvalidated_on_path'] = cells.unvalidated_on_path.replace('', 'none').astype(str)
    obs['truth_population'] = cells.truth_population.fillna('unlabelled').astype(str)
    obs.index = index
    markers = [c for c in means if c not in {'cell_id', 'DAPI_X', 'DAPI_Y', 'pixel_count', 'source_pixel_count'}]
    df = means[markers].rename(columns={m: f'{m}_Cell_Intensity_Average' for m in markers})
    df['pixel_count_working_grid'] = means.pixel_count.to_numpy()
    df['pixel_count'] = means.source_pixel_count.to_numpy()
    df['path_score'] = cells.path_score.to_numpy()
    df['path_length'] = cells.path_length.to_numpy()
    for column in prob_columns:
        _, model, output = column.split('|')
        df[f'prob_{model}_{output}'] = cells[column].fillna(0.0).to_numpy()
    df.index = index
    dfxy = means[['DAPI_X', 'DAPI_Y']].set_axis(index)
    for name, table in (('obs', obs), ('df', df), ('dfxy', dfxy)):
        if table.isna().any().any():
            raise AssertionError(f'{name} has blanks: {table.columns[table.isna().any()].tolist()}')
    files = save_triplet(Path(folder), stem, df, obs, dfxy)
    masks = cells.groupby('original_scene_id').source_mask.first().to_dict()
    (Path(folder) / 'export.json').write_text(json.dumps({
        'stem': stem, 'rows': len(obs), 'files': {k: str(v) for k, v in files.items()},
        'source_masks': masks,
        'coordinates': 'DAPI_X/DAPI_Y: centroid in pixels of the source mask (same grid as the raw images)',
        'df': ('<marker>_Cell_Intensity_Average = mean normalized (0-1, per-ROI percentile-scaled) intensity, '
               'not raw; prob_<model>_<class> = that model\'s probability, 0 where the cell never reached it; '
               'path_score, path_length, pixel counts'),
        'obs': ('discrete labels only: predicted_class, predicted_<task> (not routed where unreached), '
                'predicted_path, predicted_stop_reason, unvalidated_on_path, truth_population, split')},
        indent=2), encoding='utf-8')
    print_fn(f'DAS triplet: {folder} ({len(obs):,} cells, stem {stem})')


def draw_node(node, x, channels, mask, routed, winners, labels, meta, populations, debug_dir):
    """Numbered DAS images for one node: cells routed here only (parent errors not shown)."""
    lut_pred = np.full(int(mask.max()) + 1, -1, np.int64)
    lut_pred[np.asarray(routed)] = winners
    truth = labels.set_index('cell_id').reindex(np.asarray(routed))['class'].to_numpy()
    in_scope = np.asarray([isinstance(t, str) and populations.relation(t, node['applies_to']) == IN for t in truth])
    lut_truth = np.full(int(mask.max()) + 1, -1, np.int64)
    lut_truth[np.asarray(routed)[in_scope]] = truth_outputs(truth[in_scope], node['outputs'], populations)
    from CLASSIFIER.report import composite, stain_legend
    write_classification_images(composite(x, channels), mask, lut_pred[mask], lut_truth[mask],
        debug_dir / node['task'], scene_id=meta['scene_id'], truth_name=f"labels projected to {node['task']}",
        prediction_name=f"{node['model_id']} (cells routed to {node['applies_to']})",
        colors=COLORS, legend=class_legend(node['outputs']), stain_note=stain_legend(channels, node['composition']),
        outline_image=composite(x, channels, nuclear=False))


def supported_metrics(confusion, names, predicted):
    """Macro-F1 over classes with truth support; calls into unsupported classes listed apart."""
    metrics = metrics_from_confusion(confusion, names, predicted)
    supported = [n for n in names if metrics['per_class'][n]['support']]
    metrics['macro_f1'] = float(np.mean([metrics['per_class'][n]['f1'] for n in supported])) if supported else None
    metrics['macro_over'] = supported
    support = sum(metrics['per_class'][n]['support'] for n in supported)
    metrics['weighted_f1'] = (float(sum(metrics['per_class'][n]['f1'] * metrics['per_class'][n]['support']
                                        for n in supported) / support) if support else None)
    metrics['calls_into_classes_without_truth'] = {n: int(np.asarray(confusion)[:, names.index(n)].sum())
                                                   for n in names if n not in supported}
    return metrics


def label_compatible(labelled, populations):
    """Label-compatible accuracy over every labelled cell, coarse labels included.

    A call is wrong only where it contradicts what the label affirms (populations.compatible).
    Gating 'other' labels mean "not resolved", so resolving such a cell further is not counted
    against the call here (F1 still counts it). labelled: truth_population and population columns.
    """
    ok = np.asarray([populations.compatible(t, c) for t, c in zip(labelled.truth_population, labelled.population)],
                    dtype=bool)
    resolved = (labelled.truth_population.isin(list(populations.not_affirmative))
                & labelled.population.ne(labelled.truth_population) & ok)
    return {'populations': populations.version, 'labelled_cells': int(len(labelled)), 'compatible': int(ok.sum()),
            'fraction': float(ok.mean()) if len(labelled) else None,
            'incompatible_by_label': {k: int(v) for k, v in labelled.loc[~ok].groupby('truth_population').size().items()},
            'resolved_further_than_label': [
                {'truth_population': t, 'population': c, 'cells': int(n)}
                for (t, c), n in labelled.loc[resolved].groupby(['truth_population', 'population']).size().items()]}


def compatible_lines(compat):
    lines = [f"LABEL-COMPATIBLE ACCURACY: {compat['fraction']:.4f} of {compat['labelled_cells']:,} labelled cells "
             f"({compat['populations']}; coarse labels included; a call is wrong only where it contradicts what the "
             "label affirms; 'other' labels affirm only their parent)"]
    lines += [f"  label {r['truth_population']} -> called {r['population']}: {r['cells']:,} (resolved further than "
              'the label: F1 counts these wrong, this score does not)' for r in compat['resolved_further_than_label']]
    return lines


def score(cells, graph, populations, models, out):
    """Tree benchmark on final populations, per-node diagnostics, first-error attribution."""
    leaves = [l['population'] for l in graph['leaves']]
    labelled = cells.loc[cells.truth_population.notna()].copy()
    truth_leaf, kind = [], []
    for concept in labelled.truth_population:
        relations = [populations.relation(concept, leaf) for leaf in leaves]
        hits = [leaf for leaf, r in zip(leaves, relations) if r == IN]
        if len(hits) > 1:
            raise AssertionError(f'Leaves overlap for truth {concept}: {hits}')
        truth_leaf.append(hits[0] if hits else None)
        kind.append('scored' if hits else 'truth coarser than the tree' if UNKNOWN in relations
                    else 'truth outside every leaf')
    labelled['truth_leaf'], labelled['scoring'] = truth_leaf, kind
    scored = labelled.loc[labelled.scoring.eq('scored')]
    confusion = np.zeros((len(leaves), len(leaves)), np.int64)
    np.add.at(confusion, (scored.truth_leaf.map(leaves.index).to_numpy(), scored.population.map(leaves.index).to_numpy()), 1)
    tree = supported_metrics(confusion, leaves, len(cells))
    tree['not_scored'] = labelled.scoring.value_counts().drop('scored', errors='ignore').to_dict()
    tree['label_compatible'] = label_compatible(labelled, populations)
    tree['not_scored_by_truth'] = labelled.loc[~labelled.scoring.eq('scored')].groupby(
        ['scoring', 'truth_population']).size().rename('cells').reset_index().to_dict('records')
    write_confusion_matrix(tree, out / 'tree_confusion_matrix.png', truth_name='label projected to tree leaves',
                           prediction_name='tree final population', title='Tree benchmark: final population vs label')
    nodes = {}
    for node in graph['nodes']:
        routed = labelled.loc[labelled[node['task']].notna()] if node['task'] in labelled else labelled.iloc[:0]
        scope = np.asarray([populations.relation(t, node['applies_to']) for t in routed.truth_population])
        target = truth_outputs(routed.truth_population.to_numpy(), node['outputs'], populations)
        usable = (scope == IN) & (target >= 0)
        matrix = np.zeros((len(node['outputs']),) * 2, np.int64)
        np.add.at(matrix, (target[usable], routed.loc[usable, node['task']].map(node['outputs'].index).to_numpy()), 1)
        entry = supported_metrics(matrix, node['outputs'], int(len(routed)))
        entry.update(routed_labelled_cells=int(len(routed)), parent_errors_routed_here=int((scope == OUT).sum()),
                     truth_too_coarse_here=int(((scope == IN) & (target < 0)).sum() + (scope == UNKNOWN).sum()),
                     model_benchmark=models[node['model_id']]['metrics'],
                     validated_composition=node['validated_composition'])
        write_confusion_matrix(entry, out / f"node_{node['model_id']}_confusion_matrix.png",
                               truth_name=f"label projected to {node['task']}",
                               prediction_name=node['model_id'],
                               title=f"{node['model_id']}: cells routed to {node['applies_to']} whose label is in it")
        nodes[node['model_id']] = entry
    first_error = {}
    for concept, path in scored.loc[scored.truth_leaf.ne(scored.population), ['truth_population', 'path']].itertuples(index=False):
        blame = 'undetermined'
        for step in path.split(' > '):
            model_id, output = step.rsplit(':', 1)
            if populations.relation(concept, output) == OUT:
                blame = model_id
                break
        first_error[blame] = first_error.get(blame, 0) + 1
    labelled[['scene_id', 'cell_id', 'truth_population', 'truth_leaf', 'scoring', 'population', 'path']].to_csv(
        out / 'scored_cells.csv', index=False)
    return {'tree': tree, 'nodes': nodes, 'first_error_by_node': first_error,
            'path_score_quantiles': cells.path_score.quantile([.05, .25, .5, .75, .95]).round(4).to_dict()}


def fmt(value):
    return 'n/a' if value is None else f'{value:.3f}'


def report_text(metrics, graph):
    tree = metrics['tree']
    lines = ['TREE BENCHMARK (final population vs label projected to the tree leaves)',
             f"cells predicted={tree['predicted_cells']:,}; scored={tree['labelled_cells']:,}; "
             f"PER CELL: accuracy={tree['accuracy']:.4f}; cell-weighted F1={tree['weighted_f1']:.4f}",
             f"per class (each leaf equal): macro-F1={tree['macro_f1']:.4f} over {len(tree['macro_over'])} leaves with labels",
             f"calls into leaves without labels: {tree['calls_into_classes_without_truth'] or 'none'}",
             f"labelled cells not scored: {tree['not_scored'] or 'none'}"]
    if tree.get('label_compatible'):
        lines += compatible_lines(tree['label_compatible'])
    for leaf, values in tree['per_class'].items():
        lines.append(f"  {leaf}: support={values['support']:,}; precision={values['precision']:.3f}; "
                     f"recall={values['recall']:.3f}; F1={values['f1']:.3f}")
    lines += ['', 'FIRST NODE THAT WENT WRONG (wrong final populations):',
              *[f'  {k}: {v:,}' for k, v in sorted(metrics['first_error_by_node'].items(), key=lambda kv: -kv[1])], '',
              'PER NODE (cells routed here whose label lies in applies_to; parent errors excluded)']
    for node in graph['nodes']:
        entry = metrics['nodes'][node['model_id']]
        bench = entry['model_benchmark']
        lines.append(f"  {node['model_id']} [{node['applies_to']} -> {' | '.join(node['outputs'])}]"
                     f"{'' if entry['validated_composition'] else ' UNVALIDATED composition'}: "
                     f"in-tree macro-F1={fmt(entry['macro_f1'])} on {entry['labelled_cells']:,} cells; "
                     f"parent errors routed here={entry['parent_errors_routed_here']:,}; "
                     f"too coarse={entry['truth_too_coarse_here']:,}; "
                     f"model benchmark macro-F1={fmt(bench['macro_f1'])}")
    lines += ['', f"path_score quantiles: {metrics['path_score_quantiles']}"]
    return '\n'.join(lines) + '\n'


def recipe_step(state, sources=None, catalogue=None, panel=None, output_root=None, run_name=None,
                label_map=None, populations=None, use_status=None, inference=None, dry_run=None):
    """home.classifier_tree: the same request as --request, bound from a recipe row."""
    from support import io_adapter as io
    from support import recipe_v0 as recipe
    request = {}
    for name, value in [('sources', sources), ('catalogue', catalogue), ('panel', panel), ('output_root', output_root),
                        ('run_name', run_name), ('label_map', label_map), ('populations', populations),
                        ('use_status', use_status), ('inference', inference), ('dry_run', dry_run)]:
        if value is not None or name in {'sources', 'catalogue', 'panel', 'output_root'}:
            request[name] = recipe.ask(name, value)
    if recipe.collecting():
        return state
    out = main(request, base_dir=state.data_folder, print_fn=io.iprint)
    owner = recipe.current_step()
    if owner is not None:
        owner.outputs.extend(str(out / name) for name in ('run_lock.json', 'predictions.csv', 'report.txt')
                             if (out / name).is_file())
    return out


def cli():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request', required=True, help='JSON tree request (see REQUEST_KEYS)')
    parser.add_argument('--base-dir')
    args = parser.parse_args()
    main(json.loads(Path(args.request).read_text(encoding='utf-8-sig')), base_dir=args.base_dir)


if __name__ == '__main__':
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    cli()
