"""Model manifests, the catalogue folder, split lineage and deterministic tree resolution.

A catalogue is a folder of <model_id>.json manifests (one per trained model). Models know
nothing about each other; the resolver assembles a tree from the catalogue, a project
panel (superstain -> markers) and pins. Every inconsistency stops (plan v0.2, P-3).
"""
import hashlib
import json
import subprocess
from pathlib import Path

import pandas as pd

from CLASSIFIER.data import preprocessing
from support.path_compat import resolve_native_path

SCHEMA = 1
ROOT_POPULATION = 'CELL'


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def code_commit():
    repo = Path(__file__).resolve().parents[2]
    head = subprocess.run(['git', '-C', str(repo), 'rev-parse', 'HEAD'], capture_output=True, text=True)
    dirty = subprocess.run(['git', '-C', str(repo), 'status', '--porcelain', '--', 'CLASSIFIER', 'support'],
                           capture_output=True, text=True)
    return {'commit': head.stdout.strip() or None, 'uncommitted_changes': bool(dirty.stdout.strip())}


# ---------------------------------------------------------------- split lineage
def run_scenes(checkpoint):
    """{split: [staged scene IDs]} of the run that produced a checkpoint, plus its ancestors'.

    Identity is the staged scene ID (<source id>__<scene>), not image content: the same
    images staged under another source id are not recognized.
    """
    folder = Path(checkpoint).parent
    manifest = folder.parent / 'model_manifest.json'
    if manifest.is_file():
        entry = json.loads(manifest.read_text(encoding='utf-8'))
        return entry['provenance']['scenes'], entry['provenance']['ancestor_scenes']
    table = pd.read_csv(folder / 'manifest.csv')
    own = {s: sorted(table.loc[table.split.eq(s), 'scene_id']) for s in ('train', 'val', 'test')}
    cfg = json.loads((folder / 'config.json').read_text(encoding='utf-8'))
    if cfg.get('warm_start') or cfg.get('initial_checkpoint'):
        raise ValueError(f'{checkpoint}: base of a base without a model manifest; lineage unknown')
    return own, {'train': [], 'val': [], 'test': []}


def check_lineage(own, base_checkpoint):
    """Stop when this run's training scenes were the base lineage's test scenes, or vice versa."""
    base_own, base_ancestors = run_scenes(base_checkpoint)
    ancestors = {s: sorted(set(base_own[s]) | set(base_ancestors[s])) for s in ('train', 'val', 'test')}
    fitted = set(own['train']) | set(own['val'])
    seen = set(ancestors['train']) | set(ancestors['val'])
    problems = {'training scenes that were base-lineage test scenes': sorted(fitted & set(ancestors['test'])),
                'test scenes the base lineage trained or validated on': sorted(set(own['test']) & seen)}
    if any(problems.values()):
        raise ValueError(f'Split overlap with warm-start lineage {base_checkpoint}: {problems}')
    return ancestors


# ---------------------------------------------------------------- manifests
def build_manifest(run_dir, cfg, *, spec, sources, scenes, ancestors, projection, populations):
    """Manifest of one completed tree-model training run (results/ holds the engine output)."""
    run_dir = Path(run_dir)
    checkpoint = run_dir / 'results' / 'best.pt'
    metrics = json.loads((run_dir / 'results' / 'test_metrics.json').read_text(encoding='utf-8'))
    source = sources[0]
    return {
        'schema': SCHEMA, 'model_id': spec['id'], 'status': 'candidate', 'task': spec['task'],
        'applies_to': spec['applies_to'], 'outputs': list(spec['outputs']), 'class_names': list(cfg['class_names']),
        'inputs': list(cfg['marker_groups']),
        'training_compositions': [{'source': s['id'], 'superstains': s['marker_groups']} for s in sources],
        'populations': {'path': str(populations.path), 'version': populations.version, 'sha256': populations.sha256},
        'label_projection': {'label_map': spec['label_map'],
                             'label_map_sha256': ({k: sha256(v) for k, v in spec['label_map'].items()}
                                                  if isinstance(spec['label_map'], dict) else sha256(spec['label_map'])),
                             'exclude': spec.get('exclude', {}), 'outputs_formed_by': projection,
                             'table': str(run_dir / 'label_projection.csv')},
        'preprocessing': preprocessing(cfg)
                         | {'resampling': 'bilinear intensity, nearest-neighbour mask, before normalization',
                            'marker_drop': cfg['marker_drop'], 'gain_jitter': cfg['gain_jitter']},
        'architecture': cfg['model'],
        'checkpoint': {'path': str(checkpoint), 'sha256': sha256(checkpoint)},
        'provenance': {'run_directory': str(run_dir), **code_commit(),
                       'labels_csv': {'path': source['labels_csv'], 'sha256': sha256(source['labels_csv'])},
                       'split_file': ({'path': source['split_file'], 'sha256': sha256(source['split_file'])}
                                      if source.get('split_file') else None),
                       'scenes': scenes, 'ancestor_scenes': ancestors,
                       'warm_start': ({'path': cfg['warm_start'], 'sha256': cfg['warm_start_sha256'],
                                       'transfer_log': str(run_dir / 'results' / 'warm_start_transfer.json')}
                                      if cfg.get('warm_start') else None),
                       'tuned_from': ({'path': str(cfg['initial_checkpoint']), 'sha256': sha256(cfg['initial_checkpoint'])}
                                      if cfg.get('initial_checkpoint') else None)},
        'metrics': {'scope': 'model benchmark: test split, cells whose true population is applies_to',
                    'path': str(run_dir / 'results' / 'test_metrics.json'),
                    'macro_f1': metrics['macro_f1'], 'accuracy': metrics['accuracy'],
                    'per_class': metrics['per_class']},
    }


def manifest_for_checkpoint(checkpoint, *, model_id, task, applies_to, outputs, source_id, note):
    """Manifest for a checkpoint trained before tree models (e.g. the Pan-M pilot).

    outputs: population per checkpoint class, in class order (UNCLASSIFIED ->
    NOT_IMMUNE_NOT_EPI). There was no label projection; the note says how labels were made.
    """
    import torch
    checkpoint = resolve_native_path(checkpoint, must_exist=True, kind='file')
    cfg = torch.load(checkpoint, map_location='cpu', weights_only=True)['config']
    if len(outputs) != len(cfg['class_names']):
        raise ValueError(f"outputs {outputs} do not align with checkpoint classes {cfg['class_names']}")
    scenes, ancestors = run_scenes(checkpoint)
    metrics_path = checkpoint.parent / 'test_metrics.json'
    metrics = json.loads(metrics_path.read_text(encoding='utf-8')) if metrics_path.is_file() else {}
    return {
        'schema': SCHEMA, 'model_id': model_id, 'status': 'candidate', 'task': task, 'applies_to': applies_to,
        'outputs': list(outputs), 'class_names': list(cfg['class_names']), 'inputs': list(cfg['marker_groups']),
        'training_compositions': [{'source': source_id, 'superstains': cfg['marker_groups']}],
        'populations': None, 'label_projection': {'note': note},
        'preprocessing': preprocessing(cfg)
                         | {'marker_drop': cfg['marker_drop'], 'gain_jitter': cfg['gain_jitter']},
        'architecture': cfg['model'],
        'checkpoint': {'path': str(checkpoint), 'sha256': sha256(checkpoint)},
        'provenance': {'run_directory': str(checkpoint.parent.parent), 'registered_from_existing_checkpoint': True,
                       'scenes': scenes, 'ancestor_scenes': ancestors, 'warm_start': None},
        'metrics': {'scope': 'run test metrics' if metrics else 'not recorded by the run',
                    'path': str(metrics_path) if metrics else None, 'macro_f1': metrics.get('macro_f1'),
                    'accuracy': metrics.get('accuracy'), 'per_class': metrics.get('per_class')},
    }


def register(manifest, catalogue):
    """Add a manifest to the catalogue folder; an existing model_id stops (bump the version)."""
    catalogue = Path(catalogue)
    catalogue.mkdir(parents=True, exist_ok=True)
    target = catalogue / f"{manifest['model_id']}.json"
    if target.exists():
        raise ValueError(f'Catalogue already holds {target}; bump the model id or remove that entry')
    target.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    return target


def load_catalogue(catalogue, statuses):
    """All manifests, each cross-checked against its checkpoint (hash, classes, inputs)."""
    import torch
    models = {}
    for path in sorted(Path(catalogue).glob('*.json')):
        entry = json.loads(path.read_text(encoding='utf-8'))
        if entry.get('schema') != SCHEMA or entry['model_id'] != path.stem:
            raise ValueError(f'{path}: schema {entry.get("schema")} / model_id {entry.get("model_id")} mismatch')
        if entry['status'] not in {'candidate', 'active', 'inactive'}:
            raise ValueError(f'{path}: unknown status {entry["status"]}')
        if entry['status'] not in statuses:
            continue
        checkpoint = resolve_native_path(entry['checkpoint']['path'], must_exist=True, kind='file')
        if sha256(checkpoint) != entry['checkpoint']['sha256']:
            raise ValueError(f'{path}: checkpoint hash differs from the manifest')
        cfg = torch.load(checkpoint, map_location='cpu', weights_only=True)['config']
        if (list(cfg['class_names']) != entry['class_names'] or list(cfg['marker_groups']) != entry['inputs']
                or len(entry['outputs']) != len(entry['class_names'])):
            raise ValueError(f'{path}: manifest classes/inputs disagree with the checkpoint config')
        entry['checkpoint']['resolved'] = str(checkpoint)
        models[entry['model_id']] = entry
    return models


# ---------------------------------------------------------------- resolution
def resolve(models, panel, available_markers, populations):
    """Deterministic tree from CELL down. Returns the graph dict used by the run lock.

    panel: superstains {name: [markers]}, pin {population: model_id}, exclude_models [ids],
    route {population: descendant}: send every cell of a population straight to one of its
    descendants with no model (e.g. LYMPHOID -> T_B where the panel has no NK/plasma stain and
    those cells are left in an immune-other class upstream). Recorded in graph['routes'].
    """
    superstains, pins = panel['superstains'], dict(panel.get('pin', {}))
    routes = dict(panel.get('route', {}))
    for source, target in routes.items():
        if not (populations.known(source) and populations.known(target)) or target not in populations.parent \
                or source == target or populations.relation(target, source) != 'in':
            raise ValueError(f'Route {source} -> {target}: the target must be a positive population inside the source')
    routed_via = {}
    excluded = set(panel.get('exclude_models', []))
    missing = {s: sorted(set(m) - set(available_markers)) for s, m in superstains.items()
               if set(m) - set(available_markers)}
    if missing:
        raise ValueError(f'Panel maps markers the source does not supply: {missing}')
    empty = [s for s, m in superstains.items() if not m]
    if empty:
        raise ValueError(f'Superstains with no markers: {empty}; remove them from the panel')
    unknown = (set(pins.values()) | excluded) - set(models)
    if unknown:
        raise ValueError(f'Pins/exclusions name models not in the catalogue (or not in use_status): {sorted(unknown)}')
    for model_id, entry in models.items():
        for name in [entry['applies_to'], *entry['outputs']]:
            if not populations.known(name):
                raise ValueError(f'{model_id}: unknown population {name}')
    nodes, rejected, leaves, established, route_log = [], [], [], {}, []
    queue = [(ROOT_POPULATION, None)]
    while queue:
        population, parent = queue.pop(0)
        if population in established:
            raise ValueError(f'Population {population} established twice ({established[population]} and {parent})')
        established[population] = parent
        candidates = [m for m in models.values() if m['applies_to'] == population]
        if population in routes:
            target = routes.pop(population)
            for model in candidates:
                rejected.append((population, model['model_id'], f'panel routes {population} to {target}'))
            route_log.append({'from': population, 'to': target, 'parent_model': parent})
            routed_via[target] = population
            queue.append((target, parent))
            continue
        usable = []
        for model in candidates:
            lacking = [s for s in model['inputs'] if s not in superstains]
            if model['model_id'] in excluded:
                rejected.append((population, model['model_id'], 'excluded by the panel'))
            elif lacking:
                rejected.append((population, model['model_id'], f'panel lacks superstains {lacking}'))
            else:
                usable.append(model)
        chosen, reason = None, None
        if population in pins:
            chosen = models[pins.pop(population)]
            if chosen not in usable:
                raise ValueError(f'Pinned {chosen["model_id"]} for {population} is not applicable here')
            reason = 'pinned'
        elif len(usable) == 1:
            chosen, reason = usable[0], 'only applicable model'
        elif usable:
            inputs = {m['model_id']: set(m['inputs']) for m in usable}
            wide = [m for m in usable if all(inputs[m['model_id']] > inputs[o['model_id']]
                                             for o in usable if o is not m)]
            if len(wide) != 1:
                raise ValueError(f'{population}: several applicable models {sorted(inputs)}; pin one in the panel')
            chosen, reason = wide[0], 'inputs are a strict superset of the alternatives'
        for model in usable:
            if model is not chosen:
                rejected.append((population, model['model_id'], f'not chosen ({reason})'))
        if chosen is None:
            leaves.append({'population': population, 'parent_model': parent,
                           'stop_reason': 'no applicable model' if candidates else 'no model for population'})
            continue
        nodes.append({'model_id': chosen['model_id'], 'applies_to': population, 'parent_model': parent,
                      'via_route': routed_via.get(population),
                      'task': chosen['task'], 'reason': reason, 'inputs': chosen['inputs'],
                      'outputs': chosen['outputs'], 'class_names': chosen['class_names'],
                      'composition': {s: superstains[s] for s in chosen['inputs']},
                      'validated_composition': any(
                          all(sorted(c['superstains'].get(s, [])) == sorted(superstains[s]) for s in chosen['inputs'])
                          for c in chosen['training_compositions']),
                      'checkpoint': chosen['checkpoint']['resolved'],
                      'checkpoint_sha256': chosen['checkpoint']['sha256'],
                      'preprocessing': preprocessing(chosen['preprocessing'])})
        for output in chosen['outputs']:
            if output in populations.non_cell:
                leaves.append({'population': output, 'parent_model': chosen['model_id'], 'stop_reason': 'non-cell output'})
            else:
                queue.append((output, chosen['model_id']))
    if pins:
        raise ValueError(f'Pins for populations the tree never establishes: {pins}')
    if routes:
        raise ValueError(f'Routes for populations the tree never establishes: {routes}')
    tasks = {}
    for node in nodes:
        if node['task'] in tasks and sorted(tasks[node['task']]) != sorted(node['outputs']):
            raise ValueError(f"Task column {node['task']} written by models with different outputs")
        tasks[node['task']] = node['outputs']
    settings = {json.dumps(n['preprocessing'], sort_keys=True) for n in nodes}
    if len(settings) != 1:
        raise ValueError(f'Chosen models disagree on preprocessing: {settings}')
    used = sorted({m for n in nodes for s in n['inputs'] for m in superstains[s]})
    return {'nodes': nodes, 'leaves': leaves, 'rejected': rejected, 'routes': route_log,
            'preprocessing': nodes[0]['preprocessing'],
            'markers_used': used, 'markers_unused': sorted(set(available_markers) - set(used)),
            'superstains_unused': sorted(set(superstains) - {s for n in nodes for s in n['inputs']})}


def dry_run_text(graph, panel):
    lines = ['TREE RESOLUTION (dry run)', '', 'Panel superstains:']
    lines += [f'  {s} = {m}' for s, m in panel['superstains'].items()]
    lines += ['', 'Chosen models (population -> model: outputs):']
    for n in graph['nodes']:
        flag = 'validated composition' if n['validated_composition'] else 'UNVALIDATED composition'
        lines.append(f"  {n['applies_to']} -> {n['model_id']} [{n['task']}] ({n['reason']}; {flag}): "
                     f"{' | '.join(n['outputs'])}   inputs {n['inputs']}")
    lines += ['', 'Routes (no model; every cell of the population goes to the target):']
    lines += [f"  {r['from']} -> {r['to']}" for r in graph.get('routes', [])] or ['  none']
    lines += ['', 'Leaves:'] + [f"  {l['population']} ({l['stop_reason']})" for l in graph['leaves']]
    lines += ['', 'Models considered and not used:'] + ([f'  {p}: {m} - {r}' for p, m, r in graph['rejected']] or ['  none'])
    lines += ['', f"Markers used: {graph['markers_used']}", f"Markers supplied but unused: {graph['markers_unused']}",
              f"Superstains defined but unused: {graph['superstains_unused']}"]
    return '\n'.join(lines) + '\n'


SCORE_KEY = ('MODEL ALONE: per-model test macro-F1 on cells whose true label lies in its population (as trained)\n'
             'IN TREE: same model on the cells the tree routed to it; parent errors excluded\n'
             'END TO END (leaves): final call vs label, simulated deployment; parent errors count')


def write_tree_png(graph, path, scores=None):
    """Boxes per model node, leaves below. With scores (forward.score output) each box is annotated.

    Laid out in inches from each box's text size, so the figure is only as wide as the text needs.
    """
    import textwrap
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    font, char_in, line_in, gap_x, gap_y = 14, 0.118, 0.27, 0.35, 0.9
    children = {}
    for n in graph['nodes']:
        children.setdefault(n['parent_model'], []).append(('model', n))
    for l in graph['leaves']:
        children.setdefault(l['parent_model'], []).append(('leaf', l))

    def wrap_name(name, width=18):
        """Long population names wrap after underscores."""
        if len(name) <= width:
            return name
        return '\n'.join(line.replace(' ', '') for line in textwrap.wrap(name.replace('_', '_ '), width))

    def label(kind, item):
        if kind == 'model':
            flag = '' if item['validated_composition'] else '\nUNVALIDATED'
            outputs = textwrap.wrap(' | '.join(item['outputs']), 40, break_on_hyphens=False)
            text = f"{item['model_id']}\n{item['applies_to']} ->\n" + '\n'.join(outputs) + flag
            if item.get('via_route'):
                text = f"(all {item['via_route']} routed to {item['applies_to']})\n" + text
            text += ''.join(f"\n{s}: {'+'.join(m)}" for s, m in item['composition'].items())
            if scores is not None:
                node = scores['nodes'][item['model_id']]
                alone = node['model_benchmark']['macro_f1']
                text += (f"\nmodel alone F1 {'n/a' if alone is None else f'{alone:.2f}'}"
                         f" | in tree F1 {node['macro_f1']:.2f}")
            return text
        text = wrap_name(item['population']) + ('' if item['stop_reason'] == 'no model for population'
                                                else f"\n({item['stop_reason']})")
        if scores is not None and item['population'] in scores['tree']['per_class']:
            values = scores['tree']['per_class'][item['population']]
            text += f"\nend-to-end F1 {values['f1']:.2f}\nn={values['support']:,}"
        return text

    def size(text):
        lines = text.split('\n')
        return char_in * max(map(len, lines)) + 0.3, line_in * len(lines) + 0.25

    def key_of(kind, item):
        return item['model_id'] if kind == 'model' else ('leaf', item['population'])

    boxes, depth_height = {}, {}

    def measure(kind, item, depth):
        """Subtree width in inches: the wider of the own box and the children side by side."""
        text = label(kind, item)
        w, h = size(text)
        depth_height[depth] = max(depth_height.get(depth, 0), h)
        kids = children.get(item['model_id'], []) if kind == 'model' else []
        widths = [measure(k, i, depth + 1) for k, i in kids]
        span = max(w, sum(widths) + gap_x * (len(kids) - 1)) if kids else w
        boxes[key_of(kind, item)] = dict(kind=kind, item=item, text=text, depth=depth, span=span, kids=kids)
        return span

    def place(kind, item, left):
        box = boxes[key_of(kind, item)]
        spans = [boxes[key_of(k, i)]['span'] for k, i in box['kids']]
        cursor = left + (box['span'] - (sum(spans) + gap_x * max(len(spans) - 1, 0))) / 2
        for (k, i), span in zip(box['kids'], spans):
            place(k, i, cursor)
            cursor += span + gap_x
        box['x'] = left + box['span'] / 2

    roots = children.get(None, [])
    total = sum(measure(k, i, 0) for k, i in roots) + gap_x * (len(roots) - 1)
    left = 0
    for k, i in roots:
        place(k, i, left)
        left += boxes[key_of(k, i)]['span'] + gap_x
    level_y, y = {}, 0
    for depth in sorted(depth_height):
        level_y[depth] = y - depth_height[depth] / 2
        y -= depth_height[depth] + gap_y
    title = 'Resolved tree: model boxes (applies_to -> outputs); white boxes are leaves'
    if scores is not None:
        tree = scores['tree']
        weighted = tree.get('weighted_f1')
        title += (f"\nEND TO END overall, per cell: accuracy {tree['accuracy']:.3f}"
                  + (f", cell-weighted F1 {weighted:.3f}" if weighted is not None else '')
                  + f" on {tree['labelled_cells']:,} cells (each leaf equal: macro-F1 {tree['macro_f1']:.3f}"
                  f" over {len(tree['macro_over'])} leaves)\n" + SCORE_KEY)
    title_in = 0.3 * (title.count('\n') + 1) + 0.3
    width, height = max(total, 12) + 0.4, -(y + gap_y) + title_in + 0.4
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(-0.2, width - 0.2)
    ax.set_ylim(y + gap_y - 0.2, title_in + 0.2)
    ax.set_axis_off()
    for box in boxes.values():
        x, yy = box['x'], level_y[box['depth']]
        parent = box['item']['parent_model']
        if parent is not None:
            ax.plot([boxes[parent]['x'], x], [level_y[boxes[parent]['depth']], yy], color='0.6', lw=1.2, zorder=1)
        style = dict(fc='#dfe9f5', ec='#30507a') if box['kind'] == 'model' else dict(fc='white', ec='0.5')
        ax.text(x, yy, box['text'], ha='center', va='center', fontsize=font, zorder=2,
                bbox=dict(boxstyle='round', **style))
    ax.text(0, title_in, title, ha='left', va='top', fontsize=16)
    fig.savefig(path, dpi=100)
    plt.close(fig)
    return path


def panel_table(graph, scores=None):
    """One row per (model, superstain): the tree as a table. Colour is the display hue in that model's debug images."""
    from CLASSIFIER.report import stain_hues
    rows = []
    for depth_node in graph['nodes']:
        hues = stain_hues(depth_node['inputs'])
        node_scores = scores['nodes'][depth_node['model_id']] if scores is not None else None
        for s in depth_node['inputs']:
            row = {'model': depth_node['model_id'], 'applies_to': depth_node['applies_to'],
                   'outputs': ' | '.join(depth_node['outputs']), 'superstain': s,
                   'colour': 'white' if s == 'NUC' else hues[s][0], 'markers': '+'.join(depth_node['composition'][s])}
            if node_scores is not None:
                alone = node_scores['model_benchmark']['macro_f1']
                row['model_alone_f1'] = None if alone is None else round(alone, 3)
                row['in_tree_f1'] = round(node_scores['macro_f1'], 3)
            rows.append(row)
    return pd.DataFrame(rows)


def write_panel_table(graph, stem, scores=None):
    """<stem>.csv (agents) and <stem>.png (humans): which markers make which superstain in which model."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    table = panel_table(graph, scores)
    stem = Path(stem)
    table.to_csv(stem.with_suffix('.csv'), index=False, encoding='utf-8-sig')
    shown = table.copy()
    repeat = shown.model.eq(shown.model.shift())
    for column in ['model', 'applies_to', 'outputs', 'model_alone_f1', 'in_tree_f1']:
        if column in shown:
            shown[column] = shown[column].astype(object).where(~repeat, '')
    shown = shown.fillna('n/a').astype(str)
    fig, ax = plt.subplots(figsize=(max(14, 1.9 * len(shown.columns) + 0.11 * shown.markers.str.len().max()),
                                    1.2 + 0.42 * (len(shown) + 1)))
    ax.set_axis_off()
    cells = ax.table(cellText=shown.values, colLabels=list(shown.columns), loc='upper left', cellLoc='left')
    cells.auto_set_font_size(False)
    cells.set_fontsize(13)
    cells.auto_set_column_width(list(range(len(shown.columns))))
    cells.scale(1, 1.7)
    shade = False
    for i in range(len(shown)):
        shade = shade != (not repeat.iloc[i])
        for j in range(len(shown.columns)):
            cells[i + 1, j].set_facecolor('#eef3f9' if shade else 'white')
    for j in range(len(shown.columns)):
        cells[0, j].set_facecolor('#30507a')
        cells[0, j].get_text().set_color('white')
    title = 'Tree panel: superstain composition per model (colour = display hue in that model debug images)'
    if scores is not None:
        title += '\nF1: ' + SCORE_KEY.replace('\n', '\n      ')
    ax.set_title(title, fontsize=14, loc='left')
    fig.tight_layout()
    fig.savefig(stem.with_suffix('.png'), dpi=100, bbox_inches='tight')
    plt.close(fig)
    return table
