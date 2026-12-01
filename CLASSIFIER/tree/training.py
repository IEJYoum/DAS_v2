"""Tree-model training hooks around run_project: label projection before, manifest after.

A tree model is an ordinary classifier run whose labels come from projecting the store's
source labels onto the model's outputs (populations.project) and whose completed run
writes model_manifest.json and registers it in a catalogue folder.
"""
from copy import deepcopy
import json
from pathlib import Path
import re

import pandas as pd

from CLASSIFIER.tree import catalogue as cat
from CLASSIFIER.tree.populations import Populations, read_label_map, project, residual_contents
from support.path_compat import resolve_native_path

SPEC_KEYS = {'id', 'task', 'applies_to', 'outputs', 'exclude', 'populations', 'label_map', 'catalogue'}
DEFAULT_POPULATIONS = Path(__file__).resolve().parent / 'populations_v1.json'


def populations_path(value, base_dir=None):
    """A bare file name means a versioned vocabulary in CLASSIFIER/tree; else a path."""
    if value is None:
        return DEFAULT_POPULATIONS
    if Path(value).name == value and (DEFAULT_POPULATIONS.parent / value).is_file():
        return DEFAULT_POPULATIONS.parent / value
    return resolve_native_path(value, base_dir=base_dir, must_exist=True, kind='file')


def check_spec(spec, base_dir=None):
    spec = deepcopy(spec)
    if not isinstance(spec, dict) or set(spec) - SPEC_KEYS or not {'id', 'task', 'applies_to', 'outputs', 'label_map'} <= set(spec):
        raise ValueError(f'tree_model keys: required id, task, applies_to, outputs, label_map; optional '
                         f'exclude, populations, catalogue. Got {sorted(spec) if isinstance(spec, dict) else spec}')
    for key in ('id', 'task'):
        if not isinstance(spec[key], str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', spec[key]):
            raise ValueError(f'tree_model.{key} must be a plain name')
    if not isinstance(spec['outputs'], list) or len(spec['outputs']) < 2 or len(set(spec['outputs'])) != len(spec['outputs']):
        raise ValueError('tree_model.outputs must list >= 2 distinct populations')
    spec['populations'] = str(populations_path(spec.get('populations'), base_dir))
    spec['label_map'] = str(resolve_native_path(spec['label_map'], base_dir=base_dir, must_exist=True, kind='file'))
    if spec.get('catalogue'):
        spec['catalogue'] = str(resolve_native_path(spec['catalogue'], base_dir=base_dir))
        if (Path(spec['catalogue']) / f"{spec['id']}.json").exists():
            raise ValueError(f"Catalogue {spec['catalogue']} already holds {spec['id']}; bump the id or remove that entry")
    return spec


def label_counts(source):
    """source_label x split cell counts for the source's selected scenes."""
    table = pd.read_csv(source['labels_csv'], usecols=[source['scene_column'], source['label_column']],
                        dtype={source['scene_column']: str})
    splits = pd.DataFrame(source['scenes'])[['scene_id', 'split']]
    table = table.merge(splits, left_on=source['scene_column'], right_on='scene_id', how='inner', validate='many_to_one')
    if table.empty:
        raise ValueError('No label rows for the selected scenes')
    counts = table.groupby([source['label_column'], 'split']).size().unstack(fill_value=0)
    for split in ('train', 'val', 'test'):
        if split not in counts:
            counts[split] = 0
    counts.index = counts.index.astype(str)
    return counts[['train', 'val', 'test']]


def prepare(spec, sources, training, log):
    """Project labels for this model; return (sources with literal labels, training, info)."""
    if len(sources) != 1 or sources[0]['adapter'] != 'classified_csv' or not sources[0].get('labels_csv'):
        raise ValueError('A tree model trains from exactly one classified_csv source with labels_csv')
    source = sources[0]
    if source.get('label_mode') or source.get('label_mapping'):
        raise ValueError('tree_model computes label_mapping; remove label_mode/label_mapping from the source')
    for key in ('scene_column', 'label_column'):
        if not source.get(key):
            raise ValueError(f'tree_model source needs {key} (the store source_label column)')
    if training.get('class_names') is not None:
        raise ValueError('tree_model.outputs are the class names; remove training.class_names')
    populations = Populations(spec['populations'])
    counts = label_counts(source)
    mapping, table = project(spec, populations, read_label_map(spec['label_map'], populations), counts)
    summary = table.groupby('outcome')[['train', 'val', 'test']].sum()
    log(f"Label projection {spec['id']} ({spec['applies_to']} -> {' | '.join(spec['outputs'])}):\n{summary.to_string()}")
    sources = deepcopy(sources)
    sources[0].update(label_mode='literal', label_mapping=mapping)
    training = dict(training, class_names=list(spec['outputs']))
    training.setdefault('marker_drop', False)  # plan v0.2 section 6: off for tree models
    return sources, training, {'populations': populations, 'projection': residual_contents(spec, table),
                               'table': table, 'summary': summary}


def write_projection(spec, info, out):
    info['table'].to_csv(out / 'label_projection.csv', index=False)
    (out / 'label_projection.txt').write_text(
        f"{spec['id']}: {spec['applies_to']} -> {' | '.join(spec['outputs'])}\n\n{info['summary'].to_string()}\n\n"
        + info['table'].to_string(index=False) + '\n', encoding='utf-8')


def scenes_by_split(sources):
    return {split: sorted(f"{s['id']}__{scene['scene_id']}" for s in sources for scene in s['scenes']
                          if scene['split'] == split) for split in ('train', 'val', 'test')}


def finish(spec, info, out, cfg, sources, ancestors, log):
    manifest = cat.build_manifest(out, cfg, spec=spec, sources=sources, scenes=scenes_by_split(sources),
                                  ancestors=ancestors, projection=info['projection'],
                                  populations=info['populations'])
    (out / 'model_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    if spec.get('catalogue'):
        target = cat.register(manifest, spec['catalogue'])
        log(f'Registered {spec["id"]} (candidate) in {target}')
    return out / 'model_manifest.json'
