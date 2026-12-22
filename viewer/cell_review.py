"""Resolve and save cell-review settings for an existing project viewer.

Setup refreshes runtime files only. Queue construction and all annotation writes
belong to the JS review commands, not this module.
"""
import argparse
from collections.abc import Mapping
from copy import deepcopy
import json
import math
from pathlib import Path
from uuid import uuid4

from support.filesystem_utils import atomic_write_with_retry
from support.project_config import load_project_settings, save_project_settings, project_config_filename, select_project_path
from .contracts import text


SETTINGS_KEY = 'viewer_cell_review_settings_json'
DEFAULT_SETTINGS = {
    'columns': [],
    'output_column': 'cell_review',
    'consensus_column': 'cell_review_consensus',
    'reviewer': 'reviewer',
    'seed': 0,
    'presets': [],
    'styles': {},
    'nuclear_channel': '',
    'show_shared': False,
    'schema_confirmed': False,
    'padding': 40,
    'pixels': 256,
}


def resolve_settings(settings, index, *, saved=None):
    """Return the single resolved mapping accepted by review.start's settings arg.

    Scalar settings use defaults < saved project settings < explicit settings.
    Presets are additive at both seams; gain-only styles override by prepared channel.
    A nuclear channel must be selected explicitly, not inferred from markers.
    The bundle index supplies column names/types and available channel names only.
    """
    resolved = deepcopy(DEFAULT_SETTINGS)
    channels = sorted({name for scene in index.get('scenes', {}).values()
                       for name in scene.get('channels', {})})
    resolved['styles'] = {name: {'gain': 1} for name in channels}
    presets = []
    spellings = {}
    for layer in (DEFAULT_SETTINGS, {} if saved is None else saved, settings):
        if not isinstance(layer, Mapping):
            raise ValueError('cell review settings must be a mapping')
        unknown = set(layer) - set(DEFAULT_SETTINGS)
        if unknown:
            raise ValueError('unknown cell review settings: ' + ', '.join(map(str, unknown)))
        for key, value in layer.items():
            if key not in ('presets', 'styles'):
                resolved[key] = deepcopy(value)
        if not isinstance(layer.get('styles', {}), Mapping):
            raise ValueError('styles must map prepared channel names to gain')
        # The defaults' empty styles must not replace generated channel styles.
        resolved['styles'].update(deepcopy(layer.get('styles', {})))
        additions = layer.get('presets', [])
        if not isinstance(additions, list):
            raise ValueError('presets must be a list of labels/markers mappings')
        for entry in additions:
            if (not isinstance(entry, Mapping) or not {'labels', 'markers'} <= set(entry)
                    or set(entry) - {'labels', 'markers', 'context'}):
                raise ValueError('each preset needs labels, markers and optional context')
            context = entry.get('context', False)
            if type(context) is not bool:
                raise ValueError('preset context must be a boolean')
            for key in ('labels', 'markers'):
                values = entry[key]
                if not isinstance(values, list) or not values:
                    raise ValueError('preset ' + key + ' must be a nonempty list')
                for value in values:
                    text(value, 'preset ' + key)
                if len(set(values)) != len(values):
                    raise ValueError('duplicate preset ' + key)
            markers = entry['markers']
            target = next((p for p in presets if p['markers'] == markers
                           and p.get('context', False) == context), None)
            if target is None:
                target = {'labels': [], 'markers': list(markers)}
                if context:
                    target['context'] = True
                presets.append(target)
            for label in entry['labels']:
                signature = (list(markers), context)
                if label in spellings and spellings[label] != signature:
                    raise ValueError('preset spelling maps to different marker lists or context roles: ' + label)
                spellings[label] = signature
                if label not in target['labels']:
                    target['labels'].append(label)
    resolved['presets'] = presets

    columns = resolved['columns']
    if not isinstance(columns, list) or not 2 <= len(columns) <= 999:
        raise ValueError('columns must list 2..999 distinct text column names')
    for name in columns:
        text(name, 'source column name')
    if len(set(columns)) != len(columns):
        raise ValueError('source column names must be distinct')
    definitions = index.get('columns', [])
    for name in columns:
        matches = [c for c in definitions if c['name'] == name]
        # Native-store columns are not in this index; JS validates the live set.
        if matches and (len(matches) != 1 or matches[0]['value_type'] != 'text'):
            raise ValueError('source must name one text column: ' + name)
    outputs = [resolved['output_column'], resolved['consensus_column']]
    for name in outputs:
        text(name, 'output column name')
        if name != name.strip():
            raise ValueError('output column names must be unpadded')
        if name in columns or any(name in (c['name'], c.get('column')) for c in definitions):
            raise ValueError('output column must be fresh: ' + name)
    if outputs[0] == outputs[1]:
        raise ValueError('output and consensus column names must be distinct')
    text(resolved['reviewer'], 'reviewer')
    if type(resolved['seed']) is not int or not 0 <= resolved['seed'] <= 2**32 - 1:
        raise ValueError('seed must be a uint32 integer')
    if type(resolved['schema_confirmed']) is not bool:
        raise ValueError('schema_confirmed must be a boolean')
    if type(resolved['show_shared']) is not bool:
        raise ValueError('show_shared must be a boolean')
    padding = resolved['padding']
    if type(padding) not in (int, float) or not 0 <= padding <= 4096 or not math.isfinite(padding):
        raise ValueError('padding must be a finite native-pixel number in 0..4096')
    if type(resolved['pixels']) is not int or not 96 <= resolved['pixels'] <= 768:
        raise ValueError('pixels must be an integer in 96..768')
    nuclear_channel = resolved['nuclear_channel']
    text(nuclear_channel, 'nuclear_channel')
    if nuclear_channel not in channels:
        raise ValueError('nuclear_channel is not prepared: ' + nuclear_channel)
    if any(nuclear_channel in preset['markers'] for preset in presets):
        raise ValueError('nuclear_channel is reserved for the white base layer '
                         'and cannot appear in preset markers: ' + nuclear_channel)
    for channel, style in resolved['styles'].items():
        if channel not in channels:
            raise ValueError('style channel is not prepared: ' + str(channel))
        if not isinstance(style, Mapping) or set(style) != {'gain'}:
            raise ValueError('channel style needs exactly gain: ' + channel)
        gain = style['gain']
        if type(gain) not in (int, float) or not 0 <= gain <= 100 or not math.isfinite(gain):
            raise ValueError('style gain must be finite in 0..100: ' + channel)
        resolved['styles'][channel] = dict(style)
    return resolved


def prepare(project, settings, bundle=None):
    """Pin an existing viewer, refresh with a fresh backup, then publish settings.

    No source TIFF, annotation store, or scientific table is read or edited here.
    refresh owns its usual runtime/project metadata updates; this module adds no
    bundle metadata keys.
    """
    from .project import project_locations
    from .refresh import refresh

    root = select_project_path(project, 'DAS project', must_exist=True, kind='directory')
    selected = select_project_path(bundle, 'viewer bundle', base_dir=root, must_exist=True) if bundle else None
    locations = project_locations(root, bundle=selected)
    root, out = locations['root'], locations['bundle']
    index = json.loads((out / 'index.json').read_text(encoding='utf-8'))
    project_settings, _ = load_project_settings(root)
    saved = json.loads(project_settings.get(SETTINGS_KEY, '{}'))
    resolved = resolve_settings(settings, index, saved=saved)
    payload = json.dumps(resolved, ensure_ascii=True, allow_nan=False)
    backup = out.parent / (out.name + '_cell_review_backup_' + uuid4().hex)
    refresh(root, backup, bundle=out)
    path = out / 'cell_review_settings.js'
    script = 'window.DASV_CELL_REVIEW_SETTINGS=' + payload.replace('</', '<\\/') + ';\n'
    atomic_write_with_retry(path, lambda tmp: Path(tmp).write_text(script, encoding='utf-8'),
                            retry_seconds=1, max_minutes=1, require_nonempty=True)
    save_project_settings(root, {SETTINGS_KEY: payload})
    return {'settings': resolved, 'settings_path': str(path), 'bundle': str(out),
            'html': str(out / 'cell_review.html'), 'backup': str(backup),
            'config_file': str(root / project_config_filename())}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', nargs='?', choices=['setup'])
    parser.add_argument('--project', required=True)
    parser.add_argument('--settings', required=True, help='JSON file containing explicit settings')
    parser.add_argument('--bundle')
    args = parser.parse_args(argv)
    try:
        settings = json.loads(Path(args.settings).read_text(encoding='utf-8-sig'))
        result = prepare(args.project, settings, bundle=args.bundle)
    except (ValueError, OSError, KeyError) as exc:
        print(json.dumps({'ok': False, 'error': str(exc)}))
        return 1
    print(json.dumps({'ok': True, **result}, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
