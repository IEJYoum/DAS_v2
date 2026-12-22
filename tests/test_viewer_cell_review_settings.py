"""Python review setup contract; no source images, browser or real refresh needed."""
from copy import deepcopy
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType
import unittest
from unittest.mock import Mock, patch

from support.project_config import load_project_settings, save_project_settings
from viewer import cell_review


def bundle_index():
    return {
        'context': {'dataset': 'fixture'},
        'columns': [
            {'column': 'source_a', 'name': 'A', 'value_type': 'text'},
            {'column': 'source_b', 'name': 'B', 'value_type': 'text'},
            {'column': 'signal', 'name': 'Signal', 'value_type': 'number'},
        ],
        'scenes': {'scene': {'channels': {name: {} for name in ('CD20', 'CD3', 'CD4', 'CD8', 'DAPI')}}},
    }


class SettingsTests(unittest.TestCase):
    def setUp(self):
        self.index = bundle_index()

    def resolve(self, settings=None, saved=None):
        return cell_review.resolve_settings({'columns': ['A', 'B'], 'nuclear_channel': 'DAPI',
                                            **(settings or {})},
                                            self.index, saved=saved)

    def test_bcc_future_immune_other_covers_immune_class_fingerprints_within_slot_limit(self):
        root = Path(__file__).resolve().parents[1]
        payload = json.loads((root / 'prefab_recipes/misc recipes/bcc_v3_heldout_cluster_review_20261222.json').read_text())
        channels = payload['steps'][-2]['with']['markers']
        settings = payload['steps'][-1]['with']['settings']
        index = {'columns': [], 'scenes': {'scene': {'channels': dict.fromkeys(channels)}}}
        resolved = cell_review.resolve_settings(settings, index)
        immune = next(p for p in resolved['presets'] if 'IMMUNE_OTHER' in p['labels'])
        immune_classes = {'T', 'B', 'MACROPHAGE', 'MONOCYTE', 'NEUTROPHIL', 'DC'}
        expected = {m for p in resolved['presets'] if immune_classes.intersection(p['labels']) for m in p['markers']}
        self.assertEqual(set(immune['markers']), expected)
        self.assertTrue({'CCR2', 'HLAII'} <= expected)
        self.assertNotIn('CD8', expected)
        self.assertTrue(expected <= set(channels))
        self.assertFalse(immune.get('context', False))
        for other in resolved['presets']:
            self.assertLessEqual(len(set(immune['markers']) | set(other['markers'])) + 1, 16)

    def test_exact_resolved_contract_and_defaults_are_not_mutated(self):
        original = deepcopy(cell_review.DEFAULT_SETTINGS)
        resolved = self.resolve()
        self.assertEqual(set(resolved), {'columns', 'output_column', 'consensus_column',
            'reviewer', 'seed', 'presets', 'styles', 'nuclear_channel', 'show_shared', 'schema_confirmed', 'padding', 'pixels'})
        self.assertEqual(resolved['padding'], 40)
        self.assertEqual(resolved['pixels'], 256)
        self.assertIs(resolved['schema_confirmed'], False)
        self.assertEqual(resolved['nuclear_channel'], 'DAPI')
        self.assertIs(resolved['show_shared'], False)
        self.assertEqual(cell_review.DEFAULT_SETTINGS['nuclear_channel'], '')
        self.assertEqual(cell_review.DEFAULT_SETTINGS['presets'], [])
        self.assertEqual(resolved['presets'], [])
        self.assertFalse(hasattr(cell_review, 'DEFAULT_COLORS'))
        self.assertEqual(resolved['styles'],
                         {name: {'gain': 1} for name in ('CD20', 'CD3', 'CD4', 'CD8', 'DAPI')})
        resolved['presets'].append({'labels': ['local mutation'], 'markers': ['CD3']})
        resolved['styles']['DAPI']['gain'] = 2
        resolved['columns'].append('local column')
        self.assertEqual(cell_review.DEFAULT_SETTINGS, original)

    def test_defaults_saved_explicit_precedence_and_style_channel_merge(self):
        saved = {'reviewer': 'saved', 'seed': 7, 'pixels': 128,
                 'styles': {'CD20': {'gain': 2}, 'CD3': {'gain': 3}}}
        before = deepcopy(saved)
        result = self.resolve({'reviewer': 'operator', 'seed': 9, 'styles': {}}, saved)
        self.assertEqual((result['reviewer'], result['seed'], result['pixels']), ('operator', 9, 128))
        self.assertEqual(result['styles']['CD20'], saved['styles']['CD20'])
        explicit = {'styles': {'CD20': {'gain': 4}}}
        explicit_before = deepcopy(explicit)
        result = self.resolve(explicit, saved)
        self.assertEqual(result['styles']['CD20'], {'gain': 4})
        self.assertEqual(result['styles']['CD3'], {'gain': 3})
        self.assertEqual(result['styles']['DAPI'], {'gain': 1})
        result['styles']['CD20']['gain'] = 5
        self.assertEqual(explicit, explicit_before)
        self.assertEqual(saved, before)

    def test_saved_columns_allow_empty_explicit_mapping(self):
        result = cell_review.resolve_settings({}, self.index,
                                             saved={'columns': ['A', 'B'], 'nuclear_channel': 'DAPI'})
        self.assertEqual(result['columns'], ['A', 'B'])

    def test_additive_presets_extend_exact_marker_list_without_relabelling(self):
        saved = {'presets': [{'labels': ['B lymphocyte'], 'markers': ['CD20']}]}
        explicit = {'presets': [
            {'labels': ['B-cell'], 'markers': ['CD20']},
            {'labels': ['unlabelled', 'nan', 'NA'], 'markers': ['Other channel']},
        ]}
        before = deepcopy((explicit, saved))
        result = self.resolve(explicit, saved)
        self.assertEqual(result['presets'], [
            {'labels': ['B lymphocyte', 'B-cell'], 'markers': ['CD20']},
            {'labels': ['unlabelled', 'nan', 'NA'], 'markers': ['Other channel']},
        ])
        self.assertEqual(result['columns'], ['A', 'B'])
        # Unavailable preset channels are assessed together by JS for actual candidates.
        self.assertNotIn('Other channel', result['styles'])
        result['presets'][0]['labels'].append('local mutation')
        result['presets'][0]['markers'].append('CD3')
        self.assertEqual((explicit, saved), before)

    def test_empty_presets_stay_empty_and_resolving_is_idempotent(self):
        first = self.resolve({'presets': []})
        second = cell_review.resolve_settings(first, self.index, saved=first)
        self.assertEqual(second, first)
        self.assertEqual(second['presets'], [])

    def test_empty_explicit_presets_keep_saved_presets_and_roundtrip_is_idempotent(self):
        saved = {'presets': [{'labels': ['X'], 'markers': ['CD8', 'CD3', 'CD4']}]}
        first = self.resolve({'presets': []}, saved)
        self.assertEqual(first['presets'], saved['presets'])
        second = cell_review.resolve_settings(first, self.index, saved=first)
        self.assertEqual(second, first)

    def test_conflicting_spelling_is_error_including_saved_explicit_conflict(self):
        for settings, saved in [
            ({'presets': [{'labels': ['B'], 'markers': ['CD3']},
                          {'labels': ['B'], 'markers': ['CD20']}]}, None),
            ({'presets': [{'labels': ['X'], 'markers': ['CD4']}]},
             {'presets': [{'labels': ['X'], 'markers': ['CD8']}]}),
            ({'presets': [{'labels': ['T'], 'markers': ['CD8', 'CD4', 'CD3']}]},
             {'presets': [{'labels': ['T'], 'markers': ['CD3', 'CD4', 'CD8']}]}),
        ]:
            with self.subTest(settings=settings), self.assertRaisesRegex(ValueError, 'different marker lists'):
                self.resolve(settings, saved)

    def test_spelling_comparison_does_not_trim_or_casefold(self):
        result = self.resolve({'presets': [
            {'labels': ['B'], 'markers': ['CD20']},
            {'labels': ['b', ' B '], 'markers': ['CD3']},
        ]})
        self.assertEqual(result['presets'], [
            {'labels': ['B'], 'markers': ['CD20']},
            {'labels': ['b', ' B '], 'markers': ['CD3']},
        ])

    def test_context_role_is_explicit_and_additive_without_marker_list_merging(self):
        ordinary = {'labels': ['Artifact'], 'markers': ['CD20', 'CD3']}
        context = {'labels': ['unlabelled'], 'markers': ['CD20', 'CD3'], 'context': True}
        saved = {'presets': [ordinary, context]}
        result = self.resolve({'presets': [{'labels': ['unknown'], 'markers': ['CD20', 'CD3'], 'context': True}]}, saved)
        self.assertEqual(result['presets'], [ordinary, {**context, 'labels': ['unlabelled', 'unknown']}])
        self.assertEqual(cell_review.resolve_settings(result, self.index, saved=result), result)
        false = self.resolve({'presets': [{**ordinary, 'context': False}]})
        self.assertEqual(false['presets'], [ordinary])

    def test_conflicting_context_role_and_non_boolean_flags_are_rejected(self):
        base = {'labels': ['unknown'], 'markers': ['CD20']}
        for flag in (None, 0, 1, 'true', [], {}):
            with self.subTest(flag=flag), self.assertRaisesRegex(ValueError, 'context'):
                self.resolve({'presets': [{**base, 'context': flag}]})
        for settings, saved in [
            ({'presets': [base, {**base, 'context': True}]}, None),
            ({'presets': [{**base, 'context': True}]}, {'presets': [base]}),
        ]:
            with self.assertRaisesRegex(ValueError, 'context roles'):
                self.resolve(settings, saved)

    def test_former_builtin_aliases_have_no_special_meaning(self):
        result = self.resolve({'presets': [
            {'labels': ['B', 'B cell', 'B_Cell'], 'markers': ['CD8']},
            {'labels': ['T', 'T cell', 'T_Cell'], 'markers': ['CD20']},
        ]})
        self.assertEqual(len(result['presets']), 2)
        self.assertEqual(result['presets'][0]['markers'], ['CD8'])
        self.assertEqual(result['presets'][1]['markers'], ['CD20'])

    def test_preset_marker_order_is_preserved_without_sorting_or_set_coercion(self):
        result = self.resolve({'presets': [{'labels': ['X'], 'markers': ['CD8', 'CD3', 'CD4']}]})
        self.assertEqual(result['presets'][-1]['markers'], ['CD8', 'CD3', 'CD4'])

    def test_comprehensive_fingerprints_are_preserved_in_either_layer(self):
        for markers in (['CD20', 'CD3', 'CD4', 'CD8'],
                        ['CD20', 'CD3', 'CD4', 'unprepared']):
            preset = {'labels': ['X'], 'markers': markers}
            for settings, saved in (({'presets': [preset]}, None),
                                    ({'presets': []}, {'presets': [preset]})):
                before = deepcopy((settings, saved))
                with self.subTest(settings=settings, saved=saved):
                    self.assertEqual(self.resolve(settings, saved)['presets'][0]['markers'], markers)
                    self.assertEqual((settings, saved), before)

    def test_different_marker_orders_remain_separate_presets(self):
        presets = [{'labels': ['X'], 'markers': ['CD8', 'CD3']},
                   {'labels': ['Y'], 'markers': ['CD3', 'CD8']}]
        self.assertEqual(self.resolve({'presets': presets})['presets'], presets)

    def test_preset_shape_and_duplicates_are_checked(self):
        for preset in ({}, {'B': ['CD20']}, {'labels': [], 'markers': ['CD20']},
                       {'labels': ['X', 'X'], 'markers': ['CD20']},
                       {'labels': ['X'], 'markers': ['CD20', 'CD20']},
                       {'labels': ['X'], 'markers': ['']},
                       {'labels': [1], 'markers': ['CD20']}):
            with self.subTest(preset=preset), self.assertRaises(ValueError):
                self.resolve({'presets': [preset]})

    def test_columns_are_distinct_text_names_and_known_types_are_checked(self):
        for columns in ([], ['A'], ['A', 'A'], ['A', 'Signal'], ['A', None], 'A,B'):
            with self.subTest(columns=columns), self.assertRaises(ValueError):
                self.resolve({'columns': columns})
        self.index['columns'].append({'column': 'another_a', 'name': 'A', 'value_type': 'text'})
        with self.assertRaisesRegex(ValueError, 'one text column'):
            self.resolve()

    def test_native_store_source_names_are_preserved_for_js_to_resolve(self):
        result = self.resolve({'columns': ['native label', ' Native Label ']})
        self.assertEqual(result['columns'], ['native label', ' Native Label '])

    def test_columns_support_999_but_not_1000(self):
        self.index['columns'] = [{'column': 'c' + str(i), 'name': str(i), 'value_type': 'text'}
                                 for i in range(1000)]
        self.resolve({'columns': [str(i) for i in range(999)]})
        with self.assertRaisesRegex(ValueError, '2..999'):
            self.resolve({'columns': [str(i) for i in range(1000)]})

    def test_output_names_must_be_fresh_and_distinct(self):
        for settings in ({'output_column': 'A'}, {'consensus_column': 'Signal'},
                         {'output_column': 'source_a'}, {'output_column': ''},
                         {'output_column': 'same', 'consensus_column': 'same'}):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                self.resolve(settings)

    def test_both_output_names_must_be_unpadded_without_silent_trimming(self):
        for key in ('output_column', 'consensus_column'):
            for name in (' result', 'result ', '\tresult', 'result\n'):
                with self.subTest(key=key, name=name), self.assertRaisesRegex(ValueError, 'unpadded'):
                    self.resolve({key: name})
        result = self.resolve({'output_column': 'review result', 'consensus_column': 'consensus result'})
        self.assertEqual(result['output_column'], 'review result')
        self.assertEqual(result['consensus_column'], 'consensus result')

    def test_padding_renderer_bounds_are_inclusive_and_scene_independent(self):
        for padding in (0, 0.5, 4096, 4096.0):
            with self.subTest(padding=padding):
                self.assertEqual(self.resolve({'padding': padding})['padding'], padding)
        for padding in (-0.01, 4096.01, 4097, 10**1000, float('-inf')):
            with self.subTest(padding=padding), self.assertRaisesRegex(ValueError, '0..4096'):
                self.resolve({'padding': padding})

    def test_gain_renderer_bounds_are_inclusive(self):
        for gain in (0, 0.5, 100, 100.0):
            with self.subTest(gain=gain):
                styles = {'CD20': {'gain': gain}}
                self.assertEqual(self.resolve({'styles': styles})['styles']['CD20']['gain'], gain)
        for gain in (-0.01, 100.01, 101, 10**1000, float('-inf'), float('nan'),
                     float('inf'), True, '1', None):
            with self.subTest(gain=gain), self.assertRaisesRegex(ValueError, '0..100'):
                self.resolve({'styles': {'CD20': {'gain': gain}}})

    def test_scalar_contract_rejects_coercion_and_nonfinite_values(self):
        for key, values in {
            'seed': [-1, 2**32, True, 1.0, '1'],
            'reviewer': ['', ' ', None, 1],
            'schema_confirmed': ['true', 1, None],
            'show_shared': ['true', 1, None],
            'padding': [-1, True, '40', float('nan'), float('inf')],
            'pixels': [95, 769, 256.0, True, '256'],
        }.items():
            for value in values:
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    self.resolve({key: value})
        self.resolve({'seed': 2**32 - 1, 'padding': 0.5, 'pixels': 96, 'schema_confirmed': True})
        self.resolve({'seed': 0, 'padding': 0, 'pixels': 768})

    def test_styles_must_reference_prepared_channels_with_exact_finite_fields(self):
        for styles in ([], {'cd20': {'gain': 1}}, {'CD20': {}}, {'CD20': 1},
                       {'CD20': {'color': '#ffffff', 'gain': 1}},
                       {'CD20': {'color': '#ffffff'}},
                       {'CD20': {'gain': 1, 'extra': 1}}):
            with self.subTest(styles=styles), self.assertRaises(ValueError):
                self.resolve({'styles': styles})

    def test_saved_color_styles_are_rejected_without_legacy_migration(self):
        with self.assertRaisesRegex(ValueError, 'exactly gain'):
            self.resolve(saved={'styles': {'CD20': {'color': '#ffffff', 'gain': 1}}})

    def test_nuclear_channel_requires_explicit_nonblank_prepared_name(self):
        for value in ('', ' ', '\t\n', None, 1, True, [], 'dapi', ' DAPI ', 'missing'):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'nuclear_channel'):
                self.resolve({'nuclear_channel': value})
        with self.assertRaisesRegex(ValueError, 'nuclear_channel'):
            cell_review.resolve_settings({'columns': ['A', 'B']}, self.index)

    def test_nuclear_channel_can_be_prepared_in_only_one_scene(self):
        self.index['scenes']['other'] = {'channels': {'Other nucleus': {}}}
        self.index['scenes']['empty'] = {'channels': {}}
        result = self.resolve({'nuclear_channel': 'Other nucleus'})
        self.assertEqual(result['nuclear_channel'], 'Other nucleus')
        self.assertEqual(result['styles']['Other nucleus'], {'gain': 1})
        self.assertEqual(result['presets'], [])

    def test_nuclear_channel_saved_explicit_precedence_and_no_inference(self):
        saved = {'columns': ['A', 'B'], 'nuclear_channel': 'CD3'}
        result = cell_review.resolve_settings({}, self.index, saved=saved)
        self.assertEqual(result['nuclear_channel'], 'CD3')
        result = self.resolve({'nuclear_channel': 'DAPI'}, saved=saved)
        self.assertEqual(result['nuclear_channel'], 'DAPI')
        for layer in ({'columns': ['A', 'B']},
                      {'columns': ['A', 'B'], 'presets': [{'labels': ['X'], 'markers': ['DAPI']}]},
                      {'columns': ['A', 'B'], 'styles': {'DAPI': {'gain': 2}}}):
            with self.subTest(layer=layer), self.assertRaisesRegex(ValueError, 'nuclear_channel'):
                cell_review.resolve_settings(layer, self.index)
        with self.assertRaisesRegex(ValueError, 'nuclear_channel'):
            self.resolve({'nuclear_channel': ''}, saved=saved)

    def test_nuclear_channel_cannot_be_selected_without_loaded_channels(self):
        self.index['scenes'] = {}
        with self.assertRaisesRegex(ValueError, 'not prepared'):
            self.resolve()

    def test_nuclear_channel_is_reserved_from_all_explicit_and_saved_presets(self):
        for markers in (['DAPI'], ['CD3', 'DAPI', 'CD8']):
            preset = {'labels': ['unused label'], 'markers': markers}
            for settings, saved in (({'presets': [preset]}, None),
                                    ({}, {'presets': [preset]})):
                with self.subTest(settings=settings, saved=saved):
                    with self.assertRaisesRegex(ValueError, 'white base layer.*cannot appear in preset markers'):
                        self.resolve(settings, saved)

    def test_nuclear_preset_exclusion_uses_final_selected_channel(self):
        saved = {'nuclear_channel': 'DAPI',
                 'presets': [{'labels': ['X'], 'markers': ['CD3']}]}
        with self.assertRaisesRegex(ValueError, 'white base layer'):
            self.resolve({'nuclear_channel': 'CD3'}, saved)
        result = self.resolve({'nuclear_channel': 'CD4'}, saved)
        self.assertEqual(result['presets'], saved['presets'])

    def test_unknown_settings_and_non_mapping_layers_fail(self):
        for settings, saved in (([], None), ({'output_consensus_column': 'wrong'}, None),
                                ({}, []), ({}, {'legacy_aliases': {}}),
                                ({'base_layers': []}, None), ({'palette': 'warm'}, None),
                                ({'nuclear': True}, None), ({'target': True}, None),
                                ({'neighbors': True}, None)):
            with self.subTest(settings=settings, saved=saved), self.assertRaises(ValueError):
                cell_review.resolve_settings(settings, self.index, saved=saved)


class PrepareTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.bundle = self.root / 'existing_viewer'
        self.bundle.mkdir()
        self.index = bundle_index()
        self.index['project'] = {'root': str(self.root), 'annotation_store': str(self.root / 'store')}
        (self.bundle / 'index.json').write_text(json.dumps(self.index), encoding='utf-8')
        (self.bundle / 'index.html').write_text('old runtime', encoding='utf-8')
        self.data = {}
        for name in ('obs.csv', 'df.csv', 'dfxy.csv', 'studythresholds.csv', 'annotation.json'):
            path = self.root / name
            path.write_bytes(b'scientific data unchanged\n')
            self.data[path] = path.read_bytes()
        store = self.root / 'store'
        store.mkdir()
        record = store / 'record.json'
        record.write_bytes(b'{"annotation": "unchanged"}\n')
        self.data[record] = record.read_bytes()
        save_project_settings(self.root, {'unrelated': 'keep', 'viewer_last_html': str(self.bundle / 'index.html'),
            cell_review.SETTINGS_KEY: json.dumps({'columns': ['A', 'B'], 'seed': 19,
                                                'nuclear_channel': 'DAPI'})})
        self.locations = Mock(return_value={'root': self.root, 'bundle': self.bundle,
                                           'store': self.root / 'store', 'dataset': 'fixture'})
        self.refresh = Mock(side_effect=self.fake_refresh)
        project_module = ModuleType('viewer.project')
        project_module.project_locations = self.locations
        refresh_module = ModuleType('viewer.refresh')
        refresh_module.refresh = self.refresh
        modules = patch.dict(sys.modules, {'viewer.project': project_module, 'viewer.refresh': refresh_module})
        modules.start()
        self.addCleanup(modules.stop)

    def fake_refresh(self, root, backup, *, bundle):
        self.assertEqual((root, bundle), (self.root, self.bundle))
        self.assertFalse(backup.exists())
        self.assertNotEqual(backup, bundle)
        self.assertNotIn(bundle, backup.parents)
        backup.mkdir()
        (backup / 'index.html').write_bytes((bundle / 'index.html').read_bytes())
        (bundle / 'cell_review.html').write_text('new dedicated app', encoding='utf-8')
        return {'status': 'complete', 'source_images_read': 0}

    def test_prepare_refreshes_with_fresh_backup_and_saves_portable_payload_only(self):
        original_index = (self.bundle / 'index.json').read_bytes()
        report = cell_review.prepare(self.root, {'reviewer': 'operator'})
        self.locations.assert_called_once_with(self.root, bundle=None)
        self.refresh.assert_called_once()
        script = Path(report['settings_path']).read_text(encoding='utf-8')
        prefix = 'window.DASV_CELL_REVIEW_SETTINGS='
        self.assertTrue(script.startswith(prefix))
        self.assertTrue(script.endswith(';\n'))
        resolved = json.loads(script[len(prefix):-2])
        self.assertEqual(resolved, report['settings'])
        self.assertEqual(resolved['seed'], 19)
        self.assertEqual(resolved['reviewer'], 'operator')
        self.assertEqual(resolved['presets'], [])
        self.assertEqual(resolved['nuclear_channel'], 'DAPI')
        self.assertEqual(resolved['styles'],
                         {name: {'gain': 1} for name in ('CD20', 'CD3', 'CD4', 'CD8', 'DAPI')})
        self.assertEqual(Path(report['html']), self.bundle / 'cell_review.html')
        self.assertEqual(Path(report['backup'], 'index.html').read_text(), 'old runtime')
        self.assertNotIn(str(self.root), script)
        self.assertEqual((self.bundle / 'index.json').read_bytes(), original_index)
        config, _ = load_project_settings(self.root)
        self.assertEqual(config['unrelated'], 'keep')
        self.assertEqual(json.loads(config[cell_review.SETTINGS_KEY]), resolved)
        for path, content in self.data.items():
            self.assertEqual(path.read_bytes(), content)
        self.assertEqual(sorted(p.name for p in self.bundle.iterdir()),
                         ['cell_review.html', 'cell_review_settings.js', 'index.html', 'index.json'])

    def test_explicit_bundle_is_pinned_and_each_call_gets_a_new_backup(self):
        first = cell_review.prepare(self.root, {}, bundle=self.bundle)
        second = cell_review.prepare(self.root, {}, bundle=self.bundle)
        self.assertNotEqual(first['backup'], second['backup'])
        self.assertEqual(self.locations.call_args[1], {'bundle': self.bundle})
        self.assertEqual(first['settings'], second['settings'])

    def test_invalid_settings_do_not_refresh_or_save_anything(self):
        before, _ = load_project_settings(self.root)
        original_files = {path: path.read_bytes() for path in self.root.rglob('*') if path.is_file()}
        for settings in ({'columns': ['A']}, {'styles': {'missing': {'gain': 1}}},
                         {'padding': 4097}, {'output_column': ' padded'},
                         {'consensus_column': 'padded '},
                         {'styles': {'CD20': {'gain': 101}}},
                         {'styles': {'CD20': {'color': '#ffffff', 'gain': 1}}},
                         {'nuclear_channel': ''}, {'nuclear_channel': 'missing'},
                         {'presets': [{'labels': ['X'], 'markers': ['DAPI']}]}):
            with self.assertRaises(ValueError):
                cell_review.prepare(self.root, settings)
        self.refresh.assert_not_called()
        after, _ = load_project_settings(self.root)
        self.assertEqual(after, before)
        self.assertFalse((self.bundle / 'cell_review_settings.js').exists())
        self.assertEqual({path: path.read_bytes() for path in self.root.rglob('*') if path.is_file()},
                         original_files)

    def test_prepare_saves_exact_additive_gain_only_settings_and_roundtrips(self):
        saved = {'columns': ['A', 'B'], 'nuclear_channel': 'DAPI',
                 'presets': [{'labels': ['X'], 'markers': ['CD8', 'CD3', 'CD4']}],
                 'styles': {'CD3': {'gain': 2}, 'CD8': {'gain': 3}}}
        save_project_settings(self.root, {cell_review.SETTINGS_KEY: json.dumps(saved)})
        explicit = {'presets': [{'labels': ['alias', 'X'], 'markers': ['CD8', 'CD3', 'CD4']}],
                    'styles': {'CD3': {'gain': 4}}, 'output_column': 'custom review',
                    'consensus_column': 'custom consensus'}
        before = deepcopy(explicit)
        first = cell_review.prepare(self.root, explicit)
        result = first['settings']
        self.assertEqual(result['presets'], [{'labels': ['X', 'alias'], 'markers': ['CD8', 'CD3', 'CD4']}])
        self.assertEqual(result['styles'], {'CD20': {'gain': 1}, 'CD3': {'gain': 4},
            'CD4': {'gain': 1}, 'CD8': {'gain': 3}, 'DAPI': {'gain': 1}})
        self.assertEqual(result['nuclear_channel'], 'DAPI')
        self.assertEqual((result['output_column'], result['consensus_column']),
                         ('custom review', 'custom consensus'))
        self.assertEqual(explicit, before)
        self.assertEqual(json.loads(load_project_settings(self.root)[0][cell_review.SETTINGS_KEY]), result)
        script = Path(first['settings_path']).read_text(encoding='utf-8')
        self.assertEqual(script, 'window.DASV_CELL_REVIEW_SETTINGS=' + json.dumps(result) + ';\n')
        second = cell_review.prepare(self.root, {}, bundle=self.bundle)
        self.assertEqual(second['settings'], result)
        self.assertNotEqual(first['backup'], second['backup'])
        for path, content in self.data.items():
            self.assertEqual(path.read_bytes(), content)

    def test_bad_saved_json_is_not_silently_discarded(self):
        save_project_settings(self.root, {cell_review.SETTINGS_KEY: '{bad'})
        with self.assertRaises(ValueError):
            cell_review.prepare(self.root, {'columns': ['A', 'B']})
        self.refresh.assert_not_called()

    def test_failed_refresh_does_not_publish_settings(self):
        self.refresh.side_effect = OSError('refresh failed')
        before, _ = load_project_settings(self.root)
        with self.assertRaisesRegex(OSError, 'refresh failed'):
            cell_review.prepare(self.root, {'seed': 20})
        self.assertFalse((self.bundle / 'cell_review_settings.js').exists())
        self.assertEqual(load_project_settings(self.root)[0], before)

    def test_cli_reads_json_file_and_reports_paths(self):
        path = self.root / 'settings.json'
        path.write_text(json.dumps({'columns': ['A', 'B'], 'seed': 31}), encoding='utf-8-sig')
        for command in ([], ['setup']):
            with self.subTest(command=command):
                output = io.StringIO()
                with contextlib.redirect_stdout(output):
                    status = cell_review.main([*command, '--project', str(self.root), '--settings', str(path),
                                               '--bundle', str(self.bundle)])
                self.assertEqual(status, 0)
                report = json.loads(output.getvalue())
                self.assertTrue(report['ok'])
                self.assertEqual(report['settings']['seed'], 31)
                self.assertEqual(report['settings']['nuclear_channel'], 'DAPI')
                self.assertEqual(report['settings']['presets'], [])
                self.assertTrue(Path(report['settings_path']).is_file())

    def test_cli_returns_json_error_for_invalid_settings(self):
        path = self.root / 'settings.json'
        path.write_text('[]', encoding='utf-8')
        for command in ([], ['setup']):
            with self.subTest(command=command):
                output = io.StringIO()
                with contextlib.redirect_stdout(output):
                    status = cell_review.main([*command, '--project', str(self.root), '--settings', str(path)])
                self.assertEqual(status, 1)
                self.assertFalse(json.loads(output.getvalue())['ok'])
        self.refresh.assert_not_called()


class RecipeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import controler
        from support import recipe_v0
        cls.controler, cls.recipe = controler, recipe_v0

    def test_recipe_contract_and_collection_do_not_prepare(self):
        from support.recipe_actions_v0 import get_action
        action = get_action('home.viewer_cell_review')
        self.assertEqual(set(action.answers), {'settings', 'bundle?'})
        row = {'do': action.id, 'with': {'settings': {'columns': ['A', 'B']}}}
        self.recipe.check({'name': 'review', 'steps': [row]})
        with patch.object(cell_review, 'prepare') as prepare:
            with self.recipe.collection(), self.recipe.step(action.id, row, recording=True):
                state = object()
                result = self.controler.startup_cell_review(state, settings=row['with']['settings'])
        self.assertIs(result, state)
        prepare.assert_not_called()

    def test_wrapper_uses_active_data_folder_and_records_settings_and_html(self):
        state = Mock(data_folder=Path('active_project'))
        settings = {'columns': ['A', 'B']}
        result = {'settings': settings, 'settings_path': 'bundle/cell_review_settings.js',
                  'html': 'bundle/cell_review.html'}
        row = {'do': 'home.viewer_cell_review', 'with': {'settings': settings, 'bundle': 'old_viewer'}}
        with patch.object(cell_review, 'prepare', return_value=result) as prepare, \
             patch.object(self.controler, 'invalidate_project_config') as invalidate, \
             patch.object(self.controler.io, 'iprint'):
            with self.recipe.step('home.viewer_cell_review', row) as owner:
                actual = self.controler.startup_cell_review(state, settings=settings, bundle='old_viewer')
        prepare.assert_called_once_with(state.data_folder, settings, bundle='old_viewer')
        invalidate.assert_called_once_with(state.data_folder)
        self.assertIs(actual, result)
        self.assertEqual(owner.outputs, [result['settings_path'], result['html']])
        self.assertEqual(owner.scope['viewer_cell_review_settings'], settings)


if __name__ == '__main__':
    unittest.main()
