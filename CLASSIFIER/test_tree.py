"""Tree models: projection, resolution guards, warm start, lineage, and one synthetic end-to-end run."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
import pandas as pd
import tifffile
import torch

from CLASSIFIER.tree import catalogue as cat
from CLASSIFIER.tree.populations import IN, OUT, UNKNOWN, Populations, project
from CLASSIFIER.tree.training import DEFAULT_POPULATIONS

POPS = Populations(DEFAULT_POPULATIONS)


def counts(rows):
    return pd.DataFrame(rows, columns=['source_label', 'train', 'val', 'test']).set_index('source_label')


def entry(model_id, applies_to, inputs, outputs, task=None):
    return {'model_id': model_id, 'applies_to': applies_to, 'inputs': inputs, 'outputs': outputs,
            'class_names': outputs, 'task': task or model_id,
            'training_compositions': [{'source': 's', 'superstains': {i: [i.lower()] for i in inputs}}],
            'checkpoint': {'resolved': f'{model_id}.pt', 'sha256': '0'},
            'preprocessing': {'target_um_per_px': .5, 'upper_percentile': 99.5, 'background': {}}}


PANEL = {'superstains': {'NUC': ['nuc'], 'IMMUNE': ['immune'], 'EPI': ['epi'], 'CD4': ['cd4'], 'CD8': ['cd8']}}
MARKERS = ['nuc', 'immune', 'epi', 'cd4', 'cd8']


class Projection(unittest.TestCase):
    def test_relations_and_scoped_residual(self):
        self.assertEqual(POPS.relation('B', 'NOT_CD4_NOT_CD8'), IN)
        self.assertEqual(POPS.relation('T', 'NOT_CD4_NOT_CD8'), UNKNOWN)   # T could be CD4
        self.assertEqual(POPS.relation('NERVE', 'NOT_IMMUNE_NOT_EPI'), IN)
        self.assertEqual(POPS.relation('EPI', 'NOT_IMMUNE_NOT_EPI'), OUT)
        self.assertEqual(POPS.relation('LYMPHOID', 'T'), UNKNOWN)

    def test_not_affirmative_labels_affirm_only_their_parent(self):
        from CLASSIFIER.tree.training import populations_path
        pops = Populations(populations_path('populations_v6.json'))
        self.assertTrue(pops.compatible('NOT_MYELOID_NOT_LYMPHOID', 'CD4_T'))   # resolved further, not wrong
        self.assertFalse(pops.compatible('NOT_MYELOID_NOT_LYMPHOID', 'EPI'))    # contradicts IMMUNE
        self.assertFalse(pops.compatible('MYELOID', 'CD4_T'))                   # coarse label still binds
        self.assertTrue(pops.compatible('T', 'CD8_T'))
        self.assertFalse(pops.compatible('EPI', 'NOT_IMMUNE_NOT_EPI'))
        self.assertEqual(pops.relation('NOT_MYELOID_NOT_LYMPHOID', 'IMMUNE'), IN)  # membership unchanged

    def test_coarse_label_stops_unless_excluded(self):
        spec = {'id': 'lym', 'applies_to': 'LYMPHOID', 'outputs': ['CD4_T', 'CD8_T', 'NOT_CD4_NOT_CD8']}
        table = counts([['cd4', 5, 5, 5], ['cd8', 5, 5, 5], ['b', 5, 5, 5], ['cd7', 1, 1, 1], ['epi', 9, 9, 9]])
        labels = {'cd4': 'CD4_T', 'cd8': 'CD8_T', 'b': 'B', 'cd7': 'LYMPHOID', 'epi': 'EPI'}
        with self.assertRaisesRegex(ValueError, 'map to no single output'):
            project(spec, POPS, labels, table)
        mapping, rows = project({**spec, 'exclude': {'LYMPHOID': 'unresolved'}}, POPS, labels, table)
        self.assertEqual(mapping, {'cd4': 'CD4_T', 'cd8': 'CD8_T', 'b': 'NOT_CD4_NOT_CD8', 'cd7': None, 'epi': None})
        with self.assertRaisesRegex(ValueError, 'no labelled cells'):
            project({**spec, 'exclude': {'LYMPHOID': 'x', 'NK': 'y'}}, POPS, labels, table)

    def test_overlapping_outputs_and_empty_output_stop(self):
        table = counts([['t', 5, 5, 5], ['cd4', 5, 5, 5]])
        with self.assertRaisesRegex(ValueError, 'overlap'):
            project({'id': 'x', 'applies_to': 'LYMPHOID', 'outputs': ['T', 'CD4_T']}, POPS,
                    {'t': 'CD8_T', 'cd4': 'CD4_T'}, table)
        with self.assertRaisesRegex(ValueError, 'no val cells'):
            project({'id': 'x', 'applies_to': 'T', 'outputs': ['CD4_T', 'CD8_T']}, POPS, {'t': 'CD8_T', 'cd4': 'CD4_T'},
                    counts([['t', 5, 0, 5], ['cd4', 5, 5, 5]]))


class Resolution(unittest.TestCase):
    def test_superset_pin_and_conflicts(self):
        root3 = entry('root3', 'CELL', ['NUC', 'IMMUNE', 'EPI'], ['IMMUNE', 'EPI', 'NOT_IMMUNE_NOT_EPI'])
        root2 = entry('root2', 'CELL', ['NUC', 'IMMUNE'], ['IMMUNE', 'EPI', 'NOT_IMMUNE_NOT_EPI'])
        lym48 = entry('lym48', 'IMMUNE', ['NUC', 'CD4', 'CD8'], ['CD4_T', 'CD8_T', 'NOT_CD4_NOT_CD8'])
        graph = cat.resolve({m['model_id']: m for m in (root3, root2, lym48)}, PANEL, MARKERS, POPS)
        self.assertEqual([n['model_id'] for n in graph['nodes']], ['root3', 'lym48'])
        self.assertEqual(graph['nodes'][0]['reason'], 'inputs are a strict superset of the alternatives')
        twin = entry('root3b', 'CELL', ['NUC', 'IMMUNE', 'EPI'], ['IMMUNE', 'EPI', 'NOT_IMMUNE_NOT_EPI'])
        models = {m['model_id']: m for m in (root3, twin)}
        with self.assertRaisesRegex(ValueError, 'pin one'):
            cat.resolve(models, PANEL, MARKERS, POPS)
        graph = cat.resolve(models, {**PANEL, 'pin': {'CELL': 'root3b'}}, MARKERS, POPS)
        self.assertEqual(graph['nodes'][0]['model_id'], 'root3b')
        with self.assertRaisesRegex(ValueError, 'never establishes'):
            cat.resolve(models, {**PANEL, 'pin': {'CELL': 'root3', 'T': 'root3b'}}, MARKERS, POPS)

    def test_route_skips_a_level(self):
        root = entry('root', 'CELL', ['NUC', 'IMMUNE', 'EPI'], ['IMMUNE', 'EPI', 'NOT_IMMUNE_NOT_EPI'])
        imm = entry('imm', 'IMMUNE', ['NUC', 'IMMUNE'], ['MYELOID', 'LYMPHOID'])
        split = entry('split', 'LYMPHOID', ['NUC', 'CD4', 'CD8'], ['T_B', 'NK_PLASMA'])
        tsub = entry('tsub', 'T', ['NUC', 'CD4', 'CD8'], ['CD4_T', 'CD8_T'])
        tb = entry('tb', 'T_B', ['NUC', 'CD4'], ['T', 'B'])
        models = {m['model_id']: m for m in (root, imm, split, tb, tsub)}
        from CLASSIFIER.tree.training import populations_path
        pops = Populations(populations_path('populations_v4.json'))   # has the T_B grouping
        graph = cat.resolve(models, {**PANEL, 'route': {'LYMPHOID': 'T_B'}}, MARKERS, pops)
        self.assertEqual([n['model_id'] for n in graph['nodes']], ['root', 'imm', 'tb', 'tsub'])
        self.assertEqual(graph['routes'], [{'from': 'LYMPHOID', 'to': 'T_B', 'parent_model': 'imm'}])
        self.assertEqual(graph['nodes'][2]['via_route'], 'LYMPHOID')
        self.assertIn(('LYMPHOID', 'split', 'panel routes LYMPHOID to T_B'), graph['rejected'])
        self.assertNotIn('LYMPHOID', [l['population'] for l in graph['leaves']])
        with self.assertRaisesRegex(ValueError, 'positive population inside'):
            cat.resolve(models, {**PANEL, 'route': {'LYMPHOID': 'MYELOID'}}, MARKERS, pops)
        with self.assertRaisesRegex(ValueError, 'Routes for populations the tree never establishes'):
            cat.resolve({k: v for k, v in models.items() if k != 'imm'}, {**PANEL, 'route': {'LYMPHOID': 'T_B'}},
                        MARKERS, pops)   # without the immune model, LYMPHOID is never established

    def test_missing_marker_repeated_population_task_collision(self):
        root = entry('root', 'CELL', ['NUC', 'IMMUNE', 'EPI'], ['IMMUNE', 'EPI', 'NOT_IMMUNE_NOT_EPI'])
        with self.assertRaisesRegex(ValueError, 'does not supply'):
            cat.resolve({'root': root}, PANEL, ['nuc', 'immune'], POPS)
        a = entry('a', 'IMMUNE', ['NUC', 'CD4'], ['CD4_T', 'MYELOID'])
        b = entry('b', 'EPI', ['NUC', 'CD8'], ['CD4_T', 'CD8_T'])
        with self.assertRaisesRegex(ValueError, 'established twice'):
            cat.resolve({m['model_id']: m for m in (root, a, b)}, PANEL, MARKERS, POPS)
        a = entry('a', 'IMMUNE', ['NUC', 'CD4'], ['CD4_T', 'MYELOID'], task='same')
        b = entry('b', 'EPI', ['NUC', 'CD8'], ['DC', 'CD8_T'], task='same')
        with self.assertRaisesRegex(ValueError, 'Task column'):
            cat.resolve({m['model_id']: m for m in (root, a, b)}, PANEL, MARKERS, POPS)


class WarmStartAndLineage(unittest.TestCase):
    def test_transfer_copies_by_superstain_name(self):
        from CLASSIFIER import train
        from CLASSIFIER.config import CONFIG
        base_cfg = {**CONFIG, 'model': {**CONFIG['model']}, 'device': 'cpu'}
        torch.manual_seed(0)
        base = train.build_model(base_cfg['model'])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'base.pt'
            torch.save({'state_dict': base.state_dict(), 'config': base_cfg}, path)
            cfg = {**base_cfg, 'marker_groups': {'NUC': ['a'], 'CD4': ['b'], 'IMMUNE': ['c'], 'CD8': ['d']},
                   'class_names': ['X', 'Y'], 'model': {**base_cfg['model'], 'input_channels': 4, 'class_count': 2}}
            child = train.build_model(cfg['model'])
            fresh = {k: v.clone() for k, v in child.state_dict().items()}
            log = train.warm_start_transfer(child, cfg, path)
        state, old = child.state_dict(), base.state_dict()
        conv = 'down.0.0.weight'
        torch.testing.assert_close(state[conv][:, 0], old[conv][:, 0])   # NUC
        torch.testing.assert_close(state[conv][:, 2], old[conv][:, 1])   # IMMUNE
        torch.testing.assert_close(state[conv][:, 1], fresh[conv][:, 1])  # CD4: fresh
        torch.testing.assert_close(state['head.weight'], fresh['head.weight'])
        torch.testing.assert_close(state['down.1.0.weight'], old['down.1.0.weight'])
        self.assertEqual(log['unused_base_channels'], ['EPI'])

    def test_lineage_overlap_stops(self):
        with tempfile.TemporaryDirectory() as folder:
            results = Path(folder) / 'run' / 'results'
            results.mkdir(parents=True)
            pd.DataFrame({'scene_id': ['s__a', 's__b', 's__c'], 'split': ['train', 'val', 'test']}).to_csv(
                results / 'manifest.csv', index=False)
            (results / 'config.json').write_text('{}')
            ok = cat.check_lineage({'train': ['s__a'], 'val': ['s__b'], 'test': ['s__c']}, results / 'best.pt')
            self.assertEqual(ok['test'], ['s__c'])
            with self.assertRaisesRegex(ValueError, 'Split overlap'):
                cat.check_lineage({'train': ['s__c'], 'val': ['s__b'], 'test': ['s__a']}, results / 'best.pt')


# ---------------------------------------------------------------- synthetic end to end
LABELS = {'CD4 T': ['CD45', 'CD3', 'CD4'], 'CD8 T': ['CD45', 'CD3', 'CD8'], 'B': ['CD45', 'CD19'],
          'Mac': ['CD45', 'CD68'], 'Epi': ['PanCK'], 'Endo': ['CD31']}
LABEL_MAP = {'CD4 T': 'CD4_T', 'CD8 T': 'CD8_T', 'B': 'B', 'Mac': 'MACROPHAGE', 'Epi': 'EPI', 'Endo': 'ENDOTHELIAL'}
SYN_MARKERS = ['DAPI', 'CD45', 'CD3', 'CD4', 'CD8', 'CD19', 'CD68', 'PanCK', 'CD31']


def write_synthetic_store(root, scenes=(('s0', 'train'), ('s1', 'train'), ('s2', 'val'), ('s3', 'test')), size=96):
    rng = np.random.default_rng(3)
    rows = []
    (root / 'masks').mkdir(parents=True)
    for scene_id, split in scenes:
        folder = root / 'images' / scene_id
        folder.mkdir(parents=True)
        mask = np.zeros((size, size), np.uint16)
        planes = {m: rng.uniform(0, 30, (size, size)).astype(np.float32) for m in SYN_MARKERS}
        cell = 0
        for y in range(6, size - 6, 12):
            for x in range(6, size - 6, 12):
                cell += 1
                label = list(LABELS)[len(rows) % len(LABELS)]
                mask[y - 4:y + 4, x - 4:x + 4] = cell
                planes['DAPI'][y - 3:y + 3, x - 3:x + 3] += 800
                for marker in LABELS[label]:
                    planes[marker][y - 4:y + 4, x - 4:x + 4] += 600
                rows.append({'fov': scene_id, 'labels': cell, 'source_label': label})
        for marker, plane in planes.items():
            tifffile.imwrite(folder / f'{marker}.tif', plane.astype(np.uint16))
        tifffile.imwrite(root / 'masks' / f'{scene_id}.tif', mask)
    pd.DataFrame(rows).to_csv(root / 'labels.csv', index=False)
    pd.DataFrame([{'scene_id': s, 'split': split} for s, split in scenes]).to_csv(root / 'splits.csv', index=False)
    pd.DataFrame({'source_label': list(LABEL_MAP), 'population': list(LABEL_MAP.values())}).to_csv(
        root / 'populations.csv', index=False)


def source(root, groups):
    return {'id': 'syn', 'adapter': 'classified_csv', 'image_root': str(root / 'images'),
            'mask_root': str(root / 'masks'), 'labels_csv': str(root / 'labels.csv'), 'split_file': str(root / 'splits.csv'),
            'scene_column': 'fov', 'object_column': 'labels', 'label_column': 'source_label',
            'marker_patterns': {m: '{scene_id}/' + m + '.tif' for m in SYN_MARKERS},
            'marker_groups': groups, 'mask_pattern': '{scene_id}.tif', 'source_um_per_px': 0.5,
            'resolution_note': 'synthetic'}


class PlaneStoreEquivalence(unittest.TestCase):
    def test_store_planes_equal_tiff_staging(self):
        from CLASSIFIER import data, prepare_classified
        from CLASSIFIER.plane_store import PlaneStore
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            write_synthetic_store(root, scenes=(('s0', 'train'),), size=48)
            table = pd.read_csv(root / 'labels.csv').rename(columns={'labels': 'ObjectNumber', 'source_label': 'class'})
            markers = {m: root / 'images' / 's0' / f'{m}.tif' for m in ['DAPI', 'CD45']}
            cfg = {'target_um_per_px': 0.4, 'background': {'CD45': 5.0}, 'upper_percentile': 99.5}
            args = ('s0', markers, root / 'masks' / 's0.tif', None, {c: c for c in LABELS}, 0.5, 0.4, 'x')
            plain, _ = prepare_classified.prepare(root / 'plain', *args, table=table)
            store = PlaneStore(root / 'cache')
            normalization = {'background': cfg['background'], 'upper_percentile': cfg['upper_percentile']}
            stored, _ = prepare_classified.prepare(root / 'stored', *args, table=table, store=store,
                                                   normalization=normalization)
            again, _ = prepare_classified.prepare(root / 'again', *args, table=table, store=store,
                                                  normalization=normalization)
            self.assertEqual((store.misses, store.hits), (3, 3))  # mask + 2 markers, then all reused
            a, b = data.normalize_scene(plain, cfg), data.normalize_scene(again, cfg)
            np.testing.assert_array_equal(a[2], b[2])
            for m in markers:
                np.testing.assert_array_equal(a[1][m], b[1][m])
            self.assertEqual([s['upper'] for s in a[5]], [s['upper'] for s in b[5]])
            with self.assertRaisesRegex(ValueError, 'other settings'):
                data.normalize_scene(stored, {**cfg, 'upper_percentile': 99.0})
            del a, b  # release memory maps so Windows can delete the folder
            import gc
            gc.collect()


class TuneMultiSource(unittest.TestCase):
    def test_tune_on_two_stores_with_own_label_maps_and_markers(self):
        from CLASSIFIER import run_project
        quiet = lambda *a, **k: None
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            write_synthetic_store(root / 'a')
            write_synthetic_store(root / 'b', scenes=(('t0', 'train'), ('t1', 'val'), ('t2', 'test')))
            labels = pd.read_csv(root / 'b' / 'labels.csv')
            labels['source_label'] = labels.source_label.replace({'Epi': 'Tumour', 'Endo': 'Vessel', 'B': 'Bcell'})
            labels.to_csv(root / 'b' / 'labels.csv', index=False)
            pd.DataFrame({'source_label': ['CD4 T', 'CD8 T', 'Bcell', 'Mac', 'Tumour', 'Vessel'],
                          'population': ['CD4_T', 'CD8_T', '', 'MACROPHAGE', 'EPI', 'ENDOTHELIAL']}).to_csv(
                root / 'b' / 'populations.csv', index=False)
            runs, catalogue = root / 'runs', root / 'catalogue'
            training = {'epochs': None, 'steps': 2, 'batch_size': 2, 'validate_every': 2, 'log_every': 2,
                        'device': 'cpu', 'threads': 1, 'seed': 7}
            inference = {'inference_tile_px': 64, 'inference_overlap': 16, 'debug_scenes': 0}
            spec = {'task': 'major', 'applies_to': 'CELL', 'outputs': ['IMMUNE', 'EPI', 'NOT_IMMUNE_NOT_EPI'],
                    'catalogue': str(catalogue)}
            run_project.main('train_test', sources=[source(root / 'a', {'NUC': ['DAPI'], 'IMMUNE': ['CD45'], 'EPI': ['PanCK']})],
                             project_root=str(root), output_root=str(runs), run_name='root', print_fn=quiet,
                             training=training, inference=inference,
                             tree_model={**spec, 'id': 'root', 'label_map': str(root / 'a' / 'populations.csv')})
            a = source(root / 'a', {'NUC': ['DAPI'], 'IMMUNE': ['CD45'], 'EPI': ['PanCK']})
            a['split_file'] = None
            a['scenes'] = [{'scene_id': 's0', 'split': 'train'}]   # replay: train scenes only
            a.pop('split_file')
            a.update(id='a', dataset_role='replay')
            b = source(root / 'b', {'NUC': ['DAPI'], 'IMMUNE': ['CD3'], 'EPI': ['PanCK']})   # other IMMUNE marker
            b['id'] = 'b'
            maps = {'a': str(root / 'a' / 'populations.csv'), 'b': str(root / 'b' / 'populations.csv')}
            run_project.main('tune_test', sources=[a, b], checkpoint='run:root', project_root=str(root),
                             output_root=str(runs), run_name='root_tuned', print_fn=quiet,
                             training={**training, 'epochs': 1, 'replay_fraction': 0.5}, inference=inference,
                             tree_model={**spec, 'id': 'root_tuned', 'label_map': maps})
            manifest = json.loads((catalogue / 'root_tuned.json').read_text())
            self.assertIsNotNone(manifest['provenance']['tuned_from'])
            self.assertEqual(sorted(c['source'] for c in manifest['training_compositions']), ['a', 'b'])
            formed = manifest['label_projection']['outputs_formed_by']
            self.assertIn('Tumour', formed['EPI'])
            self.assertIn('Vessel', formed['NOT_IMMUNE_NOT_EPI'])
            self.assertNotIn('Bcell', formed['IMMUNE'])   # dropped by store b's map
            # A label two stores map differently stops the run.
            pd.DataFrame({'source_label': ['CD4 T', 'CD8 T', 'Bcell', 'Mac', 'Tumour', 'Vessel'],
                          'population': ['CD4_T', 'CD8_T', '', 'B', 'EPI', 'ENDOTHELIAL']}).to_csv(
                root / 'b' / 'populations.csv', index=False)
            with self.assertRaisesRegex(ValueError, "Label 'Mac' maps to MACROPHAGE in one source"):
                run_project.main('tune_test', sources=[a, b], checkpoint='run:root', project_root=str(root),
                                 output_root=str(runs), run_name='root_tuned2', print_fn=quiet,
                                 training=training, inference=inference,
                                 tree_model={**spec, 'id': 'root_tuned2', 'label_map': maps})


class EndToEnd(unittest.TestCase):
    def test_train_three_models_then_forward_and_score(self):
        from CLASSIFIER import run_project
        quiet = lambda *a, **k: None
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            write_synthetic_store(root / 'store')
            runs, catalogue = root / 'runs', root / 'catalogue'
            training = {'epochs': None, 'steps': 4, 'batch_size': 2, 'validate_every': 4, 'log_every': 2,
                        'device': 'cpu', 'threads': 1, 'seed': 7, 'cache_dir': str(root / 'cache')}
            inference = {'inference_tile_px': 64, 'inference_overlap': 16, 'debug_scenes': 1}
            models = [
                ('root', 'major', 'CELL', ['IMMUNE', 'EPI', 'NOT_IMMUNE_NOT_EPI'],
                 {'NUC': ['DAPI'], 'IMMUNE': ['CD45'], 'EPI': ['PanCK']}, None),
                ('immune', 'immune_major', 'IMMUNE', ['MYELOID', 'LYMPHOID'],
                 {'NUC': ['DAPI'], 'MYELOID': ['CD68'], 'LYMPHOID': ['CD3', 'CD19']}, 'run:root'),
                ('lym48', 'lym_48', 'LYMPHOID', ['CD4_T', 'CD8_T', 'NOT_CD4_NOT_CD8'],
                 {'NUC': ['DAPI'], 'CD4': ['CD4'], 'CD8': ['CD8']}, 'run:root'),
            ]
            for model_id, task, applies_to, outputs, groups, warm in models:
                run_project.main('train_test', sources=[source(root / 'store', groups)], project_root=str(root),
                    output_root=str(runs), run_name=model_id, print_fn=quiet,
                    training={**training, **({'warm_start': warm} if warm else {})}, inference=inference,
                    tree_model={'id': model_id, 'task': task, 'applies_to': applies_to, 'outputs': outputs,
                                'label_map': str(root / 'store' / 'populations.csv'), 'catalogue': str(catalogue)})
            # run caches removed after success; the shared plane store stays and was reused across models
            self.assertEqual([p.name for p in (root / 'cache').iterdir()], ['plane_store_v1'])
            store = root / 'cache' / 'plane_store_v1'
            self.assertEqual(len(list((store / 'mask').iterdir())), 4)
            self.assertEqual(len(list((store / 'marker').iterdir())), 9 * 4)  # every source marker x 4 scenes, once
            # Fit check as in recipes: predict the TRAIN split with literal projected labels.
            proj = pd.read_csv(next(runs.glob('lym48_*')) / 'label_projection.csv')
            fit_source = source(root / 'store', models[2][4])
            fit_source.update(label_mode='literal', label_mapping={
                r.source_label: (r.outcome if r.outcome in models[2][3] else None) for r in proj.itertuples()})
            fit = run_project.main('predict', sources=[fit_source], project_root=str(root), output_root=str(runs),
                                   checkpoint='run:lym48', run_name='lym48_trainfit', print_fn=quiet,
                                   training={'device': 'cpu', 'threads': 1},
                                   inference={'prediction_split': 'train', 'deployment_reports': False})
            fit_metrics = json.loads((fit / 'metrics.json').read_text())
            self.assertGreater(fit_metrics['labelled_cells'], 0)
            self.assertEqual(fit_metrics['class_order'], models[2][3])
            manifest = json.loads((catalogue / 'lym48.json').read_text())
            self.assertEqual(list(manifest['label_projection']['outputs_formed_by']['NOT_CD4_NOT_CD8']), ['B'])
            self.assertFalse(manifest['preprocessing']['marker_drop'])
            self.assertIsNotNone(manifest['provenance']['warm_start'])
            transfer = json.loads(Path(manifest['provenance']['warm_start']['transfer_log']).read_text())
            self.assertEqual(transfer['first_conv_channels']['NUC'][:6], 'copied')
            self.assertEqual(transfer['first_conv_channels']['CD4'][:5], 'fresh')
            from CLASSIFIER.tree import forward
            panel = {'superstains': {'NUC': ['DAPI'], 'IMMUNE': ['CD45'], 'EPI': ['PanCK'], 'MYELOID': ['CD68'],
                                     'LYMPHOID': ['CD3', 'CD19'], 'CD4': ['CD4'], 'CD8': ['CD8']}}
            src = source(root / 'store', None)
            del src['marker_groups']
            out = forward.main({'sources': [src], 'catalogue': str(catalogue), 'use_status': ['candidate'],
                                'panel': panel, 'label_map': str(root / 'store' / 'populations.csv'),
                                'output_root': str(runs), 'run_name': 'tree',
                                'inference': {'inference_tile_px': 64, 'inference_overlap': 16, 'debug_scenes': 1,
                                              'cache_dir': str(root / 'cache')}},
                               print_fn=quiet)
            cells = pd.read_csv(out / 'predictions.csv')
            metrics = json.loads((out / 'metrics.json').read_text())
            lock = json.loads((out / 'run_lock.json').read_text())
            from controler import load_triplet
            df, obs, dfxy = load_triplet(out / 'das_triplet', 'tree', normalize_labels=False, strict_alignment=True)
            self.assertEqual(len(obs), len(cells))
            self.assertEqual(list(dfxy.columns), ['DAPI_X', 'DAPI_Y'])
            self.assertIn('CD45_Cell_Intensity_Average', df)
            self.assertTrue(obs.predicted_class.eq(cells.population.to_numpy()).all())
            self.assertEqual(set(obs.predicted_lym_48) - {'not routed'}, {'CD4_T', 'CD8_T', 'NOT_CD4_NOT_CD8'})
            self.assertFalse(any(c.startswith('p|') or c.startswith('prob_') for c in obs))
            self.assertTrue(df['prob_lym48_CD4_T'].eq(0).sum() > 0 and df.notna().all().all())
            self.assertTrue((out / 'tree_scored.png').is_file())
            self.assertTrue((out / 'tree_panel_scored.png').is_file() and (out / 'tree.png').is_file())
            panel = pd.read_csv(out / 'tree_panel_scored.csv')
            self.assertEqual(set(panel.model), {n['model_id'] for n in lock['graph']['nodes']})
            self.assertIn('in_tree_f1', panel)
            # A panel route skips a level: every IMMUNE cell goes straight to LYMPHOID (no immune model).
            routed_panel = {'superstains': {'NUC': ['DAPI'], 'IMMUNE': ['CD45'], 'EPI': ['PanCK'],
                                            'CD4': ['CD4'], 'CD8': ['CD8']}, 'route': {'IMMUNE': 'LYMPHOID'}}
            out2 = forward.main({'sources': [src], 'catalogue': str(catalogue), 'use_status': ['candidate'],
                                 'panel': routed_panel, 'label_map': str(root / 'store' / 'populations.csv'),
                                 'output_root': str(runs), 'run_name': 'tree_routed',
                                 'inference': {'inference_tile_px': 64, 'inference_overlap': 16, 'debug_scenes': 0}},
                                print_fn=quiet)
            routed_cells = pd.read_csv(out2 / 'predictions.csv')
            lymph = routed_cells.major.eq('IMMUNE')
            self.assertTrue(lymph.any() and routed_cells.loc[lymph, 'path'].str.contains('route:LYMPHOID').all())
            self.assertTrue(routed_cells.loc[lymph, 'lym_48'].notna().all())
            self.assertNotIn('immune_major', routed_cells)
            self.assertEqual(len(list((store / 'marker').iterdir())), 9 * 4)  # forward reused, computed none
        self.assertEqual([n['model_id'] for n in lock['graph']['nodes']], ['root', 'immune', 'lym48'])
        leaves = {l['population']: l['stop_reason'] for l in lock['graph']['leaves']}
        self.assertEqual(leaves['NOT_IMMUNE_NOT_EPI'], 'no model for population')
        self.assertEqual(set(cells.status), {'predicted'})
        routed = cells.loc[cells.immune_major.notna()]
        self.assertTrue(routed.major.eq('IMMUNE').all())          # only IMMUNE calls reach the child
        self.assertTrue(cells.loc[cells.lym_48.notna(), 'immune_major'].eq('LYMPHOID').all())
        np.testing.assert_allclose(cells.path_score, np.prod(
            [cells[[c for c in cells if c.startswith(f'p|{m}|')]].max(axis=1).fillna(1)
             for m in ('root', 'immune', 'lym48')], axis=0), rtol=1e-5)
        self.assertEqual(metrics['tree']['labelled_cells'], len(cells))  # every synthetic label maps to a leaf
        self.assertEqual(set(metrics['nodes']), {'root', 'immune', 'lym48'})


if __name__ == '__main__':
    unittest.main()
