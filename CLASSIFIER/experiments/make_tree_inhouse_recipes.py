"""Tree baseline and shared-branch tuning on the in-house AL PDAC and BCC mIHC stores.

Writes recipe tree_inhouse_v1:
  1. baseline: the Pan-M v3 tree forwarded (no training) on the AL and BCC test splits
  2. tune the shared branches (root, immune_major, myeloid_sub, tb) on AL + BCC, with Pan-M
     train scenes as replay so the Pan-M behaviour is not overwritten
  3. tuned tree forwarded on AL, BCC and the Pan-M test split (forgetting check)
  4. per-scene DAS viewers for the tuned tree runs (subset of scenes and markers)
Study-specific branches (split, nkp, t_subset on AL) stay at their Pan-M v3 weights here.

Test ROIs are the same as the E-series in-house recipes (make_inhouse_recipes.py: seeded
whole-slide splits), so results compare. Each dataset's panel maps the model superstain
names onto that dataset's own markers; labels map through each store's populations_v1.csv
(written from the study gating configs, ambiguous/other classes dropped).

    python CLASSIFIER/experiments/make_tree_inhouse_recipes.py
"""
from copy import deepcopy
import json
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_inhouse_recipes import slide_splits  # noqa: E402  same seeded splits as E0-E3

SHARE = '//rdsdcw.ohsu.edu/Coussens-secure/Multiplex_IHC_studies'
UNC = r'\\rdsdcw.ohsu.edu\Coussens-secure\Multiplex_IHC_studies'
PROJECT = SHARE + '/Isaac_Youm/CLASSIFIER_PROJECT'
RUNS = PROJECT + '/runs'
CATALOGUE = PROJECT + '/models/catalogue'
UNC_RUNS = RUNS.replace('/', chr(92))
DATA = SHARE + '/Isaac_Youm/CLASSIFIER_DATA'
CACHE = '/home/lab/youm/classifier_cache'
POPS = 'populations_v3.json'
NAME = 'tree_inhouse_v1'

# Superstain name -> markers, per dataset. Names are the models' inputs; markers are each panel's.
PANM = {
    'NUC': ['DRAQ5'], 'IMMUNE': ['CD45', 'CD3'], 'EPI': ['Cytokeratin'], 'STROMAL': ['aSMA', 'CD31', 'CD90'],
    'MYELOID': ['CD163', 'CD11c', 'CD16'], 'LYMPHOID': ['CD3', 'CD21', 'CD161', 'CD138'],
    'TB': ['CD3', 'CD21'], 'NKP': ['CD161', 'CD16', 'CD138'], 'T': ['CD3'], 'B': ['CD21'],
    'NK': ['CD161', 'CD16'], 'PLASMA': ['CD138'], 'CD4': ['CD4'], 'CD8': ['CD8'],
    'MAC': ['CD163', 'CD206'], 'DC': ['CD11c', 'HLADR'], 'NEUT': ['CD16'],
    'ENDO': ['CD31'], 'LYMPH': ['Podoplanin'], 'SMOOTH': ['aSMA'], 'STROMA': ['CD90'], 'RESID': ['CD117', 'Synaptophysin'],
}
AL = {
    'NUC': ['H2B'], 'IMMUNE': ['CD45', 'CD3'], 'EPI': ['PANCK'], 'STROMAL': ['ASMA'],
    'MYELOID': ['CD68', 'CD11C', 'NE'], 'LYMPHOID': ['CD3', 'CD20', 'CD56', 'CD138'],
    'TB': ['CD3', 'CD20'], 'NKP': ['CD56', 'CD138'], 'T': ['CD3'], 'B': ['CD20'],
    'NK': ['CD56'], 'PLASMA': ['CD138', 'CD38'], 'CD4': ['CD4'], 'CD8': ['CD8'],
    'MAC': ['CD68', 'CD163'], 'DC': ['CD11C', 'HLAII'], 'NEUT': ['NE'],
}
BCC = {
    'NUC': ['DSDNA'], 'IMMUNE': ['CD45', 'CD3'], 'EPI': ['PANCK'], 'STROMAL': ['SMA'],
    'MYELOID': ['CD68', 'CD11C', 'CD66B'], 'LYMPHOID': ['CD3', 'CD20'],
    'T': ['CD3'], 'B': ['CD20'],
    'MAC': ['CD68', 'CD163'], 'DC': ['CD11C', 'HLAII'], 'NEUT': ['CD66B'],
}
# Shared branches: both studies can supply every input and label. (model to tune, id, task, applies_to, outputs, inputs)
SHARED = [
    ('panm_root_v3', 'major', 'CELL', ['IMMUNE', 'EPI', 'NOT_IMMUNE_NOT_EPI'], ['IMMUNE', 'EPI', 'STROMAL']),
    ('panm_immune_major_v2', 'immune_major', 'IMMUNE', ['MYELOID', 'LYMPHOID'], ['MYELOID', 'LYMPHOID']),
    ('panm_myeloid_sub_v3', 'myeloid_sub', 'MYELOID', ['MACROPHAGE', 'DC', 'NEUTROPHIL'], ['MAC', 'DC', 'NEUT']),
    ('panm_tb_v2', 'tb_sub', 'T_B', ['T', 'B'], ['T', 'B']),
]
TUNED = {parent: 'inh1_' + parent.removeprefix('panm_') for parent, *_ in SHARED}   # e.g. inh1_root_v3
CD7 = {'LYMPHOID': 'CD7+ Immune: lymphoid, T vs NK not resolved in the source'}
PANM_V3 = {'CELL': 'panm_root_v3', 'IMMUNE': 'panm_immune_major_v2', 'LYMPHOID': 'panm_lymphoid_split_v2',
           'T_B': 'panm_tb_v2', 'NK_PLASMA': 'panm_nkp_v2', 'MYELOID': 'panm_myeloid_sub_v3',
           'NOT_IMMUNE_NOT_EPI': 'panm_stroma_sub_v3', 'T': 'panm_t_subset_v2'}
TUNE = {'epochs': 3, 'batch_size': 16, 'device': 'cuda', 'threads': 8, 'seed': 7, 'log_every': 100,
        'replay_fraction': 0.25, 'cache_dir': CACHE}
FORWARD = {'prediction_split': 'test', 'device': 'cuda', 'threads': 8, 'inference_tile_px': 256,
           'inference_overlap': 64, 'debug_scenes': 2, 'cache_dir': CACHE}


def patterns(markers, nuclear):
    """Marker files by identity (cycle numbers vary by slide); the nuclear stain is the mask's own image."""
    return {m: '{slide}/Processed/{roi}/{nuclear_filename}' if m == nuclear else
            '{slide}/Processed/{roi}/V*_' + m + '_{roi}.tif*' for m in markers}


def al_source(groups):
    labels = pd.read_csv(UNC + r'\Isaac_Youm\CLASSIFIER_DATA\inhouse\al_pdac_mihc\labels.csv',
                         usecols=['slide', 'slide_scene']).drop_duplicates()
    split = slide_splits(labels.groupby('slide').size().to_dict(), 4, 2)   # as make_inhouse_recipes.al_source
    slides = SHARE + '/UCSD_AndyLowey_Lustgarten/OHSU_mIHC_UCSD_Lowey/Batch1/Slides'
    markers = list(dict.fromkeys(m for ms in groups.values() for m in ms))
    return {'id': 'al_pdac', 'adapter': 'classified_csv', 'image_root': slides, 'mask_root': slides,
            'labels_csv': DATA + '/inhouse/al_pdac_mihc/labels.csv', 'scene_column': 'slide_scene',
            'object_column': 'ObjectNumber', 'label_column': 'class',
            'marker_patterns': patterns(markers, 'H2B'), 'marker_groups': groups,
            'mask_pattern': '{slide}/Processed/{roi}/label*.tif*', 'source_um_per_px': 0.5,
            'resolution_note': 'Assumed 0.5 um/px (same lab pipeline as AG); not verified from source metadata.',
            'scenes': [{'scene_id': r.slide_scene, 'slide': r.slide, 'roi': r.slide_scene[len(r.slide):],
                        'split': split[r.slide]} for r in labels.sort_values('slide_scene').itertuples()]}


def bcc_source(groups):
    scenes = pd.read_csv(UNC + r'\Isaac_Youm\CLASSIFIER_DATA\inhouse\bcc_mihc\scenes.csv', dtype=str)
    counts = scenes.slide.value_counts().to_dict()
    split = slide_splits({k: v for k, v in counts.items() if k != '001127'}, 25, 12)  # as make_inhouse_recipes.bcc_source
    slides = SHARE + '/BCC/BCC_matched_TMAs_and_resections/Slides/Analyzing/Lung_Liver'
    markers = list(dict.fromkeys(m for ms in groups.values() for m in ms))
    return {'id': 'bcc', 'adapter': 'classified_csv', 'image_root': slides, 'mask_root': slides,
            'labels_csv': DATA + '/inhouse/bcc_mihc/labels.csv', 'scene_column': 'slide_scene',
            'object_column': 'ObjectNumber', 'label_column': 'class',
            'marker_patterns': patterns(markers, 'DSDNA'), 'marker_groups': groups,
            'mask_pattern': '{slide}/Processed/{roi}/label*_DSDNA_{roi}.tif', 'source_um_per_px': 0.5028,
            'resolution_note': 'MPP inferred from cycle-13 SVS; assumes registered ROI retains source pixel grid.',
            'scenes': [{'scene_id': r.scene_id, 'slide': r.slide, 'roi': r.roi, 'nuclear_filename': r.nuclear_filename,
                        'split': split.get(r.slide, 'train')} for r in scenes.itertuples()
                       if r.scene_id not in EXCLUDED_ROIS]}


def panm_source(groups, replay=False):
    store = DATA + '/converted/panm_codex_colon/'
    markers = list(dict.fromkeys(m for ms in groups.values() for m in ms))
    source = {'id': 'panm_codex_colon', 'adapter': 'classified_csv',
              'image_root': DATA + '/raw/panm_codex_colon/codex_colon/raw_structured',
              'mask_root': store + 'masks', 'labels_csv': store + 'labels.csv', 'split_file': store + 'splits_v1.csv',
              'scene_column': 'fov', 'object_column': 'labels', 'label_column': 'source_label',
              'marker_patterns': {m: '{scene_id}/' + m + '.ome.tif' for m in markers}, 'marker_groups': groups,
              'mask_pattern': '{scene_id}.tif', 'source_um_per_px': 0.3774,
              'resolution_note': 'Unverified standard CODEX 20x spacing; OME files carry no physical size.'}
    if replay:
        source['dataset_role'] = 'replay'
    return source


# ROIs left out of every step, with the reason (found by checking every used marker against the mask grid).
EXCLUDED_ROIS = {'018268ROI08': 'BCC: SMA image 3979x3979 vs 4001x4001 DSDNA mask (SMA cycle not on the registered grid); '
                                'the root needs STROMAL, so the ROI cannot be used. Found 2026-12-04.'}

LABEL_MAPS = {'al_pdac': DATA + '/inhouse/al_pdac_mihc/populations_v1.csv',
              'bcc': DATA + '/inhouse/bcc_mihc/populations_v1.csv',
              'panm_codex_colon': DATA + '/converted/panm_codex_colon/populations_v1.csv'}


def only(panel, names):
    return {s: panel[s] for s in ['NUC', *names]}


def tree_step(run_name, source, panel, pins):
    source = deepcopy(source)
    source.pop('marker_groups')
    return {'do': 'home.classifier_tree', 'with': {
        'sources': [source], 'catalogue': CATALOGUE, 'use_status': ['candidate'], 'populations': POPS,
        'panel': {'superstains': panel, 'pin': pins}, 'label_map': LABEL_MAPS[source['id']],
        'output_root': RUNS, 'run_name': run_name, 'inference': deepcopy(FORWARD)}}


def viewer_step(run_name, scenes, markers):
    return {'do': 'home.classifier_tree_viewer', 'with': {
        'run': f'run:{run_name}', 'output_root': RUNS, 'scenes': scenes, 'markers': markers, 'per_scene': 'y'}}


def main():
    al_all, bcc_all = al_source(AL), bcc_source(BCC)
    al_pins = dict(PANM_V3)
    al_pins.pop('NOT_IMMUNE_NOT_EPI')   # no CD31 / Podoplanin: stroma_sub cannot run, NOT_IMMUNE_NOT_EPI is a leaf
    bcc_pins = {k: PANM_V3[k] for k in ('CELL', 'IMMUNE', 'MYELOID')}   # no NK/plasma stain: tree stops at LYMPHOID
    tuned = lambda pins: {k: TUNED.get(v, v) for k, v in pins.items()}
    steps = []
    for name, source, panel, pins in [('tree_inhouse_v1_base_al', al_all, AL, al_pins),
                                      ('tree_inhouse_v1_base_bcc', bcc_all, BCC, bcc_pins)]:
        finished = [f for f in Path(UNC_RUNS).glob(name + '_*')
                    if (f / 'das_triplet' / 'export.json').is_file()]
        if finished:
            print(f'{name}: finished run {finished[-1].name} exists; step left out')
        else:
            steps.append(tree_step(name, source, panel, pins))
    for parent, task, applies_to, outputs, inputs in SHARED:
        exclude = CD7 if applies_to == 'T_B' else {}
        spec = {'id': TUNED[parent], 'task': task, 'applies_to': applies_to, 'outputs': outputs,
                'populations': POPS, 'label_map': LABEL_MAPS, 'catalogue': CATALOGUE, **({'exclude': exclude} if exclude else {})}
        steps.append({'do': 'home.classifier', 'with': {
            'mode': 'tune_test', 'checkpoint': f'run:{parent}', 'output_root': RUNS, 'run_name': TUNED[parent],
            'sources': [al_source(only(AL, inputs)), bcc_source(only(BCC, inputs)), panm_source(only(PANM, inputs), replay=True)],
            'training': deepcopy(TUNE), 'inference': {'render_per_dataset': 1}, 'tree_model': spec}})
    steps += [tree_step('tree_inhouse_v1_tuned_al', al_all, AL, tuned(al_pins)),
              tree_step('tree_inhouse_v1_tuned_bcc', bcc_all, BCC, tuned(bcc_pins)),
              tree_step('tree_inhouse_v1_tuned_panm', panm_source(PANM), PANM, tuned(PANM_V3))]
    al_test = [s['scene_id'] for s in al_all['scenes'] if s['split'] == 'test']
    first_per_slide = {}
    for s in bcc_all['scenes']:
        if s['split'] == 'test':
            first_per_slide.setdefault(s['slide'], s['scene_id'])
    bcc_test = list(first_per_slide.values())[:4]   # one test ROI from each of four slides
    al_markers = ['H2B', 'CD45', 'PANCK', 'ASMA', 'CD3', 'CD4', 'CD8', 'CD20', 'CD56', 'CD138', 'CD68', 'CD163', 'CD11C', 'NE']
    bcc_markers = ['DSDNA', 'CD45', 'PANCK', 'SMA', 'CD3', 'CD20', 'CD68', 'CD163', 'CD11C', 'HLAII', 'CD66B']
    for stage in ('tuned',):   # no pre-tune viewers: add the baseline call as an obs column when wanted
        steps += [viewer_step(f'tree_inhouse_v1_{stage}_al', al_test, al_markers),
                  viewer_step(f'tree_inhouse_v1_{stage}_bcc', bcc_test, bcc_markers)]
    recipe = {'name': NAME, 'description': (
        '2026-12-03. Pan-M v3 tree on in-house AL PDAC and BCC: baseline forward (no training), then the shared '
        'branches (root, immune_major, myeloid_sub, tb) tuned on AL + BCC with Pan-M replay (0.25), then the tuned '
        'tree on AL, BCC and Pan-M (forgetting check), then per-scene viewers. Generated by '
        'CLASSIFIER/experiments/make_tree_inhouse_recipes.py; panels and label maps documented there and in the stores.'),
        'steps': steps}
    target = Path(UNC + r'\Isaac_Youm\CLASSIFIER_PROJECT\recipes') / f'{NAME}.json'
    target.write_text(json.dumps(recipe, indent=2), encoding='utf-8')
    print(f'{target}: {len(steps)} steps; AL test {al_test}; BCC test ROIs '
          f"{sum(s['split'] == 'test' for s in bcc_all['scenes'])} (viewers on {bcc_test})")


if __name__ == '__main__':
    main()
