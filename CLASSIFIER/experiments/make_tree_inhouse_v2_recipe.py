"""Round 2 on the in-house stores: an AL-trained NK branch and a MONOCYTE branch; no Pan-M data.

Writes recipe tree_inhouse_v2:
  1. inh2_lymphoid_split_v1  LYMPHOID -> T_B | NK_PLASMA, AL only, warm start from panm_lymphoid_split_v2
  2. inh2_nkp_v1             NK_PLASMA -> NK | PLASMA,  AL only, warm start from panm_lymphoid_split_v2
     (warm starts copy weights by superstain name and always re-initialize the head, so no Pan-M
     class decision is kept; the split level is the base because it has begun learning cell size)
  3. inh2_myeloid_sub_v1     MYELOID -> MACROPHAGE | DC | NEUTROPHIL | MONOCYTE, AL + BCC,
     warm start from inh1_myeloid_sub_v3 (release tree_inhouse_v1)
  4. tree forward on the AL and BCC test splits: release v1 models plus the three new ones
  5. per-scene viewers for both trees
BCC has no NK or plasma stain, so the NK branch is AL only. Panels follow the user's stain
review (2026-12-07): in AL, CD68 and CD138 are poor, so the new models use CD163 for
macrophages and CD38 for plasma; all BCC stains are acceptable. The frozen release v1 models
(root, immune_major, tb) keep the compositions they were trained with.

    python CLASSIFIER/experiments/make_tree_inhouse_v2_recipe.py
"""
from copy import deepcopy
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_tree_inhouse_recipes as v1  # noqa: E402  same sources, splits and ROI exclusions

NAME = 'tree_inhouse_v2'
POPS = 'populations_v4.json'   # v3 + MONOCYTE under MYELOID
LABEL_MAPS = {'al_pdac': v1.DATA + '/inhouse/al_pdac_mihc/populations_v2.csv',   # v1 + monocytes -> MONOCYTE
              'bcc': v1.DATA + '/inhouse/bcc_mihc/populations_v2.csv'}
AL = {**v1.AL,
      'MAC': ['CD163'],             # CD68 poor in AL
      'NKP': ['CD56', 'CD38'],      # CD138 poor in AL
      'PLASMA': ['CD38'],
      'MONO': ['CD14']}             # AL gate: classical monocytes CD14+ CD68-
BCC = {**v1.BCC, 'MONO': ['CCR2']}  # BCC gate: monocytes CCR2+ CD68-
# Release v1 (tree_inhouse_v1 tuned trees): the models kept as they are.
RELEASE_V1 = {'CELL': 'inh1_root_v3', 'IMMUNE': 'inh1_immune_major_v2', 'MYELOID': 'inh1_myeloid_sub_v3',
              'LYMPHOID': 'panm_lymphoid_split_v2', 'T_B': 'inh1_tb_v2', 'NK_PLASMA': 'panm_nkp_v2',
              'T': 'panm_t_subset_v2'}
NEW = [  # id, task, applies_to, outputs, inputs, warm start, sources
    ('inh2_lymphoid_split_v1', 'lymphoid_split', 'LYMPHOID', ['T_B', 'NK_PLASMA'], ['TB', 'NKP'],
     'run:panm_lymphoid_split_v2', ['al']),
    ('inh2_nkp_v1', 'nkp_sub', 'NK_PLASMA', ['NK', 'PLASMA'], ['NK', 'PLASMA'],
     'run:panm_lymphoid_split_v2', ['al']),
    ('inh2_myeloid_sub_v1', 'myeloid_sub4', 'MYELOID', ['MACROPHAGE', 'DC', 'NEUTROPHIL', 'MONOCYTE'],
     ['MAC', 'DC', 'NEUT', 'MONO'], 'run:inh1_myeloid_sub_v3', ['al', 'bcc']),
]
# Warm-start bases use the 40th-percentile floor, which a fresh config must state to match.
TRAIN = {'batch_size': 16, 'device': 'cuda', 'threads': 8, 'seed': 7, 'log_every': 100,
         'marker_drop': False, 'lower_percentile': 40, 'cache_dir': v1.CACHE}
SOURCE_IDS = {'al': 'al_pdac', 'bcc': 'bcc'}
EPOCHS = {'al': 6, 'al+bcc': 3}   # AL alone has 12 train ROIs; more passes over the small set


def tree_step(run_name, source, panel, pins):
    source = deepcopy(source)
    source.pop('marker_groups')
    return {'do': 'home.classifier_tree', 'with': {
        'sources': [source], 'catalogue': v1.CATALOGUE, 'use_status': ['candidate'], 'populations': POPS,
        'panel': {'superstains': panel, 'pin': pins}, 'label_map': LABEL_MAPS[source['id']],
        'output_root': v1.RUNS, 'run_name': run_name, 'inference': deepcopy(v1.FORWARD)}}


def main():
    sources = {'al': lambda g: v1.al_source(g), 'bcc': lambda g: v1.bcc_source(g)}
    panels = {'al': AL, 'bcc': BCC}
    steps = []
    for model_id, task, applies_to, outputs, inputs, warm, using in NEW:
        key = '+'.join(using)
        steps.append({'do': 'home.classifier', 'with': {
            'mode': 'train_test', 'checkpoint': '', 'output_root': v1.RUNS, 'run_name': model_id,
            'sources': [sources[s]({k: panels[s][k] for k in ['NUC', *inputs]}) for s in using],
            'training': {**deepcopy(TRAIN), 'epochs': EPOCHS[key], 'warm_start': warm},
            'inference': {'render_per_dataset': 1},
            'tree_model': {'id': model_id, 'task': task, 'applies_to': applies_to, 'outputs': outputs,
                           'populations': POPS, 'catalogue': v1.CATALOGUE,
                           'label_map': {SOURCE_IDS[s]: LABEL_MAPS[SOURCE_IDS[s]] for s in using}}}})
    al_pins = {**RELEASE_V1, 'MYELOID': 'inh2_myeloid_sub_v1', 'LYMPHOID': 'inh2_lymphoid_split_v1',
               'NK_PLASMA': 'inh2_nkp_v1'}
    bcc_pins = {k: RELEASE_V1[k] for k in ('CELL', 'IMMUNE')} | {'MYELOID': 'inh2_myeloid_sub_v1'}
    al_all, bcc_all = v1.al_source(AL), v1.bcc_source(BCC)
    steps += [tree_step('tree_inhouse_v2_al', al_all, AL, al_pins),
              tree_step('tree_inhouse_v2_bcc', bcc_all, BCC, bcc_pins)]
    al_test = [s['scene_id'] for s in al_all['scenes'] if s['split'] == 'test']
    first = {}
    for s in bcc_all['scenes']:
        if s['split'] == 'test':
            first.setdefault(s['slide'], s['scene_id'])
    bcc_test = list(first.values())[:4]
    al_markers = ['H2B', 'CD45', 'PANCK', 'ASMA', 'CD3', 'CD4', 'CD8', 'CD20', 'CD56', 'CD38', 'CD163', 'CD14',
                  'CD11C', 'HLAII', 'NE']
    bcc_markers = ['DSDNA', 'CD45', 'PANCK', 'SMA', 'CD3', 'CD20', 'CD68', 'CD163', 'CD11C', 'HLAII', 'CD66B', 'CCR2']
    steps += [v1.viewer_step('tree_inhouse_v2_al', al_test, al_markers),
              v1.viewer_step('tree_inhouse_v2_bcc', bcc_test, bcc_markers)]
    recipe = {'name': NAME, 'description': (
        '2026-12-07. Round 2, no Pan-M data. AL-only NK branch (lymphoid split + nkp, warm start from the Pan-M '
        'split with fresh heads) and a MONOCYTE output for myeloid_sub (AL + BCC, warm start from release v1 '
        'myeloid_sub). AL panels drop CD68 and CD138 (poor in AL). Then the AL and BCC trees (release v1 + the new '
        'models) and their viewers. Generated by CLASSIFIER/experiments/make_tree_inhouse_v2_recipe.py.'),
        'steps': steps}
    target = Path(v1.UNC + r'\Isaac_Youm\CLASSIFIER_PROJECT\recipes') / f'{NAME}.json'
    target.write_text(json.dumps(recipe, indent=2), encoding='utf-8')
    print(f'{target}: {len(steps)} steps')


if __name__ == '__main__':
    main()
