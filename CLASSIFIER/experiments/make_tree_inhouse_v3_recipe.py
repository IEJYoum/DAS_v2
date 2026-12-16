"""Round 3 on the in-house stores: retrain the upstream branches in-house only, then label every cell.

Writes recipe tree_inhouse_v3:
  1. inh3_root_v1          CELL -> IMMUNE | EPI | NOT_IMMUNE_NOT_EPI, AL + BCC
  2. inh3_immune_major_v1  IMMUNE -> MYELOID | LYMPHOID | NOT_MYELOID_NOT_LYMPHOID, AL + BCC
     (the third class: immune cells not affirmatively myeloid or lymphoid by the dataset's stains)
     Both are warm starts with fresh heads from release tree_inhouse_v1 (inh1_*), lr 3e-4, 3 epochs.
  3. scored tree forwards on the AL and BCC test ROIs (the numbers to report)
  4. tree forwards on every AL and BCC ROI: every cell gets a call (NL cells included), for DAS;
     their scores mix train ROIs and are not for reporting
  5. one whole-study AL viewer (all 18 ROIs); no BCC viewer (97 ROIs)
  6. last, optional: inh3_root_nostromal_v1 (NUC / IMMUNE / EPI only) so panels without a stromal
     stain still get a tree
BCC routes LYMPHOID straight to T_B (no NK/plasma stain; those cells belong to
NOT_MYELOID_NOT_LYMPHOID upstream). Kept as they are: tb (inh1_tb_v2), t_subset (panm_t_subset_v2),
the round 2 split, nkp and myeloid_sub. AL immune_major drops CD68 and CD138 (poor in AL).

    python CLASSIFIER/experiments/make_tree_inhouse_v3_recipe.py
"""
from copy import deepcopy
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_tree_inhouse_recipes as v1  # noqa: E402  sources, splits, ROI exclusions
import make_tree_inhouse_v2_recipe as v2  # noqa: E402  round 2 panels

NAME = 'tree_inhouse_v3'
POPS = 'populations_v5.json'   # v4 + NOT_MYELOID_NOT_LYMPHOID
LABEL_MAPS = {'al_pdac': v1.DATA + '/inhouse/al_pdac_mihc/populations_v3.csv',
              'bcc': v1.DATA + '/inhouse/bcc_mihc/populations_v3.csv'}
AL = {**v2.AL,
      'MYELOID': ['CD163', 'CD11C', 'NE', 'CD14'],     # CD68 poor in AL; one stain per myeloid subtype
      'LYMPHOID': ['CD3', 'CD20', 'CD56', 'CD38']}     # CD138 poor in AL
BCC = {**v2.BCC,
       'MYELOID': ['CD68', 'CD11C', 'CD66B', 'CCR2']}  # + CCR2 for monocytes
NEW = [  # id, task, applies_to, outputs, inputs, warm start
    ('inh3_root_v1', 'major', 'CELL', ['IMMUNE', 'EPI', 'NOT_IMMUNE_NOT_EPI'], ['IMMUNE', 'EPI', 'STROMAL'],
     'run:inh1_root_v3'),
    ('inh3_immune_major_v1', 'immune_major3', 'IMMUNE', ['MYELOID', 'LYMPHOID', 'NOT_MYELOID_NOT_LYMPHOID'],
     ['MYELOID', 'LYMPHOID'], 'run:inh1_immune_major_v2'),
]
NOSTROMAL = ('inh3_root_nostromal_v1', 'major', 'CELL', ['IMMUNE', 'EPI', 'NOT_IMMUNE_NOT_EPI'], ['IMMUNE', 'EPI'],
             'run:inh1_root_v3')
TRAIN = {**v2.TRAIN, 'lr': 3e-4, 'epochs': 3}   # lr below 1e-3: round 2 myeloid_sub declined after epoch 1
KEPT = {'MYELOID': 'inh2_myeloid_sub_v1', 'LYMPHOID': 'inh2_lymphoid_split_v1', 'NK_PLASMA': 'inh2_nkp_v1',
        'T_B': 'inh1_tb_v2', 'T': 'panm_t_subset_v2'}


def train_step(spec):
    model_id, task, applies_to, outputs, inputs, warm = spec
    return {'do': 'home.classifier', 'with': {
        'mode': 'train_test', 'checkpoint': '', 'output_root': v1.RUNS, 'run_name': model_id,
        'sources': [v1.al_source({k: AL[k] for k in ['NUC', *inputs]}),
                    v1.bcc_source({k: BCC[k] for k in ['NUC', *inputs]})],
        'training': {**deepcopy(TRAIN), 'warm_start': warm},
        'inference': {'render_per_dataset': 1},
        'tree_model': {'id': model_id, 'task': task, 'applies_to': applies_to, 'outputs': outputs,
                       'populations': POPS, 'catalogue': v1.CATALOGUE, 'label_map': dict(LABEL_MAPS)}}}


def tree_step(run_name, source, panel, pins, split, route=None):
    step = v2.tree_step(run_name, source, panel, pins)
    step['with'].update(populations=POPS, label_map=LABEL_MAPS[source['id']])
    step['with']['inference']['prediction_split'] = split
    if split == 'all':
        step['with']['inference']['debug_scenes'] = 0
    if route:
        step['with']['panel']['route'] = route
    return step


def main():
    steps = [train_step(s) for s in NEW]
    al_pins = {'CELL': 'inh3_root_v1', 'IMMUNE': 'inh3_immune_major_v1', **KEPT}
    bcc_pins = {'CELL': 'inh3_root_v1', 'IMMUNE': 'inh3_immune_major_v1', 'MYELOID': KEPT['MYELOID'], 'T_B': KEPT['T_B']}
    bcc_route = {'LYMPHOID': 'T_B'}
    al_all, bcc_all = v1.al_source(AL), v1.bcc_source(BCC)
    steps += [tree_step('tree_inhouse_v3_al_test', al_all, AL, al_pins, 'test'),
              tree_step('tree_inhouse_v3_bcc_test', bcc_all, BCC, bcc_pins, 'test', bcc_route),
              tree_step('tree_inhouse_v3_al_allrois', al_all, AL, al_pins, 'all'),
              tree_step('tree_inhouse_v3_bcc_allrois', bcc_all, BCC, bcc_pins, 'all', bcc_route)]
    al_markers = ['H2B', 'CD45', 'PANCK', 'ASMA', 'CD3', 'CD4', 'CD8', 'CD20', 'CD56', 'CD38', 'CD163', 'CD14',
                  'CD11C', 'HLAII', 'NE']
    steps.append({'do': 'home.classifier_tree_viewer', 'with': {
        'run': 'run:tree_inhouse_v3_al_allrois', 'output_root': v1.RUNS, 'markers': al_markers, 'per_scene': 'n'}})
    steps.append(train_step(NOSTROMAL))
    recipe = {'name': NAME, 'description': (
        '2026-12-07. Round 3, in-house data only. Root and immune_major retrained (warm start, fresh heads, lr 3e-4) on '
        'AL + BCC; immune_major gains NOT_MYELOID_NOT_LYMPHOID (populations_v5; label maps populations_v3.csv). BCC routes '
        'LYMPHOID to T_B. Scored trees on the test ROIs, then trees on every ROI (all cells, for DAS) and one whole-study '
        'AL viewer; last, a root without STROMAL. Generated by CLASSIFIER/experiments/make_tree_inhouse_v3_recipe.py.'),
        'steps': steps}
    target = Path(v1.UNC + r'\Isaac_Youm\CLASSIFIER_PROJECT\recipes') / f'{NAME}.json'
    target.write_text(json.dumps(recipe, indent=2), encoding='utf-8')
    print(f'{target}: {len(steps)} steps')


if __name__ == '__main__':
    main()
