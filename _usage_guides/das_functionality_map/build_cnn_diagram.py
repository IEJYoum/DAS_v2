"""Draw how one CNN node of the classifier tree works, from real data, as cnn_explained.png/.svg.

Unlike build_map.py this imports DAS (CLASSIFIER) and reads the share: it takes one AL PDAC
test ROI, normalizes the root model's markers exactly as training did, runs the root CNN
(inh3_root_v1) on a crop, and draws every stage from the actual arrays.

    python build_cnn_diagram.py            (das-v2 env; share mounted)
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import tifffile

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from CLASSIFIER import data, infer  # noqa: E402

SHARE = Path(r'\\rdsdcw.ohsu.edu\Coussens-secure\Multiplex_IHC_studies')
ROI_DIR = SHARE / r'UCSD_AndyLowey_Lustgarten\OHSU_mIHC_UCSD_Lowey\Batch1\Slides\CTRL\Processed\ROI01'
LABELS = SHARE / r'Isaac_Youm\CLASSIFIER_DATA\inhouse\al_pdac_mihc'
CHECKPOINT = SHARE / r'Isaac_Youm\CLASSIFIER_PROJECT\runs\inh3_root_v1_20261207_183728_922174\results\best.pt'
SCENE, CROP, CONTEXT = 'CTRLROI01', 256, 64          # crop shown; context added around it for the CNN
GROUPS = {'NUC': ['H2B'], 'IMMUNE': ['CD45', 'CD3'], 'EPI': ['PANCK'], 'STROMAL': ['ASMA']}
CLASSES = ['IMMUNE', 'EPI', 'NOT_IMMUNE_NOT_EPI']
CLASS_SHORT = {'IMMUNE': 'immune', 'EPI': 'epithelial', 'NOT_IMMUNE_NOT_EPI': 'other'}
COLOR = {'IMMUNE': '#d0433f', 'EPI': '#3d7cc9', 'NOT_IMMUNE_NOT_EPI': '#3f9a5c'}   # debug-image hues
INK, MUTED, BLUE, GREEN, AMBER = '#193e50', '#63767b', '#44778e', '#438466', '#ad803e'
OUT = Path(__file__).resolve().parent


def load():
    mask_path = next(ROI_DIR.glob('label*.tif*'))
    mask = tifffile.imread(mask_path)
    files = {'H2B': ROI_DIR / mask_path.name.removeprefix('label_')}
    for m in ['CD45', 'CD3', 'PANCK', 'ASMA']:
        hits = list(ROI_DIR.glob(f'V*_{m}_ROI01.tif*'))
        assert len(hits) == 1, (m, hits)
        files[m] = hits[0]
    cfg = infer.load_checkpoint(CHECKPOINT, 'cpu')[1]
    raw, scaled = {}, {}
    for m, f in files.items():   # whole-ROI statistics, as in training (AL is already 0.5 um/px)
        raw[m] = tifffile.imread(f).astype(np.float32)
        scaled[m], _ = data.normalize_marker(raw[m], 0.0, cfg['upper_percentile'], cfg.get('lower_percentile', 0))
    labels = pd.read_csv(LABELS / 'labels.csv', usecols=['slide_scene', 'ObjectNumber', 'class'])
    labels = labels[labels.slide_scene.eq(SCENE)]
    pops = pd.read_csv(LABELS / 'populations_v3.csv', keep_default_na=False).set_index('source_label').population
    major = {'EPI': 'EPI', 'SMA_STROMAL': 'NOT_IMMUNE_NOT_EPI', '': None}
    labels['truth'] = [major.get(p, 'IMMUNE') for p in labels['class'].map(pops)]
    return mask, raw, scaled, labels.dropna(subset=['truth']).set_index('ObjectNumber').truth, cfg


def pick_window(mask, truth):
    """The crop with the most even mix of labelled immune / epithelial / other cells."""
    ids = np.unique(mask)[1:]
    ys, xs = np.nonzero(mask)
    order = np.searchsorted(ids, mask[ys, xs])
    cy, cx = (np.bincount(order, ys) / np.bincount(order), np.bincount(order, xs) / np.bincount(order))
    centres = pd.DataFrame({'y': cy, 'x': cx}, index=ids).join(truth, how='inner')
    best, where = -1, None
    h, w = mask.shape
    for y in range(CONTEXT, h - CROP - CONTEXT, 64):
        for x in range(CONTEXT, w - CROP - CONTEXT, 64):
            inside = centres[(centres.y >= y) & (centres.y < y + CROP) & (centres.x >= x) & (centres.x < x + CROP)]
            counts = inside.truth.value_counts().reindex(CLASSES, fill_value=0)
            score = counts.min() * 3 + counts.sum() * 0.05
            if score > best:
                best, where = score, (y, x)
    return where


def run_model(scaled, y, x):
    model, cfg = infer.load_checkpoint(CHECKPOINT, 'cpu')
    big = np.s_[y - CONTEXT:y + CROP + CONTEXT, x - CONTEXT:x + CROP + CONTEXT]
    planes = {k: np.maximum.reduce([scaled[m][big] for m in ms]) for k, ms in GROUPS.items()}
    stack = np.stack([planes[k] for k in cfg['marker_groups']]).astype(np.float32)
    probs = infer.predict_scene(model, stack, 'cpu')
    inner = np.s_[CONTEXT:CONTEXT + CROP, CONTEXT:CONTEXT + CROP]
    return {k: v[inner] for k, v in planes.items()}, probs[:, inner[0], inner[1]], cfg


def boundaries(mask):
    edge = np.zeros(mask.shape, bool)
    edge[:-1] |= mask[:-1] != mask[1:]
    edge[:, :-1] |= mask[:, :-1] != mask[:, 1:]
    return edge & (mask > 0)


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgb
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
    plt.rcParams.update({'font.family': 'Verdana', 'svg.fonttype': 'none'})
    mask_full, raw, scaled, truth, cfg = load()
    y, x = pick_window(mask_full, truth)
    planes, probs, cfg = run_model(scaled, y, x)
    crop = np.s_[y:y + CROP, x:x + CROP]
    mask = mask_full[crop]
    edge = boundaries(mask)
    calls = infer.aggregate_cells(probs, mask, cfg['class_names']).set_index('cell_id')

    fig = plt.figure(figsize=(22, 12.4), dpi=100)
    fig.patch.set_facecolor('white')
    W, H = 22, 12.4

    def axes_at(left, bottom, width, height):
        return fig.add_axes([left / W, bottom / H, width / W, height / H])

    def image(ax, img, title, cmap=None, sub=None):
        ax.imshow(img, cmap=cmap, vmin=0, vmax=1, interpolation='nearest')
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color('#c9d3d7')
        ax.set_title(title, fontsize=11, color=INK, pad=4)
        if sub:
            ax.text(0.5, -0.04, sub, transform=ax.transAxes, ha='center', va='top', fontsize=8.5, color=MUTED)

    canvas = fig.add_axes([0, 0, 1, 1], zorder=-1)
    canvas.set_xlim(0, W); canvas.set_ylim(0, H); canvas.axis('off')

    def box(x0, y0, w, h, fc, ec, z=-1):
        canvas.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle='round,pad=0.02,rounding_size=0.15',
                                        fc=fc, ec=ec, lw=1.3, zorder=z))

    def arrow(x0, y0, x1, y1, color=GREEN):
        canvas.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle='-|>', mutation_scale=22, lw=2.2,
                                         color=color, zorder=3))

    def step(x0, y0, n, title):
        canvas.text(x0, y0, f'{n}', fontsize=15, fontweight='bold', color='white', ha='center', va='center',
                    bbox=dict(boxstyle='circle,pad=0.3', fc=BLUE, ec='none'), zorder=5)
        canvas.text(x0 + 0.32, y0, title, fontsize=13.5, color=INK, fontweight='bold', va='center')

    canvas.text(0.35, 12.0, 'How one CNN in the classifier tree labels cells', fontsize=26,
                fontweight='bold', color=INK, family='Georgia', va='center')
    canvas.text(0.35, 11.55, f'Real data: AL PDAC test ROI {SCENE}, a {CROP} x {CROP} px crop (128 x 128 um); '
                f'model inh3_root_v1 (cell -> immune / epithelial / other). Every panel is computed, not drawn.',
                fontsize=11.5, color=MUTED, va='center')

    # 1. markers
    box(0.25, 5.55, 4.35, 5.55, '#f6f9fb', '#d5e0e6')
    step(0.55, 10.8, 1, 'Marker images')
    mk = [('H2B', 'nucleus'), ('CD45', 'immune'), ('CD3', 'T cells'), ('PANCK', 'epithelium'), ('ASMA', 'stroma')]
    for i, (m, what) in enumerate(mk):
        col, row = i % 3, i // 3
        ax = axes_at(0.45 + col * 1.38, 8.95 - row * 2.1, 1.25, 1.25)
        image(ax, scaled[m][crop], m, 'gray', what)
    canvas.text(0.45, 5.8, 'Each marker is rescaled per ROI:\n40th-percentile pixel -> 0, 99.95th -> 1\n'
                '(resampled to 0.5 um/px first)', fontsize=9.5, color=INK, va='bottom')

    # 2. superstains
    arrow(4.65, 8.3, 5.1, 8.3)
    box(5.15, 5.55, 3.35, 5.55, '#f6f9fb', '#d5e0e6')
    step(5.45, 10.8, 2, 'Superstains')
    defs = [('NUC', 'H2B', 'gray'), ('IMMUNE', 'max(CD45, CD3)', 'Reds_r'),
            ('EPI', 'PANCK', 'Blues_r'), ('STROMAL', 'ASMA', 'Greens_r')]
    for i, (k, how, cmap) in enumerate(defs):
        ax = axes_at(5.35 + (i % 2) * 1.55, 8.95 - (i // 2) * 2.1, 1.25, 1.25)
        image(ax, planes[k], k, 'gray', how)
    canvas.text(5.35, 5.8, 'Markers that mark the same lineage\nare merged by pixelwise maximum.\n'
                'Each lab maps its own markers here.', fontsize=9.5, color=INK, va='bottom')

    # 3. network
    arrow(8.55, 8.3, 9.0, 8.3)
    box(9.05, 5.55, 5.0, 5.55, '#f6f9fb', '#d5e0e6')
    step(9.35, 10.8, 3, 'U-Net (the CNN)')
    blocks = [(9.55, 8.95, 0.3, 1.05, '4 -> 8 ch\n256 x 256'), (10.35, 8.05, 0.45, 0.72, '16 ch\n128 x 128'),
              (11.2, 7.4, 0.66, 0.46, '32 ch\n64 x 64'), (12.25, 8.05, 0.45, 0.72, '16 ch\n128 x 128'),
              (13.1, 8.95, 0.3, 1.05, '8 ch\n256 x 256')]
    for i, (bx, by, bw, bh, lab) in enumerate(blocks):
        fc = '#dfe9f5' if i < 3 else '#e5f1e7'
        canvas.add_patch(Rectangle((bx, by), bw, bh, fc=fc, ec=BLUE if i < 3 else GREEN, lw=1.4, zorder=2))
        canvas.text(bx + bw / 2, by - 0.12, lab, ha='center', va='top', fontsize=8.3, color=INK)
    for a, b in [(0, 1), (1, 2)]:
        arrow(blocks[a][0] + blocks[a][2], blocks[a][1] + 0.2, blocks[b][0], blocks[b][1] + blocks[b][3] - 0.1, BLUE)
    for a, b in [(2, 3), (3, 4)]:
        arrow(blocks[a][0] + blocks[a][2], blocks[a][1] + blocks[a][3] - 0.1, blocks[b][0], blocks[b][1] + 0.2, GREEN)
    for a, b in [(0, 4), (1, 3)]:
        yy = blocks[a][1] + blocks[a][3] + 0.12
        canvas.annotate('', xy=(blocks[b][0] + blocks[b][2] / 2, yy), xytext=(blocks[a][0] + blocks[a][2] / 2, yy),
                        arrowprops=dict(arrowstyle='-|>', color=AMBER, lw=1.5, ls='--', connectionstyle='arc3,rad=-0.25'))
    canvas.text(9.25, 6.75, 'Then a 1 x 1 conv: 3 class scores per pixel, softmax.', fontsize=9.5, color=INK)
    canvas.text(9.25, 5.8, 'Each block: 2 x (3x3 conv, group norm, ReLU).\nDown: max-pool. Up: bilinear; dashed = skip\nconnections, which keep fine detail.\n'
                'About 30k weights. Each pixel sees about\n44 px (22 um) around it: its cell and neighbours.',
                fontsize=9.5, color=INK, va='bottom')

    # 4. pixel probabilities
    arrow(14.1, 8.3, 14.55, 8.3)
    box(14.6, 5.55, 3.1, 5.55, '#f6f9fb', '#d5e0e6')
    step(14.9, 10.8, 4, 'Pixel probabilities')
    for i, c in enumerate(cfg['class_names']):
        ax = axes_at(14.85 + (i % 2) * 1.45, 8.95 - (i // 2) * 2.1, 1.25, 1.25)
        tint = np.ones((CROP, CROP, 3)) * (1 - probs[i][..., None]) + np.array(to_rgb(COLOR[c])) * probs[i][..., None]
        image(ax, tint, CLASS_SHORT[c], sub='white 0 -> colour 1')
    canvas.text(16.35, 7.55, 'Whole ROIs run in\n256 px tiles with\n64 px overlap,\naveraged.', fontsize=9.2,
                color=INK, va='center')

    # 5. cells
    arrow(17.75, 8.3, 18.2, 8.3)
    box(18.25, 5.55, 3.5, 5.55, '#f6f9fb', '#d5e0e6')
    step(18.55, 10.8, 5, 'One call per cell')
    def cell_map(values):
        rgb = np.ones((CROP, CROP, 3))
        for cid, cls in values.items():
            if cls in COLOR:
                rgb[mask == cid] = to_rgb(COLOR[cls])
        rgb[edge] = 0.25
        return rgb
    call = calls.predicted_class.to_dict()
    lab = {cid: truth[cid] for cid in np.unique(mask)[1:] if cid in truth.index}
    image(axes_at(18.45, 8.7, 1.4, 1.4), cell_map(call), 'CNN call', sub='every cell')
    image(axes_at(20.15, 8.7, 1.4, 1.4), cell_map(lab), 'gating label', sub='white = unlabelled')
    agree = np.mean([call[c] == t for c, t in lab.items()])
    canvas.text(18.45, 5.8, 'Mask = segmentation. Probabilities are\naveraged over each cell\'s pixels;\n'
                f'the highest wins. Here: {len(call)} cells called,\n{len(lab)} gated, '
                f'{agree:.0%} of those agree.', fontsize=9.5, color=INK, va='bottom')
    for i, c in enumerate(CLASSES):
        canvas.add_patch(Rectangle((18.5 + i * 1.12, 7.75), 0.18, 0.18, fc=COLOR[c], ec='none'))
        canvas.text(18.73 + i * 1.12, 7.84, CLASS_SHORT[c], fontsize=8.5, color=INK, va='center')

    # training and tree strips
    box(0.25, 0.3, 10.2, 4.85, '#fbf8f2', '#e6d9c2')
    canvas.text(0.5, 4.8, 'How it learns', fontsize=15, fontweight='bold', color=INK, va='center')
    lines = ['Labels come from gated cells only; unlabelled cells add nothing to the loss.',
             'Every pixel of a labelled cell is scored, weighted 1 / (cell area): each cell counts once,',
             '   whatever its size, so the network must learn size and shape, not just intensity.',
             'Rare classes are up-weighted (at most 5x the commonest).',
             'The mask and labels never enter the network; it sees only the superstain images.',
             'The checkpoint kept is the epoch with the best validation macro-F1 (held-out slides).',
             'Warm starts copy a trained model\'s weights by superstain name; the output layer starts fresh.']
    for i, t in enumerate(lines):
        canvas.text(0.55, 4.25 - i * 0.52, ('- ' if not t.startswith('   ') else '  ') + t.strip(), fontsize=11,
                    color=INK, va='center')

    box(10.75, 0.3, 11.0, 4.85, '#f3f8f4', '#cfe3d5')
    canvas.text(11.0, 4.8, 'The tree: one small CNN per decision', fontsize=15, fontweight='bold', color=INK, va='center')
    tree = [('cell', 12.2, 3.75, 'root\nimmune / epi / other'), ('IMMUNE', 15.3, 3.75, 'immune_major\nmyeloid / lymphoid / other'),
            ('MYELOID', 18.7, 3.75, 'myeloid_sub\nmac / DC / neut / mono'), ('LYMPHOID', 18.7, 2.45, 'lymphoid split\nT+B / NK+plasma'),
            ('T_B', 20.85, 2.45, 'tb\nT / B'), ('T', 20.85, 1.2, 't_subset\nCD4 / CD8')]
    for name, tx, ty, txt in tree:
        canvas.text(tx, ty, txt, ha='center', va='center', fontsize=10.5, color=INK,
                    bbox=dict(boxstyle='round,pad=0.35', fc='#dfe9f5', ec=BLUE, lw=1.2))
    half = {'cell': 1.05, 'IMMUNE': 1.3, 'MYELOID': 1.25, 'LYMPHOID': 1.0, 'T_B': 0.35, 'T': 0.55}
    for a, b in [(0, 1), (1, 2), (1, 3), (3, 4), (4, 5)]:
        (na, x0, y0, _), (nb, x1, y1, _) = tree[a], tree[b]
        if y0 == y1:      # same row: left to right
            arrow(x0 + half[na] + 0.08, y0, x1 - half[nb] - 0.08, y1, GREEN)
        elif x0 == x1:    # same column: straight down
            arrow(x0, y0 - 0.38, x1, y1 + 0.38, GREEN)
        else:             # down and right
            arrow(x0 + 0.3, y0 - 0.38, x1 - half[nb] - 0.08, y1, GREEN)
    canvas.text(11.0, 0.85, 'Each model has its own superstains and runs on the whole image;\n'
                'a cell gets its next call from the model for the population it was just put in.\n'
                'Models train, score and swap independently; a missing stain just ends the path early.',
                fontsize=10, color=INK, va='center')

    fig.savefig(OUT / 'cnn_explained.png', dpi=200)
    fig.savefig(OUT / 'cnn_explained.svg')
    print(f'crop y={y} x={x}; {len(call)} cells, {len(lab)} labelled, agreement {agree:.3f}')


if __name__ == '__main__':
    main()
