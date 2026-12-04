"""BCC liver/lung mIHC: one classifier label table from the per-ROI Classified_CSV files.

Scenes are the frozen BCC inventory (CLASSIFIER/experiments/bcc_splits.json, 98 ROIs).
Each ROI CSV has ObjectNumber (= label in the DSDNA mask) and `class`, the gating class of
LiverLung_allROI_GatingConfig.csv. Every ID is checked against the ROI's single
label_*_DSDNA mask; the nuclear image is the mask's file without the label_ prefix
(scenes.csv column nuclear_filename, used by recipe marker patterns).
Tree models map `class` through populations_v1.csv in this folder.

    python CLASSIFIER/store_converters/bcc_mihc.py
"""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import tifffile

SHARE = Path(r'\\rdsdcw.ohsu.edu\Coussens-secure\Multiplex_IHC_studies')
PROJECT = SHARE / r'BCC\BCC_matched_TMAs_and_resections\Slides\Analyzing'
SLIDES = PROJECT / 'Lung_Liver'
CSV = PROJECT / r'Liver_Lung_Project\Analysis\LiverLung_DBT_analysis\LiverLLung_DBT_CSV\Classified_CSV'
GATING = PROJECT / r'Liver_Lung_Project\Analysis\Classification_scripts\LiverLung_allROI_GatingConfig.csv'
SCENES = Path(__file__).resolve().parents[1] / 'experiments' / 'bcc_splits.json'
OUT = SHARE / r'Isaac_Youm\CLASSIFIER_DATA\inhouse\bcc_mihc'


def main():
    scenes = json.loads(SCENES.read_text(encoding='utf-8'))
    tables, rows, report = [], [], []
    for spec in scenes:
        slide, roi, scene = spec['slide'], spec['roi'], spec['scene_id']
        masks = sorted((SLIDES / slide / 'Processed' / roi).glob(f'label*_DSDNA_{roi}.tif'))
        if len(masks) != 1:
            sys.exit(f'{scene}: expected one DSDNA label mask, found {[m.name for m in masks]}')
        table = pd.read_csv(CSV / f'LiverLungBCCNuclei_{slide}{roi}.csv', usecols=['ObjectNumber', 'class'])
        if table['class'].isna().any() or not table.ObjectNumber.is_unique:
            sys.exit(f'{scene}: blank class or duplicate ObjectNumber')
        ids = np.unique(tifffile.imread(masks[0]))
        missing = int((~table.ObjectNumber.isin(ids)).sum())
        if missing:
            sys.exit(f'{scene}: {missing} ObjectNumbers absent from {masks[0].name}')
        tables.append(table.assign(slide=slide, roi=roi, slide_scene=scene))
        rows.append({'scene_id': scene, 'slide': slide, 'roi': roi,
                     'nuclear_filename': masks[0].name.removeprefix('label_'),
                     'source_um_per_px': spec['source_um_per_px']})
        report.append(f'{scene}: {len(table)} cells, mask {masks[0].name}')
        print(report[-1], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    labels = pd.concat(tables, ignore_index=True)
    labels[['slide', 'roi', 'slide_scene', 'ObjectNumber', 'class']].to_csv(OUT / 'labels.csv', index=False)
    pd.DataFrame(rows).to_csv(OUT / 'scenes.csv', index=False)
    (OUT / 'convert_report.txt').write_text(
        f'Source: {CSV}\nGating config: {GATING}\nScenes: {SCENES}\nLabel column: class\n\n'
        f"{labels['class'].value_counts().to_string()}\n\n" + '\n'.join(report) + '\n', encoding='utf-8')
    print(f'wrote {OUT / "labels.csv"} ({len(labels):,} cells, {len(rows)} ROIs)')


if __name__ == '__main__':
    main()
