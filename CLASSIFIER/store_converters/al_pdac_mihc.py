"""AL UCSD PDAC mIHC: write numeric-ID labels for the classifier from the AL_05 triplet.

AL_05_obs.csv identifies cells as strings ('cell9178'); the number is the mask label
(checked: every ID unique and present in the H2B label mask). Two label columns are kept:
  class         fine gating class (AL_UCSD_SYKi_GatingConfig_v8.csv), 'NL' = not labelled
  parent_class  the gating parent (user-reviewed); blank for NL / Artifact
Tree models map `class` through populations_v1.csv in this folder.

    python CLASSIFIER/store_converters/al_pdac_mihc.py
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import tifffile

SHARE = Path(r'\\rdsdcw.ohsu.edu\Coussens-secure\Multiplex_IHC_studies')
STUDY = SHARE / r'UCSD_AndyLowey_Lustgarten\OHSU_mIHC_UCSD_Lowey\Batch1'  # moved under Batch1 (seen 2026-12-03)
SOURCE = STUDY / r'Analysis\IY\AL_05_obs.csv'
SLIDES = STUDY / 'Slides'
GATING = STUDY / r'Analysis\Classification\AL_UCSD_SYKi_GatingConfig_v8.csv'
OUT = SHARE / r'Isaac_Youm\CLASSIFIER_DATA\inhouse\al_pdac_mihc'


def main():
    obs = pd.read_csv(SOURCE, usecols=['slide', 'slide_scene', 'cellid', 'class', 'parent_class'], low_memory=False)
    if obs['class'].isna().any():
        sys.exit(f"{int(obs['class'].isna().sum())} rows without a class value")
    obs['ObjectNumber'] = obs.cellid.str.removeprefix('cell').astype(int)
    report = []
    for (slide, scene), rows in obs.groupby(['slide', 'slide_scene']):
        roi = scene[len(slide):]
        masks = sorted((SLIDES / slide / 'Processed' / roi).glob('label*.tif*'))
        if len(masks) != 1:
            sys.exit(f'{scene}: expected one label mask, found {[m.name for m in masks]}')
        ids = np.unique(tifffile.imread(masks[0]))
        missing = (~rows.ObjectNumber.isin(ids)).sum()
        if missing or not rows.ObjectNumber.is_unique:
            sys.exit(f'{scene}: {missing} IDs absent from mask or duplicate IDs')
        report.append(f"{scene}: {len(rows)} cells, {int(rows['class'].ne('NL').sum())} labelled, mask {masks[0].name}")
    OUT.mkdir(parents=True, exist_ok=True)
    obs[['slide', 'slide_scene', 'ObjectNumber', 'class', 'parent_class']].to_csv(OUT / 'labels.csv', index=False)
    counts = obs.groupby(['parent_class', 'class'], dropna=False).size().to_string()
    (OUT / 'convert_report.txt').write_text(
        f'Source: {SOURCE}\nGating config: {GATING}\nLabel columns: class (fine; NL = not labelled), parent_class\n\n'
        f'{counts}\n\n' + '\n'.join(report) + '\n', encoding='utf-8')
    print('\n'.join(report[:3]), '...', f'\nwrote {OUT / "labels.csv"}')


if __name__ == '__main__':
    main()
