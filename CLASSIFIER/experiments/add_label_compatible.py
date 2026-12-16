"""Backfill the label-compatible accuracy into finished tree runs (no rerun).

Reads each run's scored_cells.csv (every labelled cell, truth and call), scores it with
populations_v6 (gating 'other' labels affirm only their parent), writes label_compatible.json
into the run and appends a dated section to its report.txt (once). Runs made after
2026-12-16 already carry this score in metrics.json.

    python CLASSIFIER/experiments/add_label_compatible.py RUN_DIR [RUN_DIR ...]
"""
from datetime import date
import json
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from CLASSIFIER.tree.forward import compatible_lines, label_compatible  # noqa: E402
from CLASSIFIER.tree.populations import Populations  # noqa: E402
from CLASSIFIER.tree.training import populations_path  # noqa: E402

MARK = 'ADDED AFTER THE RUN'


def backfill(run, populations):
    run = Path(run)
    cells = pd.read_csv(run / 'scored_cells.csv', usecols=['truth_population', 'population'])
    compat = label_compatible(cells, populations)
    compat['note'] = f'backfilled {date.today()} from scored_cells.csv by CLASSIFIER/experiments/add_label_compatible.py'
    (run / 'label_compatible.json').write_text(json.dumps(compat, indent=2), encoding='utf-8')
    report = run / 'report.txt'
    text = report.read_text(encoding='utf-8')
    if MARK not in text:
        report.write_text(text + f'\n{MARK} ({compat["note"]}):\n' + '\n'.join(compatible_lines(compat)) + '\n',
                          encoding='utf-8')
    return compat


def main():
    populations = Populations(populations_path('populations_v6.json'))
    for run in sys.argv[1:]:
        compat = backfill(run, populations)
        print(f"{Path(run).name}: label-compatible {compat['fraction']:.4f} of {compat['labelled_cells']:,}")


if __name__ == '__main__':
    main()
