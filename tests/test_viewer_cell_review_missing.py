import ast
import csv
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from test_viewer_engine_columns import REQUESTED, triplet
from viewer.columns import build_table_bundle, csv_value
from viewer.mail import export_patch, patch_rows
from viewer.records import load_store, make_record, materialize, write_record


class CellReviewMissingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Execute the actual reader without importing IFA's unrelated machinery.
        path = Path(__file__).resolve().parents[1] / 'IFA.py'
        function = next(
            node for node in ast.parse(path.read_text(encoding='utf-8')).body
            if isinstance(node, ast.FunctionDef)
            and node.name == '_apply_roi_mailbox_csv_to_obs'
        )
        namespace = {'os': os, 'csv': csv, 'np': np, 'pd': pd}
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), 'exec'), namespace)
        cls.apply_mail = staticmethod(namespace['_apply_roi_mailbox_csv_to_obs'])

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.bundle = build_table_bundle(
            triplet(self.root), ['A', 'B'], REQUESTED, dataset='review-missing',
            cache_root=self.root / 'cache', out=self.root / 'bundle',
        )
        self.context = self.bundle['index']['context']
        self.store = self.root / 'store'
        self.ids = [obs for ids in self.context['scenes'].values() for obs in ids]

    def assert_mail_roundtrip(self, column, expected, *, existing=False):
        disk = load_store(self.store, self.context)
        self.assertEqual(disk['errors'], [])
        self.assertEqual(disk['pending'], [])
        state = materialize(disk['records'], self.context, strict=True)
        source = next(item for item in state['columns'] if item['column'] == column)
        self.assertEqual(source['values'], expected)

        rows, errors = patch_rows(self.bundle['out'], self.store, column)
        self.assertEqual(errors, [])
        expected_rows = [
            {'column': column, 'index': obs, 'label': value}
            for obs, value in sorted(expected.items())
        ]
        self.assertEqual(rows, expected_rows)
        out = self.root / ('ifa_roi_patch_' + column + '.csv')
        receipt = export_patch(self.bundle['out'], self.store, column, out)
        self.assertEqual(receipt['rows'], len(self.ids))
        self.assertEqual(receipt['errors'], [])
        with out.open(encoding='utf-8', newline='') as stream:
            self.assertEqual(list(csv.DictReader(stream)), expected_rows)

        obs = pd.DataFrame({'existing': ['unchanged'] * len(self.ids)}, index=self.ids)
        if existing:
            obs[column] = 'stale label'
        original = obs.copy(deep=True)
        result, count, name = self.apply_mail(
            obs, out, return_meta=True, log_fn=lambda *args: None,
        )
        self.assertEqual(count, len(self.ids))
        self.assertEqual(name, column)
        self.assertEqual(result[column].to_dict(), expected)
        self.assertTrue(all(isinstance(value, str) for value in result[column]))
        self.assertFalse(result[column].isna().any())
        pd.testing.assert_series_equal(result['existing'], original['existing'])
        pd.testing.assert_frame_equal(obs, original)

    def test_review_and_consensus_initialize_every_cell_to_empty_text(self):
        for column in ('review', 'consensus'):
            with self.subTest(column=column):
                changes = dict.fromkeys(self.ids, '')
                record = make_record(
                    self.context, column=column, name=column,
                    scope=['A', 'B'], changes=changes,
                )
                write_record(self.store, record, self.context)
                self.assert_mail_roundtrip(column, changes)

    def test_native_revisions_preserve_blank_no_call_and_literal_nan(self):
        for column in ('review', 'consensus'):
            with self.subTest(column=column):
                initial = make_record(
                    self.context, column=column, name=column, scope=['A', 'B'],
                    changes=dict.fromkeys(self.ids, ''),
                )
                write_record(self.store, initial, self.context)
                decisions = {'A_1': '', 'A_2': 'no_call', 'A_3': 'nan'}
                revision = make_record(
                    self.context, column=column, name=column, scope=['A', 'B'],
                    parent=initial['id'], changes=decisions,
                )
                write_record(self.store, revision, self.context)
                expected = {**dict.fromkeys(self.ids, ''), **decisions}
                for existing in (False, True):
                    with self.subTest(existing=existing):
                        self.assert_mail_roundtrip(column, expected, existing=existing)

    def test_text_rebuild_treats_only_blank_as_missing_of_these_values(self):
        self.assertIsNone(csv_value('', 'text'))
        self.assertEqual(csv_value('no_call', 'text'), 'no_call')
        self.assertEqual(csv_value('nan', 'text'), 'nan')


if __name__ == '__main__':
    unittest.main()
