import ast
import csv
import json
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from test_viewer_engine_columns import triplet, REQUESTED
from viewer.columns import build_table_bundle
from viewer.mail import export_patch
from viewer.records import make_record, write_record


class MailTests(unittest.TestCase):
    def test_export_roundtrips_through_existing_das_reader_without_loading_das(self):
        # Execute the real reader in isolation; importing IFA would start unrelated machinery.
        path=Path(__file__).resolve().parents[1]/'IFA.py';source=path.read_text(encoding='utf-8')
        function=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='_apply_roi_mailbox_csv_to_obs')
        namespace={'os':os,'csv':csv,'np':np,'pd':pd};exec(compile(ast.Module(body=[function],type_ignores=[]),str(path),'exec'),namespace)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);bundle=build_table_bundle(triplet(root),['A','B'],REQUESTED,dataset='mail',cache_root=root/'cache',out=root/'bundle')
            context=bundle['index']['context'];record=make_record(context,column='manual',name='ROI label',scope=['A','B'],changes={'A_1':'duct, "edge"','B_2':'second\nline'})
            write_record(root/'store',record,context);out=root/'ifa_roi_patch_0001.csv'
            receipt=export_patch(bundle['out'],root/'store','ROI label',out)
            self.assertEqual(receipt['rows'],2)
            obs=pd.DataFrame({'existing':['a','b','c']},index=['A_1','A_2','B_2'])
            result,count,column=namespace['_apply_roi_mailbox_csv_to_obs'](obs,out,return_meta=True,log_fn=lambda *args:None)
            self.assertEqual(count,2);self.assertEqual(column,'ROI label')
            self.assertEqual(result.loc['A_1',column],'duct, "edge"');self.assertEqual(result.loc['B_2',column],'second\nline')
            self.assertNotIn(column,obs.columns);self.assertEqual(result.loc['A_2',column],'nan')
            with out.open(encoding='utf-8',newline='') as stream:self.assertEqual(list(csv.DictReader(stream))[0]['index'],'A_1')

    def test_unchanged_sources_null_and_padded_identity_are_not_silently_exported(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);bundle=build_table_bundle(triplet(root),['A'],REQUESTED,dataset='mail',cache_root=root/'cache',out=root/'bundle');context=bundle['index']['context']
            with self.assertRaisesRegex(ValueError,'text annotation changes'):export_patch(bundle['out'],root/'store','predicted_class',root/'unchanged.csv')
            record=make_record(context,column='nulls',name='Nulls',scope=['A'],changes={'A_1':None});write_record(root/'store',record,context)
            with self.assertRaisesRegex(ValueError,'null'):export_patch(bundle['out'],root/'store','Nulls',root/'nulls.csv')
            record=make_record(context,column='padded',name=' padded ',scope=['A'],changes={'A_1':'x'});write_record(root/'store',record,context)
            with self.assertRaisesRegex(ValueError,'padded name'):export_patch(bundle['out'],root/'store',' padded ',root/'padded.csv')
            self.assertFalse((root/'unchanged.csv').exists());self.assertFalse((root/'nulls.csv').exists());self.assertFalse((root/'padded.csv').exists())
