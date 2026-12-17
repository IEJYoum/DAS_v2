"""Extending a study to more scenes keeps its dataset identity and its saved annotations."""
from pathlib import Path
import tempfile
import unittest

import test_viewer_engine_browser as browser_tests
from test_viewer_engine_render import fixture
from viewer.pilot import execute


@unittest.skipUnless(browser_tests.BROWSER, 'Chromium is required')
class SupersetTests(unittest.TestCase):
    def test_subset_annotations_load_into_a_superset_build_of_the_same_dataset(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); (root / 'one').mkdir(); (root / 'two').mkdir(); store = root / 'store'
            small, _ = fixture(root / 'one', scenes=['A'])
            large, _ = fixture(root / 'two', scenes=['A', 'B'])
            self.assertEqual(small['index']['context']['dataset'], large['index']['context']['dataset'])
            self.assertNotEqual(small['index']['context']['cell_index_rev'], large['index']['context']['cell_index_rev'])
            edits = {'contract': 'dasv.pilot', 'version': 1, 'commands': [
                # An edit parented to a built column, and a new standalone column.
                {'name': 'cells.label', 'operation': 'fix', 'args': {'column': 'predicted_class', 'obs': ['A_1'], 'value': 'Corrected'}},
                {'name': 'cells.label', 'operation': 'review', 'args': {'column': 'Review', 'obs': ['A_2'], 'value': 'checked', 'value_type': 'text'}},
                {'name': 'store.save', 'operation': 'save', 'args': {}}]}
            saved = execute(edits, store, bundle=small['out'], browser=browser_tests.BROWSER)
            self.assertTrue(saved['ok'], saved)
            check = {'contract': 'dasv.pilot', 'version': 1, 'commands': [
                {'name': 'columns.count', 'operation': 'fixed', 'args': {'column': 'predicted_class', 'scope': ['A']}},
                {'name': 'columns.count', 'operation': 'reviewed', 'args': {'column': 'Review', 'scope': 'all'}},
                {'name': 'columns.count', 'operation': 'other_scene', 'args': {'column': 'predicted_class', 'scope': ['B']}}]}
            loaded = execute(check, store, bundle=large['out'], browser=browser_tests.BROWSER)
            self.assertTrue(loaded['ok'], loaded)
            results = {c['operation']: c['result'] for c in loaded['commands']}
            self.assertEqual(len(loaded['snapshot']['committed']), 2, 'The pilot loads the store at startup')
            counts = lambda op: {str(r['value']): r['count'] for r in results[op]['rows']}
            self.assertEqual(counts('fixed').get('Corrected'), 1, 'Edit parented to a built column was lost in the superset')
            self.assertEqual(counts('reviewed'), {'checked': 1})
            self.assertNotIn('Corrected', counts('other_scene'), 'Subset edit leaked into another scene')


if __name__ == '__main__':
    unittest.main()
