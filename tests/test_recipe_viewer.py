"""Viewer generation uses normal recipe replay/evidence, without browser polling."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import controler
import run_recipe
from support import io_adapter as io
from support import recipe_v0 as recipe


class ViewerRecipeTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.state = controler.SessionState(project_root=self.root, data_folder=self.root,
            build_folder=self.root, figure_folder=self.root, stem='', suppress_plot_windows=True)
        self.answers = dict(scenes=['exact_scene'], markers=['CD45'], dataset='study',
                            output_folder='viewer_test', preview_only='n')
        self.payload = {'name': 'viewer_test', 'steps': [{'do': 'home.viewer', 'with': self.answers}]}
        io.init_headless()
        self.addCleanup(io.init_terminal)

    def test_replay_builds_once_and_records_real_products(self):
        out = self.root / 'viewer_test'
        def build(root, **kwargs):
            self.assertEqual(root, self.root)
            self.assertEqual(kwargs['out'], out)
            self.assertEqual(kwargs['scenes'], ['exact_scene'])
            out.mkdir()
            (out / 'index.html').write_text('<html></html>')
            (out / 'project_build_report.json').write_text('{}')
            return {'out': str(out)}
        with patch('viewer.project.build_project', side_effect=build) as builder:
            run = controler.replay_recipe(self.state, self.payload)
        self.assertEqual(run.metadata['status'], 'ok')
        builder.assert_called_once()
        events = [json.loads(line) for line in (run.folder / 'steps.jsonl').read_text().splitlines()]
        event = next(row for row in events if row['id'] == 'home.viewer')
        self.assertIn(str(out / 'index.html'), event['outputs'])
        self.assertTrue(self.state.df.empty)

    def test_preflight_records_selection_without_building(self):
        self.answers['preview_only'] = 'y'
        inputs = {'sources': {'exact_scene': {'labels': {'cell_1': 1}}},
                  'measurements': {'CD45': 'CD45_mean'}, 'out': self.root / 'viewer_test'}
        with patch('viewer.project.project_inputs', return_value=inputs), patch('viewer.project.build_project') as builder:
            run = controler.replay_recipe(self.state, self.payload)
        self.assertEqual(run.metadata['status'], 'ok')
        builder.assert_not_called()
        self.assertFalse((self.root / 'viewer_test').exists())

    def test_collection_does_not_resolve_inputs_or_write_viewer(self):
        with patch('viewer.project.project_inputs') as inputs, patch('viewer.project.build_project') as builder:
            with recipe.collection(), recipe.step('home.viewer', self.payload['steps'][0], recording=True):
                controler.startup_viewer(self.state, **self.answers)
        inputs.assert_not_called()
        builder.assert_not_called()

    def test_cli_viewer_needs_no_machine_pixel_size(self):
        path = self.root / 'recipe.json'
        path.write_text(json.dumps(self.payload))
        with patch.object(controler, 'headless_state', return_value=self.state) as state, \
             patch.object(controler, 'replay_recipe') as replay:
            replay.return_value.metadata = {'status': 'ok'}
            self.assertEqual(run_recipe.main(['--project', str(self.root), '--run', str(path)]), 0)
        state.assert_called_once_with(str(self.root), require_pixel_size=False)


if __name__ == '__main__':
    unittest.main()
