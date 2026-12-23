"""Nearest-class UI/recipes operate inside the existing repeat and marker-subset branch."""

from copy import deepcopy
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import torch

from Machine_Learning import torch_cluster as engine
from support import io_adapter as io
from support import recipe_actions_v0 as actions
from support import recipe_v0 as recipe
from test_recipe_legacy_baseline import legacy_functions


ROOT = Path(__file__).resolve().parents[1]
NAMES = {"assignClassNearestED", "_prompt_assignment_markers", "_prompt_recipe_column",
         "_prompt_recipe_values", "_prompt_normalize_before_clustering", "_normalize_flag_true",
         "_scoped_cluster_output_name", "logInput", "clustering", "main", "mainMenu", "menu",
         "_apply_cluster_feature_subset", "_cluster_key_matches"}


class NearestEDAssignmentTests(unittest.TestCase):
    def setUp(self):
        io.init_headless()
        self.addCleanup(io.init_terminal)
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, threads)
        self.ns = legacy_functions(ROOT / "analysis/IFprocessing7.py", NAMES,
            {"recipe": recipe, "recipe_actions": actions, "io": io, "ml_tc": engine,
             "np": np, "pd": pd, "print": Mock(), "LOG": [], "CLUSTER_PREFIX": "",
             "CLUSTER_FULL_DF": None, "CATN": "", "PROGRESS_ENABLED": False,
             "ifprog": SimpleNamespace(reset_progress=Mock(), tick_progress=Mock(), clear_progress=Mock()),
             "ifv": SimpleNamespace(getCats=Mock(return_value=["marker"]),
                                     _repeat_value_matches=lambda group, keys: True)})
        ids = ["a", "b", "u"]
        self.frames = [pd.DataFrame({"marker": [0., 10., 9.], "other": [0., 100., 1.]}, index=ids),
                       pd.DataFrame({"CNN": pd.Categorical(["A", "B", "unlabeled"])}, index=ids),
                       pd.DataFrame({"X": [1., 2., 3.], "Y": [1., 2., 3.]}, index=ids)]
        self.args = dict(reference_column="CNN", target_values=["unlabeled"], markers=["marker"],
                         normalize="n", output_column="")

    def test_preserves_measurements_known_labels_and_source_annotation(self):
        before = deepcopy(self.frames)
        actual, _ = self.ns["assignClassNearestED"](self.frames, **self.args)
        self.assertEqual(actual[1]["CNN__nearest_ED"].tolist(), ["A", "B", "B"])
        for actual_frame, old in zip(self.frames, before):
            pd.testing.assert_frame_equal(actual_frame, old)
        pd.testing.assert_frame_equal(actual[0], before[0])
        pd.testing.assert_frame_equal(actual[2], before[2])
        with self.assertRaisesRegex(ValueError, "already exists"):
            self.ns["assignClassNearestED"](actual, **self.args)

    def test_blank_missing_labels_multiple_targets_and_no_target_group(self):
        self.frames[1]["CNN"] = ["A", "", np.nan]
        result, _ = self.ns["assignClassNearestED"](self.frames, **dict(self.args, target_values=["", "nan"]))
        self.assertEqual(result[1]["CNN__nearest_ED"].tolist(), ["A", "A", "A"])
        result, _ = self.ns["assignClassNearestED"](self.frames, **self.args)
        self.assertTrue(pd.isna(result[1]["CNN__nearest_ED"].iloc[2]))
        self.frames[1]["CNN"] = "unlabeled"
        with self.assertRaisesRegex(ValueError, "reference"):
            self.ns["assignClassNearestED"](self.frames, **self.args)

    def test_collection_prompts_to_reuse_subset_and_records_selected_markers(self):
        io.init_terminal()
        self.ns["CLUSTER_FULL_DF"] = self.frames[0]
        subset = [self.frames[0][["marker"]], *self.frames[1:]]
        for reply, expected in (("", ["marker"]), ("n", ["other"])):
            with self.subTest(reply=reply):
                self.ns["ifv"].getCats = Mock(return_value=["other"])
                self.ns["input"] = Mock(side_effect=["0", "2", "", reply, "n"])
                with patch.object(io, "iget", return_value=""), recipe.collection(), \
                     recipe.step("ifp.assign_nearest_ed", recording=True) as step:
                    self.assertEqual(self.ns["assignClassNearestED"](subset), ([], []))
                self.assertEqual(step.row["with"], dict(self.args, markers=expected))
                self.assertEqual(self.ns["ifv"].getCats.call_count, int(reply == "n"))
                prompts = [call.args[0] for call in self.ns["input"].call_args_list]
                self.assertTrue(any("reuse clustering marker subset?" in prompt for prompt in prompts))

    def test_declined_subset_can_use_full_features_and_context_is_restored(self):
        self.ns["CLUSTER_FULL_DF"] = self.frames[0]
        subset = [self.frames[0][["marker"]], *self.frames[1:]]
        actual, _ = self.ns["assignClassNearestED"](subset, **dict(self.args, markers=["other"]))
        self.assertEqual(actual[1]["CNN__nearest_ED"].iloc[-1], "A")
        self.ns["CLUSTER_FULL_DF"] = None
        old = self.ns["menu"]
        self.ns["menu"] = Mock(side_effect=KeyboardInterrupt)
        try:
            with self.assertRaises(KeyboardInterrupt):
                self.ns["clustering"](self.frames, subset={"mode": "all", "prefix": "test", "keys": []})
        finally:
            self.ns["menu"] = old
        self.assertIsNone(self.ns["CLUSTER_FULL_DF"])
        self.assertEqual(self.ns["CLUSTER_PREFIX"], "")

    def test_real_recipe_repeat_groups_get_independent_references_and_headless_replay(self):
        a = deepcopy(self.frames)
        a[1]["patient"] = "p1"
        b = [frame.rename(index=lambda value: "p2_" + value) for frame in self.frames]
        # Reverse class meanings in p2: its target is near A, not B.
        b[0]["marker"] = [100., 110., 101.]
        b[1]["patient"] = "p2"
        frames = [pd.concat([a[i], b[i]]) for i in range(3)]
        proof = {"name": "nearest_ed", "steps": [{"do": "home.analysis", "with": {
            "repeat_column": "patient", "key_strings": []}, "steps": [
                {"do": "ifp.clustering", "with": {"subset": {
                    "mode": "include", "prefix": "markers", "keys": ["marker!"]}}, "steps": [
                        {"do": "ifp.assign_nearest_ed", "with": self.args}]}]}]}
        recipe.check(proof)
        row = proof["steps"][0]
        with patch.object(actions.Action, "resolve", lambda action: self.ns[action.target.split(":")[1]]), \
             patch.object(io, "iget", side_effect=AssertionError("Replay prompted")), \
             recipe.step("home.analysis", row):
            actual = self.ns["main"](*frames, **row["with"], commands=row["steps"])
        column = "markers_CNN__nearest_ED__patient"
        self.assertEqual(actual[1].loc[["u", "p2_u"], column].tolist(), ["B", "A"])
        pd.testing.assert_frame_equal(actual[0], frames[0])
        pd.testing.assert_frame_equal(actual[2], frames[2])
        pd.testing.assert_series_equal(actual[1]["CNN"], frames[1]["CNN"])
        self.assertIsNone(self.ns["CLUSTER_FULL_DF"])

    def test_gui_controller_records_and_headless_controller_replays_same_labels(self):
        import controler
        from test_recipe_integration import ScriptedGui

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            def state():
                return controler.SessionState(df=self.frames[0].copy(), obs=self.frames[1].copy(),
                    dfxy=self.frames[2].copy(), project_root=root, data_folder=root, build_folder=root,
                    figure_folder=root / "figs", pixel_size_um=.325, stem="ed", suppress_plot_windows=True)

            payload = {"name": "nearest_ed_gui", "steps": [{"do": "home.analysis", "with": {
                "repeat_column": "all data", "key_strings": []}, "steps": [{
                    "do": "ifp.clustering", "with": {"subset": {
                        "mode": "include", "prefix": "marker", "keys": ["marker!"]}},
                    "steps": [{"do": "ifp.assign_nearest_ed"}]}]}]}
            gui = ScriptedGui(["0", "2", "", "", "n", ""])
            io.init_gui(object(), gui)
            live = state()
            with patch.multiple(controler, MASTER_CONFIG_PATH=root / "machine/master.txt",
                                PROJECTS_FILE=root / "machine/projects.csv", _MASTER_CONFIG_CACHE=None,
                                _PROJECTS_DF_CACHE=None, _PROJECT_CONFIG_CACHE={}):
                run = controler.replay_recipe(live, payload)
                self.assertEqual(run.metadata["status"], "ok")
                self.assertEqual(len(gui.prompts), 6)
                self.assertTrue(any(meta and meta.get("options") for _, meta in gui.prompts))
                self.assertEqual(live.obs["marker_CNN__nearest_ED"].tolist(), ["A", "B", "B"])
                frozen = recipe.load_recipe(run.folder / "recipe.json")
                io.init_headless()
                replay = state()
                with patch.object(io, "iget", side_effect=AssertionError("Replay prompted")):
                    rerun = controler.replay_recipe(replay, frozen)
                self.assertEqual(rerun.metadata["status"], "ok")
                pd.testing.assert_frame_equal(replay.df, live.df)
                pd.testing.assert_frame_equal(replay.obs, live.obs)


if __name__ == "__main__":
    unittest.main()
