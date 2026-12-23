"""Strict majority assignment and the shared per-ROI recipe execution path."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
from scipy.stats import zscore

from support import io_adapter as io
from support import recipe_actions_v0 as actions
from support import recipe_v0 as recipe
from test_recipe_legacy_baseline import legacy_functions


ROOT = Path(__file__).resolve().parents[1]


class ClusterMajorityTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.ns = legacy_functions(ROOT / "analysis/IFprocessing7.py",
                                   {"autotype", "_safe_token", "_prompt_recipe_column", "logInput"},
                                   {"pd": pd, "Path": Path, "recipe": recipe, "print": Mock(), "LOG": []})
        labels = ["SMA_STROMAL"] * 3 + ["EPI", None] + ["T", "T", "B", "B"]
        labels += ["T", "T", "B", "B", "EPI"] + ["EPI", None, " "] + [None, ""]
        clusters = ["majority"] * 5 + ["tie"] * 4 + ["plurality"] * 5 + ["missing"] * 3 + ["empty"] * 2
        ids = pd.Index(["c" + str(i) for i in range(len(labels))], name="cell")
        self.frames = [pd.DataFrame({"marker": np.arange(len(ids))}, index=ids),
                       pd.DataFrame({"cluster": clusters, "human": labels}, index=ids),
                       pd.DataFrame({"x": np.arange(len(ids)), "y": 0}, index=ids)]
        self.args = dict(cluster_columns=["cluster"], reference_column="human",
                         output_suffix="__human", summary_csv="")
        io.init_headless()
        self.addCleanup(io.init_terminal)

    def test_majority_not_plurality_and_missing_cells_stay_in_denominator(self):
        before = deepcopy(self.frames)
        args = dict(self.args, summary_csv=str(self.root / "summary.csv"))
        with recipe.step("ifp.autotype") as step:
            actual, _ = self.ns["autotype"](self.frames, cat="ROI01", **args)
        expected = ["SMA_STROMAL"] * 5 + ["unlabelled"] * 14
        self.assertEqual(actual[1]["cluster__human"].tolist(), expected)
        for original, saved in zip(self.frames, before):
            pd.testing.assert_frame_equal(original, saved)
        pd.testing.assert_frame_equal(actual[0], before[0])
        pd.testing.assert_frame_equal(actual[2], before[2])
        path = self.root / "summary_ROI01.csv"
        self.assertEqual(step.outputs, [str(path.resolve())])
        table = pd.read_csv(path).set_index("cluster")
        self.assertEqual(table.loc["majority", "n_cells"], 5)
        self.assertEqual(table.loc["majority", "top_fraction"], .6)
        self.assertEqual(table.loc["majority", "runner_up_count"], 1)
        self.assertAlmostEqual(table.loc["majority", "margin_fraction"], .4)
        self.assertEqual(table.loc["missing", "top_fraction"], 1 / 3)
        self.assertEqual(table.loc["empty", "top_count"], 0)

    def test_multiple_categorical_cluster_columns_and_literal_unlabelled(self):
        self.frames[1]["other"] = pd.Categorical(["all"] * len(self.frames[1]), categories=["all", "unused"])
        self.frames[1]["human"] = "unlabelled"
        actual, _ = self.ns["autotype"](self.frames, **dict(self.args, cluster_columns=["cluster", "other"]))
        self.assertEqual(actual[1]["cluster__human"].unique().tolist(), ["unlabelled"])
        self.assertEqual(actual[1]["other__human"].unique().tolist(), ["unlabelled"])

    def test_invalid_inputs_fail_before_any_output_is_added(self):
        for overrides in ({"cluster_columns": []}, {"cluster_columns": ["cluster", "cluster"]},
                          {"cluster_columns": ["absent"]}, {"reference_column": "cluster"},
                          {"output_suffix": ""}):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                self.ns["autotype"](self.frames, **dict(self.args, **overrides))
            self.assertNotIn("cluster__human", self.frames[1])
        self.frames[1]["cluster__human"] = "existing"
        with self.assertRaisesRegex(ValueError, "already exists"):
            self.ns["autotype"](self.frames, **self.args)
        self.assertTrue(self.frames[1]["cluster__human"].eq("existing").all())

    def test_missing_cluster_ids_fail_instead_of_silently_dropping_cells(self):
        for missing in (None, " "):
            self.frames[1].iloc[0, 0] = missing
            with self.assertRaisesRegex(ValueError, "Missing cluster IDs"):
                self.ns["autotype"](self.frames, **self.args)

    def test_real_bcc_recipe_cluster_inputs_and_review_outputs_are_not_confused(self):
        payload = json.loads((ROOT / 'prefab_recipes/misc recipes/bcc_v3_heldout_cluster_review_20261222.json').read_text())
        recipe.check(payload)
        analysis = payload['steps'][1]
        self.assertEqual(analysis['with']['repeat_column'], 'slide_scene')
        clustering, typing = analysis['steps']
        prefix = clustering['with']['subset']['prefix']
        expected = [f'{prefix}_{family}_100__slide_scene' for family in ('Kmeans', 'GMM')]
        majority = typing['steps'][0]['with']
        self.assertEqual(majority['cluster_columns'], expected)
        review = payload['steps'][-1]['with']['settings']
        self.assertEqual(review['columns'], [c + majority['output_suffix'] for c in expected] + ['validation_truth'])

    def test_collection_records_named_answers_without_running_or_writing(self):
        io.init_terminal()
        self.ns["ifv"] = SimpleNamespace(getCats=Mock(return_value=["cluster"]))
        replies = iter(["1", ""])
        self.ns["input"] = lambda prompt, **kwargs: next(replies) or kwargs.get("default", "")
        with patch.object(io, "iget", return_value=""), recipe.collection(), \
                recipe.step("ifp.autotype", recording=True) as step:
            self.assertEqual(self.ns["autotype"](self.frames), ([], []))
        self.assertEqual(step.row["with"], dict(self.args, output_suffix="__majority"))
        self.assertEqual(list(self.root.iterdir()), [])
        io.init_headless()
        with recipe.step("ifp.autotype"), self.assertRaises(recipe.MissingAnswer):
            self.ns["autotype"](self.frames)

    def test_four_roi_recipe_runs_all_three_engines_on_zscored_marker_views(self):
        calls = {name: [] for name in ("kmeans", "gmm", "leiden")}

        class Engine:
            def __init__(self, name):
                self.name = name

            def fit(self, frame):
                calls[self.name].append(frame.copy())
                self.labels_ = np.array([0, 0, 1, 1])
                return self

            def predict(self, frame):
                return self.labels_

        class AnnData:
            def __init__(self, frame, obs):
                self.X, self.obs = frame.copy(), obs.copy()

        def leiden(data, key_added, resolution):
            calls["leiden"].append(data.X.copy())
            data.obs[key_added] = ["0", "0", "1", "1"]

        progress = SimpleNamespace(reset_progress=Mock(), tick_progress=Mock(), clear_progress=Mock())
        names = {"main", "mainMenu", "menu", "clustering", "celltyping", "_apply_cluster_feature_subset",
                 "_cluster_key_matches", "kmeans", "gmm", "leiden", "_zscore_for_clustering",
                 "_normalize_flag_true", "_scoped_cluster_output_name", "_scoped_cluster_labels",
                 "_prompt_normalize_before_clustering"}
        self.ns.update(np=np, ZSC=zscore, recipe_actions=actions, ifprog=progress,
                       KMeans=lambda **kwargs: Engine("kmeans"), GMM=lambda **kwargs: Engine("gmm"),
                       CLUSTER_PREFIX="", CLUSTER_FULL_DF=None, CATN="", PROGRESS_ENABLED=False,
                       _load_scanpy_stack=lambda action: (SimpleNamespace(pp=SimpleNamespace(neighbors=Mock()),
                           tl=SimpleNamespace(leiden=leiden)), SimpleNamespace(AnnData=AnnData)),
                       ifv=SimpleNamespace(_repeat_value_matches=lambda group, keys: True))
        legacy_functions(ROOT / "analysis/IFprocessing7.py", names, self.ns)
        parts = []
        for i in range(4):
            ids = [f"ROI{i}_{j}" for j in range(4)]
            parts.append([pd.DataFrame({"marker_A": (np.arange(4) + 1) * (i + 1) + i * 100,
                                        "CNN_probability": [.1, .2, .8, .9]}, index=ids),
                          pd.DataFrame({"slide_scene": f"ROI{i}", "Primary Celltype":
                                        ["SMA_STROMAL", "SMA_STROMAL", "EPI", "EPI"]}, index=ids),
                          pd.DataFrame({"x": range(4), "y": 0}, index=ids)])
        frames = [pd.concat([part[j] for part in parts]) for j in range(3)]
        proof = json.loads((ROOT / "prefab_recipes/proof_cluster_majority.json").read_text())
        recipe.check(proof)
        row = proof["steps"][1]
        row["steps"][1]["steps"][0]["with"]["summary_csv"] = str(self.root / "majority.csv")
        resolve = lambda action: self.ns[action.target.split(":")[1]]
        with patch.object(actions.Action, "resolve", resolve), recipe.step("home.analysis", row):
            result = self.ns["main"](*frames, **row["with"], commands=row["steps"])
        for name, seen in calls.items():
            self.assertEqual(len(seen), 4, name)
            for frame in seen:
                self.assertEqual(frame.columns.tolist(), ["marker_A"])
                np.testing.assert_allclose(frame.mean(), 0, atol=1e-12)
                np.testing.assert_allclose(frame.std(ddof=0), 1, atol=1e-12)
        pd.testing.assert_frame_equal(result[0], frames[0])
        pd.testing.assert_frame_equal(result[2], frames[2])
        for family in ("Kmeans_2", "GMM_2", "Leiden_1.0"):
            output = f"markers_{family}__slide_scene__human_majority"
            self.assertEqual(result[1][output].tolist(), frames[1]["Primary Celltype"].tolist())
        self.assertEqual(len(list(self.root.glob("majority_ROI*.csv"))), 4)


if __name__ == "__main__":
    unittest.main()
