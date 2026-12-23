"""Known-centroid assignment and reproducible in-house k-means restarts."""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from Machine_Learning import torch_cluster as engine


class TorchCentroidEngineTests(unittest.TestCase):
    def setUp(self):
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, threads)
        self.frame = pd.DataFrame({"a": [0., 1., 2., 8., 10., 20., 40., 41.],
                                   "b": [10., 30., 80., 1., 5., 2., 10., 11.]})

    def test_normalization_is_explicit_and_does_not_change_input(self):
        original = self.frame.copy()
        for normalize in (False, True):
            with patch.object(engine, "solve_centroids", wraps=engine.solve_centroids) as fit:
                _, _, meta = engine.cluster_dataframe(self.frame, n_clusters=2, normalize=normalize, n_init=1)
            expected = engine._standardize_frame(self.frame) if normalize else self.frame
            pd.testing.assert_frame_equal(fit.call_args.args[0], expected)
            self.assertEqual(meta["scaled_input"], normalize)
        pd.testing.assert_frame_equal(self.frame, original)

    def test_multiple_starts_select_lowest_inertia_and_are_reproducible(self):
        for init in ("random", "k-means++"):
            with self.subTest(init=init):
                single = [engine.cluster_dataframe(self.frame, n_clusters=3, init=init,
                                                   n_init=1, seed=i)[2]["inertia"] for i in range(5)]
                labels, centers, meta = engine.cluster_dataframe(self.frame, n_clusters=3, init=init, n_init=5)
                self.assertEqual(meta["start_inertias"], single)
                self.assertEqual(meta["inertia"], min(single))
                labels2, centers2, _ = engine.cluster_dataframe(self.frame, n_clusters=3, init=init, n_init=5)
                pd.testing.assert_series_equal(labels, labels2)
                pd.testing.assert_frame_equal(centers, centers2)

    def test_plus_plus_seeding_and_identical_rows(self):
        data = torch.tensor([[0., 0.], [0., 0.], [5., 5.], [5., 5.], [10., 10.]])
        centers = engine._kmeans_plus_plus(data, 3, seed=0)
        self.assertEqual(len(torch.unique(centers, dim=0)), 3)
        labels, _, meta = engine.cluster_dataframe(pd.DataFrame(np.ones((5, 2))), n_clusters=3, n_init=2)
        self.assertEqual(len(labels), 5)
        self.assertEqual(meta["inertia"], 0)
        with self.assertRaises(ValueError):
            engine.cluster_dataframe(self.frame, n_clusters=20)
        with self.assertRaises(ValueError):
            engine.cluster_dataframe(self.frame, n_clusters=2, n_init=0)

    def test_supplied_centroids_run_once_and_cli_options(self):
        centers = torch.tensor([[0., 0.], [10., 10.]])
        _, _, meta = engine.cluster_dataframe(self.frame, n_clusters=2, centroids=centers, n_init=5, normalize=False)
        self.assertEqual(meta["n_init"], 1)
        self.assertEqual(meta["init"], "provided")
        args = engine.parse_args(["--input-csv", "test.csv", "--normalize", "n", "--n-init", "3", "--init", "random"])
        self.assertEqual((args.normalize, args.n_init, args.init), ("n", 3, "random"))

    def test_fixed_class_means_not_nearest_cell_and_not_reclustering(self):
        reference = pd.DataFrame({"marker": [0., 10., 6.]}, index=["a1", "a2", "b"])
        labels = pd.Series(["A", "A", "B"], index=reference.index)
        targets = pd.DataFrame({"marker": [9.]}, index=["new"])
        # Nearest cell is A at 10, but nearest class mean is B at 6 (A mean is 5).
        actual = engine.assign_nearest_centroid(reference, labels, targets, normalize=False)
        self.assertEqual(actual.to_dict(), {"new": "B"})
        self.assertEqual(reference["marker"].tolist(), [0., 10., 6.])

    def test_reference_scaling_is_shared_and_controls_feature_dominance(self):
        reference = pd.DataFrame({"large": [0., 1000.], "small": [0., 1.]})
        labels = pd.Series(["A", "B"])
        target = pd.DataFrame({"large": [600.], "small": [0.]}, index=["new"])
        self.assertEqual(engine.assign_nearest_centroid(reference, labels, target, normalize=False).iloc[0], "B")
        self.assertEqual(engine.assign_nearest_centroid(reference, labels, target, normalize=True).iloc[0], "A")

    def test_assignment_constant_features_missing_inputs_and_batches(self):
        reference = pd.DataFrame({"x": [0., 1., 9., 10.], "constant": 2.})
        labels = pd.Series(pd.Categorical(["A", "A", "B", "B"], categories=["A", "B", "unused"]))
        targets = pd.DataFrame({"x": np.r_[np.zeros(65536), 10.], "constant": 2.})
        actual = engine.assign_nearest_centroid(reference, labels, targets)
        self.assertEqual(actual.iloc[-1], "B")
        self.assertTrue(actual.iloc[:-1].eq("A").all())
        self.assertTrue(engine.assign_nearest_centroid(reference, labels, targets.iloc[:0]).empty)
        with self.assertRaisesRegex(ValueError, "reference"):
            engine.assign_nearest_centroid(reference.iloc[:0], labels.iloc[:0], targets)
        reference.iloc[0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "finite"):
            engine.assign_nearest_centroid(reference, labels, targets)


if __name__ == "__main__":
    unittest.main()
