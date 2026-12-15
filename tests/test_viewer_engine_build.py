import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image

from viewer import build
from viewer.records import make_record, materialize


class BuildTests(unittest.TestCase):
    def fixture(self, root):
        context = {"contract": "dasv.context", "version": 1, "dataset": "synthetic", "cell_index_rev": "full",
                   "scenes": {"A": ["A_1", "A_2"], "B": ["B_1"]}}
        sources = {}
        for scene in ("A", "B"):
            folder = root / scene
            folder.mkdir()
            mask = np.zeros((5, 6), dtype=np.uint32)
            mask[:2, :2] = 1
            if scene == "A":
                mask[3:, 3:] = 4
            Image.fromarray(mask).save(folder / "mask.tif")
            Image.fromarray(np.arange(30, dtype=np.uint16).reshape(5, 6)).save(folder / "CD45.tif")
            sources[scene] = {"mask": folder / "mask.tif", "channels": {"CD45": folder / "CD45.tif"},
                              "labels": {"A_1": 1, "A_2": 4} if scene == "A" else {"B_1": 1}}
        return context, sources

    def test_subset_then_superset_reuses_assets_not_scope(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            context, sources = self.fixture(root)
            cache = root / "shared-cache"
            first = build.build_bundle(context, sources, {"scenes": ["A"], "channels": ["CD45"], "cells": {"A": ["A_1"]}}, cache, root / "subset")
            self.assertEqual(first["report"]["written"], 2)
            record = make_record(first["index"]["context"], column="review", name="Review", scope=["A"], changes={"A_1":"checked"})
            original_reader = build.read_channel
            def selected_reader(path):
                self.assertNotEqual(Path(path).parent.name, "A", "cached A TIFF was reread")
                return original_reader(path)
            with mock.patch.object(build, "read_channel", side_effect=selected_reader):
                second = build.build_bundle(context, sources, {"scenes": ["A", "B"], "channels": ["CD45"]}, cache, root / "superset")
            self.assertEqual(second["report"]["reused"], 2)
            self.assertEqual(second["report"]["written"], 2)
            self.assertEqual(second["index"]["context"]["scenes"], context["scenes"])
            self.assertEqual(second["report"]["cells"], 3)
            self.assertNotEqual(first["index"]["context"]["cell_index_rev"], second["index"]["context"]["cell_index_rev"])
            carried = materialize([record], second["index"]["context"], strict=True)
            self.assertEqual(carried["columns"][0]["values"], {"A_1":"checked"})
            for scene in second["index"]["scenes"].values():
                self.assertTrue((root / "superset" / scene["geometry"]).is_file())
                self.assertTrue((root / "superset" / scene["channels"]["CD45"]).is_file())

    def test_empty_unknown_or_out_of_scope_requests_never_broaden(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            context, sources = self.fixture(root)
            for selection in ({"scenes": [], "channels": ["CD45"]}, {"scenes": ["C"], "channels": ["CD45"]},
                              {"scenes": ["A"], "channels": []}, {"scenes": ["A"], "channels": ["typo"]},
                              {"scenes": ["A"], "channels": ["CD45"], "cells": {"A": []}},
                              {"scenes": ["A"], "channels": ["CD45"], "cells": {"A": ["B_1"]}}):
                with self.subTest(selection=selection), self.assertRaises(ValueError):
                    build.build_bundle(context, sources, selection, root / "cache", root / "invalid")
                self.assertFalse((root / "invalid").exists())

    def test_source_change_invalidates_only_its_derivative(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            context, sources = self.fixture(root)
            selection = {"scenes": ["A"], "channels": ["CD45"]}
            build.build_bundle(context, sources, selection, root / "cache", root / "first")
            Image.fromarray(np.full((5, 6), 25, dtype=np.uint16)).save(sources["A"]["channels"]["CD45"])
            result = build.build_bundle(context, sources, selection, root / "cache", root / "second")
            self.assertEqual(result["report"]["written"], 1)
            self.assertEqual(result["report"]["reused"], 1)

    def test_preflight_streams_aligned_tables_preserving_original_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            triplet = run / "das_triplet"
            triplet.mkdir()
            (triplet / "export.json").write_text(json.dumps({"stem": "data", "source_masks": {"A": str(run / "mask.tif")}}), encoding="utf-8")
            for suffix, rows in {
                "obs": [["", "slide_scene", "cellid"], [" A_1 ", "A", "1"], ["B_1", "B", "1"]],
                "df": [["", "value"], [" A_1 ", "1"], ["B_1", "0"]],
                "dfxy": [["", "DAPI_X", "DAPI_Y"], [" A_1 ", "0.25", "1.125"], ["B_1", "2", "3"]],
            }.items():
                with (triplet / ("data_" + suffix + ".csv")).open("w", newline="") as stream:
                    csv.writer(stream).writerows(rows)
            report = build.preflight_tree_triplet(run, ["A"])
            self.assertEqual(report["triplet_rows"], 2)
            self.assertEqual(report["selected_rows"], 1)
            self.assertEqual(report["first_cells"]["A"]["obs"], " A_1 ")
            self.assertEqual(report["first_cells"]["A"]["xy"], [0.25, 1.125])
            self.assertFalse(report["mask_labels_validated"])


if __name__ == "__main__":
    unittest.main()
