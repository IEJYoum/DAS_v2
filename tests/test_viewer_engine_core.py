import copy
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile
import unittest
import zlib
from unittest import mock

import numpy as np

from viewer.contracts import validate_context, validate_record
from viewer.geometry import decode_mask, encode_mask
from viewer.records import decode_record, encode_record, load_store, make_record, materialize, write_record

FIXTURE = Path(__file__).parent / "fixtures/viewer_engine_core.json"


def vectors():
    fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
    records = []
    for edit in fixture["edits"]:
        edit = dict(edit)
        record = make_record(fixture["context"], record_id=edit.pop("id"), **edit)
        record["at"] = "2026-12-15T00:00:00Z"
        records.append(record)
    return fixture, records


class RecordTests(unittest.TestCase):
    def setUp(self):
        self.fixture, self.records = vectors()
        self.context = self.fixture["context"]

    def test_sequential_edits_and_forks_are_order_independent(self):
        result = materialize(self.records, self.context)
        self.assertEqual(result, materialize(list(reversed(self.records)), self.context))
        types = [c for c in result["columns"] if c["column"] == "celltype"]
        self.assertEqual(len(types), 2)
        self.assertEqual({c["name"] for c in types}, {"Celltype", "Celltype_2"})
        self.assertEqual({c["revision"] for c in types}, {"r2", "r3"})
        self.assertEqual(result["aliases"]["r1_copy"], "r1")
        self.assertEqual(result["aliases"]["n0_copy"], "n0")
        self.assertEqual(len(result["columns"]), 4)
        self.assertEqual(types[0]["values"][" A_1 "], "EPI")
        self.assertEqual(types[0]["values"]["__proto__"], "")
        sequential = materialize(self.records[:2], self.context)
        self.assertEqual(len(sequential["columns"]), 1)
        self.assertEqual(sequential["columns"][0]["revision"], "r1")

    def test_invalid_identity_type_version_scope_and_parent_fail(self):
        for change in ({"version": 2}, {"version": True}, {"dataset": "other"},
                       {"scope": []}, {"scope": ["missing"]}, {"scope": ["A", "A"]},
                       {"changes": {"A_1": "not the exact key"}}, {"changes": {"A_2": 1}},
                       {"id": "../../bad"}, {"unexpected": True}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_record({**self.records[0], **change}, self.context)
        for value in (True, float("nan"), float("inf"), 2**53, 10**400):
            with self.subTest(value=value), self.assertRaises(ValueError):
                validate_record({**self.records[5], "changes": {"B_1": value}}, self.context)
        with self.assertRaisesRegex(ValueError, "missing parent"):
            materialize([self.records[1]], self.context, strict=True)
        with self.assertRaisesRegex(ValueError, "operation ID"):
            materialize([self.records[0], {**self.records[2], "operation": "op0"}], self.context, strict=True)
        with self.assertRaisesRegex(ValueError, "parent column"):
            materialize([self.records[0], {**self.records[1], "column": "other"}], self.context, strict=True)

    def test_same_record_id_conflict_and_existing_name_collision(self):
        with self.assertRaisesRegex(ValueError, "record ID"):
            materialize([self.records[0], {**self.records[0], "changes": {"A_2": "different"}}], self.context, strict=True)
        existing = make_record(self.context, column="zz", name="Celltype_2", scope=["A"], changes={"A_2": "x"})
        self.assertEqual({c["name"] for c in materialize(self.records[:3] + [existing], self.context)["columns"]},
                         {"Celltype", "Celltype_2", "Celltype_3"})

    def test_envelope_integrity_and_immutable_publication(self):
        with tempfile.TemporaryDirectory() as tmp:
            record = self.records[0]
            self.assertEqual(decode_record(encode_record(record, self.context), self.context), record)
            encoded = json.loads(encode_record(record, self.context))
            encoded["payload"] += " "
            with self.assertRaisesRegex(ValueError, "integrity"):
                decode_record(json.dumps(encoded), self.context)
            first = write_record(tmp, record, self.context)
            self.assertEqual(write_record(tmp, record, self.context)["status"], "already_written")
            original = Path(first["path"]).read_bytes()
            other=write_record(tmp, {**record, "changes": {"A_2":"different"}}, self.context)
            self.assertNotEqual(first['path'],other['path'])
            self.assertEqual(Path(first["path"]).read_bytes(), original)
            self.assertTrue(materialize(load_store(tmp,self.context)['records'],self.context)['errors'])
            Path(other['path']).unlink()
            Path(tmp, "unfinished.json").write_text('',encoding='utf-8')
            Path(tmp, "broken.json").write_text("broken", encoding="utf-8")
            loaded = load_store(tmp, self.context)
            self.assertEqual(loaded["pending"], ["unfinished.json"])
            self.assertEqual(len(loaded["errors"]), 1)
            self.assertEqual(loaded["records"], [record])

    def test_records_survive_scope_and_provenance_changes_without_broadening_edits(self):
        subset = {**self.context, "cell_index_rev": "other-bundle", "scenes": {"A": [" A_1 "]}}
        result = materialize(self.records, subset)
        self.assertFalse(result["errors"])
        self.assertTrue(any(c["out_of_scope"] for c in result["columns"]))
        self.assertTrue(all(set(c["values"]) <= {" A_1 "} for c in result["columns"]))
        self.assertEqual(decode_record(encode_record(self.records[0], self.context), subset), self.records[0])
        self.assertEqual(materialize(self.records, self.context)["columns"], materialize(self.records, {**self.context, "cell_index_rev": "superset"})["columns"])
        with self.assertRaisesRegex(ValueError, "out-of-scope"):
            make_record(subset, column="c", name="c", scope=["A"], changes={"A_2": "bad"})
        with self.assertRaisesRegex(ValueError, "out-of-scope"):
            validate_record({**self.records[0], "scope": ["B"], "changes": {" A_1 ": "bad"}}, self.context, allow_external=True)

    def test_broken_lineages_do_not_block_healthy_columns(self):
        healthy = self.records[5]
        orphan = {**self.records[0], "parent": "missing"}
        child = self.records[1]
        bad_edit = {**self.records[2], "changes": {"A_2": 123}}
        cycle = {**self.records[3], "parent": "r2"}
        for records in ([healthy, orphan, child], [healthy, bad_edit, cycle], [None, healthy]):
            result = materialize(records, self.context)
            self.assertEqual(result, materialize(list(reversed(records)), self.context))
            self.assertEqual([c["column"] for c in result["columns"]], [healthy["column"]])
            self.assertTrue(result["errors"])
            with self.assertRaises(ValueError):
                materialize(records, self.context, strict=True)
        first = {**self.records[0], "operation": "collision"}
        second = {**healthy, "operation": "collision"}
        result = materialize([first, second, child], self.context)
        self.assertFalse(result["columns"])
        self.assertEqual(len(result["errors"]), 3)

    def test_earlier_publication_keeps_name_despite_random_ids_and_extensions(self):
        early = make_record(self.context, column="zzz", name="roi", scope=["A"], changes={"A_2": "x"}, record_id="zzz")
        early["at"] = "2026-12-14T00:00:00Z"
        late = {**early, "column": "aaa", "id": "aaa", "operation": "late", "at": "2026-12-15T00:00:00Z"}
        child = {**early, "id": "child", "operation": "child", "parent": "zzz", "changes": {"A_2": "y"}, "at": "2026-12-16T00:00:00Z"}
        records = [late, early, child]
        result = materialize(records, self.context)
        self.assertEqual(result, materialize(list(reversed(records)), self.context))
        self.assertEqual({c["column"]: c["name"] for c in result["columns"]}, {"zzz": "roi", "aaa": "roi_2"})

    def test_concurrent_writers_never_overwrite_another_record(self):
        with tempfile.TemporaryDirectory() as tmp:
            records = self.records[:3]
            with ThreadPoolExecutor(max_workers=3) as pool:
                list(pool.map(lambda r: write_record(tmp, r, self.context), records))
            self.assertEqual(len(load_store(tmp, self.context)["records"]), 3)
            record = self.records[5]
            def save(_):
                return write_record(tmp, record, self.context)["status"]
            with ThreadPoolExecutor(max_workers=4) as pool:
                receipts = list(pool.map(save, range(4)))
            self.assertGreaterEqual(receipts.count("written"), 1)
            self.assertTrue(set(receipts)<={'written','already_written'})
            self.assertEqual(len(load_store(tmp, self.context)["records"]), 4)

    def test_interrupted_atomic_file_write_is_not_a_committed_record(self):
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch("viewer.records.os.replace", side_effect=OSError("unavailable")):
                with self.assertRaises(OSError):
                    write_record(tmp, self.records[0], self.context)
            state = load_store(tmp, self.context)
            self.assertFalse(state["records"])
            self.assertFalse(state["pending"])
            self.assertFalse(state["errors"])


class PilotOwnershipTests(unittest.TestCase):
    def test_concurrent_session_is_refused_before_browser_or_store_writes(self):
        from viewer.pilot import execute
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            session = root / "session.json"
            session.write_text("original", encoding="utf-8")
            (root / "session.json.busy").mkdir()
            with mock.patch("viewer.pilot.browser_request", side_effect=AssertionError("browser should not run")):
                with self.assertRaisesRegex(ValueError, "busy"):
                    execute({}, root / "store", session_path=session)
            self.assertEqual(session.read_text(), "original")
            self.assertFalse((root / "store").exists())


class GeometryTests(unittest.TestCase):
    def test_lossless_golden_masks_and_random_masks(self):
        fixture, _ = vectors()
        masks = fixture["masks"] + [np.random.default_rng(i).integers(0, 12, (20, 30), dtype=np.uint32) for i in range(10)]
        for mask in masks:
            original = np.asarray(mask, dtype=np.uint32)
            np.testing.assert_array_equal(decode_mask(encode_mask(original)), original)

    def test_invalid_or_oversized_geometry_is_rejected(self):
        for mask in (np.array([[-1]]), np.array([[1.5]]), np.zeros((0, 2), dtype=int), np.array([2])):
            with self.assertRaises(ValueError):
                encode_mask(mask)
        geometry = encode_mask(np.array([[1, 2], [0, 1]], dtype=np.uint32))
        for change in ({"width": 0}, {"run_count": 999}, {"offsets": [0, 1, 1]}, {"bounds": []}, {"data": "AAAA"}):
            with self.subTest(change=change), self.assertRaises((ValueError, zlib.error)):
                decode_mask({**geometry, **change})
        with self.assertRaisesRegex(ValueError, "limits"):
            decode_mask(geometry, max_pixels=1)


if __name__ == "__main__":
    unittest.main()
