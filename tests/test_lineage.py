"""Fail-closed tests for the szl forge lineage registry (evaluation-only)."""
import json
import os
import tempfile
import unittest

from lineage import SCHEMA, LineageError, load_registry, register_entry
from lineage.registry import validate_entry

SEED = os.path.join(os.path.dirname(__file__), "..", "lineage", "seed_rungs.json")


def base_entry(**overrides):
    entry = {
        "rung": "rX",
        "parent": None,
        "kind": "ladder_run",
        "recipe_sha256": None,
        "dataset_sha256": None,
        "trainer_sha256": None,
        "eval_receipt": None,
        "scores": None,
        "verdict": "INCOMPLETE",
        "trained_utc": None,
        "source": "test source",
    }
    entry.update(overrides)
    return entry


class LineageRegistryTests(unittest.TestCase):
    def test_schema_string(self):
        self.assertEqual(SCHEMA, "szl.forge.lineage/v1")

    def test_seed_loads_clean(self):
        registry = load_registry(SEED)
        self.assertEqual(len(registry), 11)

    def test_valid_entry_passes(self):
        validate_entry(base_entry())

    def test_unknown_field_rejected(self):
        with self.assertRaises(LineageError) as ctx:
            validate_entry(base_entry(extra_field=1))
        self.assertEqual(ctx.exception.reason, "UNKNOWN_FIELD")

    def test_missing_field_rejected(self):
        entry = base_entry()
        del entry["source"]
        with self.assertRaises(LineageError) as ctx:
            validate_entry(entry)
        self.assertEqual(ctx.exception.reason, "UNKNOWN_FIELD")

    def test_bad_kind_rejected(self):
        with self.assertRaises(LineageError) as ctx:
            validate_entry(base_entry(kind="mutation"))
        self.assertEqual(ctx.exception.reason, "BAD_KIND")

    def test_bad_sha_rejected(self):
        with self.assertRaises(LineageError) as ctx:
            validate_entry(base_entry(trainer_sha256="XYZ"))
        self.assertEqual(ctx.exception.reason, "BAD_SHA")

    def test_bad_verdict_rejected(self):
        with self.assertRaises(LineageError) as ctx:
            validate_entry(base_entry(verdict="YELLOW"))
        self.assertEqual(ctx.exception.reason, "BAD_VERDICT")

    def test_bad_utc_rejected(self):
        with self.assertRaises(LineageError) as ctx:
            validate_entry(base_entry(trained_utc="not-a-date"))
        self.assertEqual(ctx.exception.reason, "BAD_UTC")

    def test_pending_with_scores_rejected(self):
        with self.assertRaises(LineageError) as ctx:
            validate_entry(
                base_entry(verdict="PENDING", scores={"overall": 0.9},
                           eval_receipt={"wave_logs_path": "mesh/x", "sha256": "0" * 64})
            )
        self.assertEqual(ctx.exception.reason, "PENDING_WITH_SCORES")

    def test_scores_without_receipt_rejected(self):
        with self.assertRaises(LineageError) as ctx:
            validate_entry(base_entry(scores={"overall": 0.9}))
        self.assertEqual(ctx.exception.reason, "SCORES_WITHOUT_RECEIPT")

    def test_green_without_scores_rejected(self):
        with self.assertRaises(LineageError) as ctx:
            validate_entry(base_entry(verdict="GREEN"))
        self.assertEqual(ctx.exception.reason, "GREEN_WITHOUT_SCORES")

    def test_bad_receipt_rejected(self):
        with self.assertRaises(LineageError) as ctx:
            validate_entry(base_entry(eval_receipt={"wave_logs_path": "mesh/x", "sha256": "short"}))
        self.assertEqual(ctx.exception.reason, "BAD_RECEIPT")

    def test_scores_out_of_range_rejected(self):
        with self.assertRaises(LineageError) as ctx:
            validate_entry(
                base_entry(scores={"overall": 1.5},
                           eval_receipt={"wave_logs_path": "mesh/x", "sha256": "0" * 64})
            )
        self.assertEqual(ctx.exception.reason, "BAD_SCORES")

    def test_orphan_parent_rejected(self):
        registry = load_registry(SEED)
        with self.assertRaises(LineageError) as ctx:
            register_entry(registry, base_entry(rung="rNew", parent="missing-rung"))
        self.assertEqual(ctx.exception.reason, "ORPHAN_PARENT")

    def test_incumbent_parent_rejected(self):
        registry = load_registry(SEED)
        with self.assertRaises(LineageError) as ctx:
            register_entry(registry, base_entry(rung="rInc", kind="incumbent", parent="r33"))
        self.assertEqual(ctx.exception.reason, "INCUMBENT_PARENT")

    def test_register_entry_happy_path(self):
        registry = load_registry(SEED)
        register_entry(registry, base_entry(rung="rNew", parent="r33"))
        self.assertEqual(len(registry), 12)

    def test_duplicate_rung_rejected(self):
        registry = load_registry(SEED)
        with self.assertRaises(LineageError) as ctx:
            register_entry(registry, base_entry(rung="r33", parent="r33"))
        self.assertEqual(ctx.exception.reason, "DUP_RUNG")

    def test_r41prov_is_pending_with_trainer_sha_and_no_scores(self):
        entry = next(e for e in load_registry(SEED) if e["rung"] == "r41prov")
        self.assertEqual(entry["verdict"], "PENDING")
        self.assertIsNone(entry["scores"])
        self.assertIsNone(entry["eval_receipt"])
        self.assertEqual(
            entry["trainer_sha256"],
            "7da10e764e4751d708dcb55801efc14b3eb9770af8d1c18e268bfafbc83dd41b",
        )
        self.assertEqual(entry["parent"], "r40sd")

    def test_every_seed_entry_has_source(self):
        for entry in load_registry(SEED):
            self.assertTrue(entry["source"])

    def test_schema_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "bad.json")
            with open(path, "w", encoding="utf-8") as handle:
                json.dump({"schema": "other/v9", "entries": []}, handle)
            with self.assertRaises(LineageError) as ctx:
                load_registry(path)
            self.assertEqual(ctx.exception.reason, "SCHEMA_MISMATCH")


if __name__ == "__main__":
    unittest.main()