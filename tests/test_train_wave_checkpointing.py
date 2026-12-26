# SPDX-License-Identifier: Apache-2.0
"""CPU-only regression: checkpoint cadence is configurable and resumable.

Guards szl-holdings/szl-forge#871: save_steps was a literal 200 while the
r30b lane runs max_steps=250, so an interrupted rung persisted nothing.
"""
from __future__ import annotations

import ast
import importlib.util
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


TRAIN = load("szl_train_ckpt", "training/train_wave.py")
MANIFESTS = load("szl_ckpt_manifest", "training/checkpoint_manifest.py")



class TestCheckpointCadence(unittest.TestCase):
    def test_defaults_preserve_previous_behavior(self):
        values = TRAIN._effective_training_values({"out": "/tmp/x"})
        self.assertEqual(values["save_steps"], 200)
        self.assertEqual(values["save_total_limit"], 3)
        self.assertEqual(values["save_strategy"], "steps")
        self.assertFalse(values["resume_from_checkpoint"])

    def test_save_steps_is_taken_from_config(self):
        values = TRAIN._effective_training_values(
            {"out": "/tmp/x", "save_steps": 25, "save_total_limit": 2}
        )
        self.assertEqual(values["save_steps"], 25)
        self.assertEqual(values["save_total_limit"], 2)

    def test_resume_flag_is_accepted(self):
        values = TRAIN._effective_training_values(
            {"out": "/tmp/x", "resume_from_checkpoint": True}
        )
        self.assertTrue(values["resume_from_checkpoint"])

    def test_invalid_cadence_rejected(self):
        for candidate in (0, -1, 1.5, True, "25", None):
            with self.subTest(candidate=candidate), self.assertRaises(SystemExit):
                TRAIN._effective_training_values(
                    {"out": "/tmp/x", "save_steps": candidate}
                )

    def test_invalid_resume_flag_rejected(self):
        for candidate in ("yes", 1, 0, None, "strict"):
            with self.subTest(candidate=candidate), self.assertRaises(SystemExit):
                TRAIN._effective_training_values(
                    {"out": "/tmp/x", "resume_from_checkpoint": candidate}
                )

    def test_best_effort_resume_is_accepted(self):
        values = TRAIN._effective_training_values(
            {"out": "/tmp/x", "resume_from_checkpoint": "best-effort"}
        )
        self.assertEqual(values["resume_from_checkpoint"], "best-effort")

    def test_sftconfig_reads_cadence_from_args_not_literals(self):
        source = ast.parse((ROOT / "training/train_wave.py").read_text())
        calls = [
            node
            for node in ast.walk(source)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "SFTConfig"
        ]
        self.assertEqual(len(calls), 1)
        keywords = {
            keyword.arg: keyword.value
            for keyword in calls[0].keywords
            if keyword.arg is not None
        }
        for field in ("save_steps", "save_total_limit", "save_strategy"):
            with self.subTest(field=field):
                self.assertIn(field, keywords)
                self.assertEqual(
                    ast.dump(keywords[field]),
                    ast.dump(ast.parse(f'args["{field}"]', mode="eval").body),
                )

    def test_train_accepts_resume_from_checkpoint(self):
        source = ast.parse((ROOT / "training/train_wave.py").read_text())
        calls = [
            node
            for node in ast.walk(source)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "train"
        ]
        self.assertTrue(calls)
        self.assertTrue(
            any(
                keyword.arg == "resume_from_checkpoint"
                for call in calls
                for keyword in call.keywords
            )
        )


class TestResumeSelection(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.out = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def make(self, name, *, state="{}", weights="adapter_model.safetensors"):
        path = self.out / name
        path.mkdir()
        if state is not None:
            (path / "trainer_state.json").write_text(state, encoding="utf-8")
        if weights is not None:
            (path / weights).write_bytes(b"0")
        return path

    def test_disabled_resume_does_not_scan(self):
        self.make("checkpoint-10")
        self.assertIsNone(TRAIN._select_resume_checkpoint(self.out, False))

    def test_highest_step_wins_numerically(self):
        self.make("checkpoint-9")
        expected = self.make("checkpoint-10")
        MANIFESTS.commit_manifest(expected, {"step": 10, "job_id": "job", "recipe_sha256": "a" * 64})
        self.assertEqual(TRAIN._select_resume_checkpoint(self.out, True), expected)

    def test_non_numeric_names_are_ignored(self):
        self.make("checkpoint-tmp")
        (self.out / "checkpoint-400-incomplete").mkdir()
        (self.out / "checkpoint-").mkdir()
        expected = self.make("checkpoint-25")
        MANIFESTS.commit_manifest(expected, {"step": 25, "job_id": "job", "recipe_sha256": "a" * 64})
        self.assertEqual(TRAIN._select_resume_checkpoint(self.out, True), expected)

    def test_partial_newest_falls_back_to_older_complete(self):
        expected = self.make("checkpoint-100")
        self.make("checkpoint-200", state=None)
        MANIFESTS.commit_manifest(expected, {"step": 100, "job_id": "job", "recipe_sha256": "a" * 64})
        self.assertEqual(TRAIN._select_resume_checkpoint(self.out, True), expected)

    def test_missing_weights_and_bad_state_are_unusable(self):
        expected = self.make("checkpoint-50")
        self.make("checkpoint-500", weights=None)
        self.make("checkpoint-600", state="{not json")
        MANIFESTS.commit_manifest(expected, {"step": 50, "job_id": "job", "recipe_sha256": "a" * 64})
        self.assertEqual(TRAIN._select_resume_checkpoint(self.out, True), expected)

    def test_strict_resume_without_checkpoint_fails_closed(self):
        with self.assertRaises(SystemExit):
            TRAIN._select_resume_checkpoint(self.out, True)

    def test_strict_resume_reports_unusable_candidates(self):
        self.make("checkpoint-200", state=None)
        with self.assertRaises(SystemExit):
            TRAIN._select_resume_checkpoint(self.out, True)

    def test_best_effort_resume_without_checkpoint_starts_fresh(self):
        self.assertIsNone(TRAIN._select_resume_checkpoint(self.out, "best-effort"))

    def test_best_effort_resume_still_uses_usable_checkpoint(self):
        expected = self.make("checkpoint-200")
        MANIFESTS.commit_manifest(expected, {"step": 200, "job_id": "job", "recipe_sha256": "a" * 64})
        self.assertEqual(
            TRAIN._select_resume_checkpoint(self.out, "best-effort"), expected
        )

    def test_unverified_directory_name_is_not_resumed(self):
        self.make("checkpoint-300")
        with self.assertRaises(SystemExit):
            TRAIN._select_resume_checkpoint(self.out, True)

    def test_altered_checkpoint_bytes_are_rejected(self):
        expected = self.make("checkpoint-40")
        MANIFESTS.commit_manifest(expected, {"step": 40, "job_id": "job", "recipe_sha256": "a" * 64})
        (expected / "adapter_model.safetensors").write_bytes(b"tampered")
        with self.assertRaises(SystemExit):
            TRAIN._select_resume_checkpoint(self.out, True)

    def test_receipt_records_resume_decision(self):
        source = (ROOT / "training/train_wave.py").read_text()
        self.assertIn('"resumed_from"', source)
        self.assertIn('"resume_from_checkpoint": args["resume_from_checkpoint"]', source)


if __name__ == "__main__":
    unittest.main()
