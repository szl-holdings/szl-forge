# SPDX-License-Identifier: Apache-2.0
"""CPU-only regression: checkpoint cadence is configurable and resumable.

Guards szl-holdings/szl-forge#871: save_steps was a literal 200 while the
r30b lane runs max_steps=250, so an interrupted rung persisted nothing.
"""
from __future__ import annotations

import ast
import importlib.util
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


TRAIN = load("szl_train_ckpt", "training/train_wave.py")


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
            with self.subTest(candidate=candidate):
                with self.assertRaises(SystemExit):
                    TRAIN._effective_training_values(
                        {"out": "/tmp/x", "save_steps": candidate}
                    )

    def test_invalid_resume_flag_rejected(self):
        with self.assertRaises(SystemExit):
            TRAIN._effective_training_values(
                {"out": "/tmp/x", "resume_from_checkpoint": "yes"}
            )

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


if __name__ == "__main__":
    unittest.main()
