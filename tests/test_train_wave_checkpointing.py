# SPDX-License-Identifier: Apache-2.0
"""CPU-only regression: checkpoint cadence is configurable and resumable.

Guards szl-holdings/szl-forge#871: save_steps was a literal 200 while the
r30b lane runs max_steps=250, so an interrupted rung persisted nothing.
"""
from __future__ import annotations

import ast
import importlib.util
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]


def load(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


TRAIN = load("szl_train_ckpt", "training/train_wave.py")
MANIFESTS = load("szl_ckpt_manifest", "training/checkpoint_manifest.py")
IDENTITY = {"job_id": "job", "recipe_sha256": "a" * 64}
STATE_FILES = ("optimizer.pt", "scheduler.pt", "rng_state.pth")


def select(out, flag, **over):
    return TRAIN._select_resume_checkpoint(out, flag, **{**IDENTITY, **over})


def decision(**over):
    doc = {
        "student_id": "ExampleOrg/student",
        "student_revision": "b" * 40,
        "dataset_id": "ExampleOrg/data",
        "dataset_revision": "c" * 40,
        "corpus_sha256": "d" * 64,
        "holdout_sha256": "e" * 64,
        "config": {"lr": 0.0002, "resume_from_checkpoint": False},
    }
    doc.update(over)
    return doc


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

    def test_one_retained_checkpoint_is_refused(self):
        with self.assertRaises(SystemExit):
            TRAIN._effective_training_values({"out": "/tmp/x", "save_total_limit": 1})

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

    def make(self, name, *, state=None, weights="adapter_model.safetensors", files=STATE_FILES):
        path = self.out / name
        path.mkdir()
        if state is None:
            digits = name.rpartition("-")[2]
            state = json.dumps({"global_step": int(digits) if digits.isdigit() else 0})
        if state:
            (path / "trainer_state.json").write_text(state, encoding="utf-8")
        if weights is not None:
            (path / weights).write_bytes(b"0")
        for extra in files:
            (path / extra).write_bytes(b"0")
        return path

    def commit(self, path, step, **over):
        return MANIFESTS.commit_manifest(path, {"step": step, **IDENTITY, **over})

    def forge(self, path, **over):
        """Commit a manifest without commit-time checks, as an older writer would."""
        with mock.patch.object(MANIFESTS, "state_problem", return_value=None):
            return self.commit(path, **over)

    def reason(self, **over):
        return MANIFESTS.select_verified_resume(self.out, **{**IDENTITY, **over})[1]

    def test_disabled_resume_does_not_scan(self):
        self.make("checkpoint-10")
        self.assertIsNone(select(self.out, False))

    def test_highest_step_wins_numerically(self):
        self.make("checkpoint-9")
        expected = self.make("checkpoint-10")
        MANIFESTS.commit_manifest(expected, {"step": 10, "job_id": "job", "recipe_sha256": "a" * 64})
        self.assertEqual(select(self.out, True), expected)

    def test_non_numeric_names_are_ignored(self):
        self.make("checkpoint-tmp")
        (self.out / "checkpoint-400-incomplete").mkdir()
        (self.out / "checkpoint-").mkdir()
        expected = self.make("checkpoint-25")
        MANIFESTS.commit_manifest(expected, {"step": 25, "job_id": "job", "recipe_sha256": "a" * 64})
        self.assertEqual(select(self.out, True), expected)

    def test_partial_newest_falls_back_to_older_complete(self):
        expected = self.make("checkpoint-100")
        self.make("checkpoint-200", state="")
        MANIFESTS.commit_manifest(expected, {"step": 100, "job_id": "job", "recipe_sha256": "a" * 64})
        self.assertEqual(select(self.out, True), expected)

    def test_missing_weights_and_bad_state_are_unusable(self):
        expected = self.make("checkpoint-50")
        self.make("checkpoint-500", weights=None)
        self.make("checkpoint-600", state="{not json")
        MANIFESTS.commit_manifest(expected, {"step": 50, "job_id": "job", "recipe_sha256": "a" * 64})
        self.assertEqual(select(self.out, True), expected)

    def test_strict_resume_without_checkpoint_fails_closed(self):
        with self.assertRaises(SystemExit):
            select(self.out, True)

    def test_strict_resume_reports_unusable_candidates(self):
        self.make("checkpoint-200", state="")
        with self.assertRaises(SystemExit):
            select(self.out, True)

    def test_best_effort_resume_without_checkpoint_starts_fresh(self):
        self.assertIsNone(select(self.out, "best-effort"))

    def test_best_effort_resume_still_uses_usable_checkpoint(self):
        expected = self.make("checkpoint-200")
        MANIFESTS.commit_manifest(expected, {"step": 200, "job_id": "job", "recipe_sha256": "a" * 64})
        self.assertEqual(
            select(self.out, "best-effort"), expected
        )

    def test_unverified_directory_name_is_not_resumed(self):
        self.make("checkpoint-300")
        with self.assertRaises(SystemExit):
            select(self.out, True)

    def test_altered_checkpoint_bytes_are_rejected(self):
        expected = self.make("checkpoint-40")
        MANIFESTS.commit_manifest(expected, {"step": 40, "job_id": "job", "recipe_sha256": "a" * 64})
        (expected / "adapter_model.safetensors").write_bytes(b"tampered")
        with self.assertRaises(SystemExit):
            select(self.out, True)

    def test_another_job_or_recipe_is_not_resumed(self):
        self.commit(self.make("checkpoint-10"), 10)
        self.assertEqual(self.reason(), "VERIFIED")
        self.assertEqual(self.reason(recipe_sha256="f" * 64), "CHECKPOINT_RECIPE_MISMATCH")
        self.assertEqual(self.reason(job_id="other"), "CHECKPOINT_JOB_MISMATCH")
        for flag in (True, "best-effort"):
            with self.assertRaises(SystemExit):
                select(self.out, flag, recipe_sha256="f" * 64)

    def test_checkpoint_without_full_training_state_is_not_resumed(self):
        cases = {
            "optimizer.pt": "CHECKPOINT_STATE_MISSING",
            "scheduler.pt": "CHECKPOINT_STATE_MISSING",
            "rng_state.pth": "CHECKPOINT_RNG_STATE_MISSING",
        }
        for step, (missing, code) in enumerate(cases.items(), start=1):
            with self.subTest(missing=missing):
                path = self.make(
                    f"checkpoint-{step}", files=[f for f in STATE_FILES if f != missing]
                )
                with self.assertRaisesRegex(ValueError, code):
                    self.commit(path, step)
                self.forge(path, step=step)
                self.assertEqual(self.reason(), code)
        path = self.make("checkpoint-9", weights=None)
        self.forge(path, step=9)
        self.assertEqual(self.reason(), "CHECKPOINT_WEIGHTS_MISSING")

    def test_step_identities_must_agree(self):
        path = self.make("checkpoint-10", state='{"global_step": 9999}')
        self.forge(path, step=10)
        self.assertEqual(self.reason(), "CHECKPOINT_STEP_MISMATCH")
        path = self.make("checkpoint-20")
        for step in (-5, 0, True, 21, "20"):
            with self.subTest(step=step):
                self.forge(path, step=step)
                self.assertEqual(self.reason(), "CHECKPOINT_STEP_MISMATCH")
        path = self.make("weights-30")
        self.forge(path, step=30)
        self.assertEqual(self.reason(), "CHECKPOINT_NAME_INVALID")

    def test_nested_file_named_like_the_manifest_is_recorded(self):
        path = self.make("checkpoint-10")
        self.commit(path, 10)
        (path / "sub").mkdir()
        (path / "sub" / MANIFESTS.MANIFEST).write_text("unrecorded")
        self.assertEqual(self.reason(), "CHECKPOINT_FILE_SET_MISMATCH")

    def test_duplicate_pointer_keys_are_rejected(self):
        self.commit(self.make("checkpoint-10"), 10)
        pointer = self.out / MANIFESTS.POINTER
        pointer.write_text(pointer.read_text().replace("{", '{"checkpoint": "x",', 1))
        self.assertEqual(self.reason(), "CHECKPOINT_POINTER_UNREADABLE")

    @staticmethod
    def identity(doc, **precision):
        effective = TRAIN._hyperparameters({"out": "o", **doc["config"]})
        return MANIFESTS.resume_identity(doc, {**effective, "bf16": True, "fp16": False, **precision})

    def test_identity_covers_model_data_recipe_and_precision(self):
        base = self.identity(decision())
        changed = [decision(config={"lr": 0.9}), decision(config={"lr": 0.0002, "unknown_key": 1})]
        changed += [decision(**{key: "changed"}) for key in MANIFESTS.IDENTITY_KEYS]
        digests = {self.identity(doc) for doc in changed}
        digests.add(self.identity(decision(), bf16=False, fp16=True))
        self.assertNotIn(base, digests)
        self.assertEqual(len(digests), len(changed) + 1)

    def test_identity_ignores_edits_that_do_not_change_training(self):
        base = self.identity(decision())
        for edit in (
            {"resume_from_checkpoint": True}, {"notes": "edited"}, {"log_repo_id": "E/logs"},
            {"target_repo": "E/t"}, {"save_steps": 25}, {"save_total_limit": 2},
            {"epochs": 3}, {"seed": 3407}, {"out": "elsewhere"},
        ):
            with self.subTest(edit=edit):
                self.assertEqual(self.identity(decision(config={"lr": 0.0002, **edit})), base)

    def test_rng_state_of_another_process_is_not_enough(self):
        path = self.make("checkpoint-1", files=["optimizer.pt", "scheduler.pt", "rng_state_1.pth"])
        self.forge(path, step=1)
        self.assertEqual(self.reason(), "CHECKPOINT_RNG_STATE_MISSING")

    def prepare(self, doc, flag, fp16=False):
        trainer = types.SimpleNamespace(callbacks=[], args=types.SimpleNamespace(bf16=not fp16, fp16=fp16))
        trainer.add_callback = trainer.callbacks.append
        stub = types.ModuleType("transformers")
        stub.TrainerCallback = object
        with mock.patch.dict(sys.modules, {"transformers": stub}):
            selected = TRAIN._prepare_resume(
                trainer, doc, {"out": self.out, "resume_from_checkpoint": flag}
            )
        return selected, trainer.callbacks[0]

    def save(self, callback, step, fp16=False, **made):
        path = self.make(f"checkpoint-{step}", **made)
        callback.on_save(
            types.SimpleNamespace(output_dir=str(self.out), fp16=fp16),
            types.SimpleNamespace(global_step=step),
            None,
        )
        return path

    def test_saved_run_resumes_itself_records_parents_and_refuses_another_model(self):
        selected, callback = self.prepare(decision(), False)
        self.assertIsNone(selected)
        first, second = self.save(callback, 1), self.save(callback, 2)
        selected, callback = self.prepare(decision(), True)
        self.assertEqual(selected, second)
        third = self.save(callback, 3)

        parents = [
            json.loads((path / MANIFESTS.MANIFEST).read_text())["parent_checkpoint_sha256"]
            for path in (first, second, third)
        ]
        self.assertEqual(
            parents,
            [None] + [MANIFESTS._sha256(p / MANIFESTS.MANIFEST) for p in (first, second)],
        )
        with self.assertRaises(SystemExit):
            self.prepare(decision(student_id="ExampleOrg/other"), True)

    def test_precision_change_and_missing_scaler_are_refused(self):
        _, callback = self.prepare(decision(), False)
        self.save(callback, 1)
        with self.assertRaises(SystemExit):
            self.prepare(decision(), True, fp16=True)
        _, callback = self.prepare(decision(), False, fp16=True)
        with self.assertRaisesRegex(ValueError, "CHECKPOINT_SCALER_MISSING"):
            self.save(callback, 2, fp16=True)
        scaled = self.save(callback, 3, fp16=True, files=[*STATE_FILES, "scaler.pt"])
        self.assertEqual(self.prepare(decision(), True, fp16=True)[0], scaled)

    def test_every_sft_lane_prepares_resume_and_passes_it_to_train(self):
        for lane in ("train_wave", "qwen35_wave", "nemotron_wave"):
            with self.subTest(lane=lane):
                source = (ROOT / f"training/{lane}.py").read_text()
                self.assertRegex(source, r"resume_checkpoint = _?prepare_resume\(trainer, decision, args\)")
                self.assertNotIn("trainer.train()", source)
                self.assertNotIn("save_total_limit=3", source)
                self.assertIn('"resumed_from"', source)

    def test_receipt_records_resume_decision(self):
        source = (ROOT / "training/train_wave.py").read_text()
        self.assertIn('"resumed_from"', source)
        self.assertIn('"resume_from_checkpoint": args["resume_from_checkpoint"]', source)


if __name__ == "__main__":
    unittest.main()
