# SPDX-License-Identifier: Apache-2.0
"""CPU-only regression: a bounded frontier rung must retain its optimizer budget."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CONTRACT = load("szl_contract_steps", "training/launch_contract.py")
TRAIN = load("szl_train_steps", "training/train_wave.py")
QWEN = load("szl_qwen35_steps", "training/qwen35_wave.py")


def row(label):
    return {"messages": [
        {"role": "user", "content": label},
        {"role": "assistant", "content": "ack " + label},
    ]}


def materialize(root: Path, **extra):
    root.mkdir(parents=True, exist_ok=True)
    train = root / "train.jsonl"
    hold = root / "holdout.jsonl"
    train.write_text("".join(json.dumps(row("train-" + str(i))) + "\n" for i in range(32)))
    hold.write_text(json.dumps(row("heldout")) + "\n")
    data_sha = hashlib.sha256(train.read_bytes()).hexdigest()
    hold_sha = hashlib.sha256(hold.read_bytes()).hexdigest()
    admission = root / "admission.json"
    admission.write_text(json.dumps({
        "schema": "szl.forge.training-admission/v1",
        "dataset_id": "ExampleOrg/data",
        "revision": "c" * 40,
        "split": "train",
        "license": "operator-supplied-license",
        "rights": "ADMITTED_FOR_TRAINING",
        "commercial_use": "ADMITTED",
        "basis": "OPERATOR_ADMISSION_RECEIPT",
        "corpus_sha256": data_sha,
        "holdout_sha256": hold_sha,
    }))
    config = {
        "schema": "szl.forge.wave-config/v1",
        "kind": "sft",
        "student": {"id": "ExampleOrg/student", "revision": "a" * 40},
        "dataset": {"id": "ExampleOrg/data", "revision": "c" * 40, "split": "train"},
        "train_jsonl": str(train),
        "holdout_jsonl": str(hold),
        "admission": str(admission),
        "method": "qlora",
        "target_repo": "ExampleOrg/target",
        "local_only": True,
        "out": str(root / "checkpoint"),
    }
    config.update(extra)
    path = root / "wave.json"
    path.write_text(json.dumps(config))
    return path


class TestBoundedStepBudget(unittest.TestCase):
    def test_250_steps_reaches_qwen35_sft_config(self):
        with tempfile.TemporaryDirectory() as folder:
            path = materialize(Path(folder), max_steps=250, lr=5e-6)
            decision = CONTRACT.evaluate_path(path, expected_kind="sft")
            self.assertTrue(decision["ok"], decision["codes"])
            values = TRAIN._hyperparameters(decision["config"])
            self.assertEqual(values["max_steps"], 250)
            self.assertEqual(values["lr"], 5e-6)
            generated = QWEN.qwen35_sft_config(
                lambda **kw: kw, values, str(Path(folder) / "checkpoint"),
                {"bf16": False, "fp16": False},
            )
            self.assertEqual(generated["max_steps"], 250)
            self.assertEqual(generated["learning_rate"], 5e-6)

    def test_invalid_steps_rejected_before_model_or_token(self):
        for candidate in (0, -1, 1.5, True, False, "250", None):
            with self.subTest(candidate=candidate):
                with tempfile.TemporaryDirectory() as folder:
                    path = materialize(Path(folder), max_steps=candidate)
                    decision = CONTRACT.evaluate_path(path, expected_kind="sft")
                    self.assertFalse(decision["ok"])
                    self.assertIn("LAUNCH_CONFIG_INVALID", decision["codes"])
                    self.assertIn(
                        "max_steps must be a positive integer when supplied",
                        decision["errors"],
                    )

    def test_old_epoch_only_config_retains_default(self):
        with tempfile.TemporaryDirectory() as folder:
            path = materialize(Path(folder))
            decision = CONTRACT.evaluate_path(path, expected_kind="sft")
            self.assertTrue(decision["ok"], decision["codes"])
            self.assertEqual(
                TRAIN._hyperparameters(decision["config"])["max_steps"], -1
            )


if __name__ == "__main__":
    unittest.main()

