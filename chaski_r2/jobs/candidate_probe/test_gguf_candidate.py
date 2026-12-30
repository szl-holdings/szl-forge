#!/usr/bin/env python3
"""Synthetic converter-launcher rejection tests; no model or converter is run."""
import argparse
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import gguf_candidate as launcher


class ConverterContractTests(unittest.TestCase):
    def test_reject_duplicate_or_nonfinite_json(self):
        for body in (b'{"a":1,"a":2}', b'{"a":NaN}'):
            with self.subTest(body=body), self.assertRaises(ValueError):
                launcher.load_json(body)

    def test_reject_invalid_pin_names_and_hashes(self):
        self.assertEqual(launcher.pin_map({"a.txt": "a" * 64}, "test"), {"a.txt": "a" * 64})
        for pins in ({}, {"../escape": "a" * 64}, {"/absolute": "a" * 64},
                     {"a": "X" * 64}, {"a": "a" * 63}):
            with self.subTest(pins=pins), self.assertRaises(ValueError):
                launcher.pin_map(pins, "test")

    def test_disjoint_rejects_overlapping_roots(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(ValueError):
                launcher.disjoint([root, root / "child"])

    def test_inventory_rejects_symlink_and_hardlink(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            original = root / "source"
            original.write_bytes(b"data")
            self.assertEqual(set(launcher.inventory(root)), {"source"})
            link = root / "link"
            link.symlink_to(original)
            with self.assertRaises(OSError):
                launcher.inventory(root)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            original = root / "source"
            original.write_bytes(b"data")
            os.link(original, root / "hardlink")
            with self.assertRaises(ValueError):
                launcher.inventory(root)

    def test_hardlinked_merge_receipt_requires_verified_copy(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pending = root / "receipt.pending"
            original = root / "receipt.json"
            staged = root / "staged-receipt.json"
            pending.write_bytes(b'{"diagnostic_only":true}')
            os.link(pending, original)
            with self.assertRaises(ValueError):
                launcher.digest(original)
            with staged.open("xb") as target:
                target.write(original.read_bytes())
            self.assertEqual(launcher.digest(staged), __import__("hashlib").sha256(original.read_bytes()).hexdigest())

    def test_fifo_is_rejected_without_waiting_for_writer(self):
        with tempfile.TemporaryDirectory() as tmp:
            fifo = Path(tmp) / "input"
            os.mkfifo(fifo)
            with self.assertRaises(ValueError):
                launcher.digest(fifo)

    def test_synthetic_success_records_outputs_without_claiming_readiness(self):
        import hashlib
        import json
        import platform
        import subprocess
        import sys

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model, source, output = (root / name for name in ("model", "llama", "output"))
            for directory in (model, source, output):
                directory.mkdir(mode=0o700)
            (model / "config.json").write_text(json.dumps({
                "architectures": ["Qwen3_5ForConditionalGeneration"], "vision_config": {}}))
            for name in ("tokenizer.json", "tokenizer_config.json", "preprocessor_config.json"):
                (model / name).write_text("{}")
            (model / "model.safetensors").write_bytes(b"synthetic")
            (source / "convert_hf_to_gguf.py").write_text("# synthetic")
            model_hashes = launcher.inventory(model)
            merge = {"schema": "szl.candidate-cpu-merge-diagnostic/v1",
                "status": "CANDIDATE_CPU_MERGE_DIAGNOSTIC_PASS", "signature_status": "UNSIGNED",
                "base_repo_declared": launcher.BASE, "base_revision_declared": launcher.BASE_REV,
                "adapter_repo": launcher.ADAPTER, "adapter_revision": launcher.ADAPTER_REV,
                "output_sha256": {"model/config.json": model_hashes["config.json"],
                                  "model/model.safetensors": model_hashes["model.safetensors"]}}
            merge_path = root / "merge.json"
            merge_path.write_text(json.dumps(merge))
            manifest = {"schema": "szl.r2-gguf-candidate-manifest/v1",
                "base": {"repo": launcher.BASE, "revision": launcher.BASE_REV},
                "adapter": {"repo": launcher.ADAPTER, "revision": launcher.ADAPTER_REV},
                "llama_cpp_revision_declared": launcher.LLAMA_REV,
                "merge_receipt_sha256": launcher.digest(merge_path),
                "model_files_sha256": model_hashes,
                "llama_files_sha256": launcher.inventory(source),
                "python_version": platform.python_version(),
                "python_executable_sha256": launcher.digest(Path(os.path.realpath(sys.executable))),
                "distributions": {},
                "expected_outputs_sha256": {"text.gguf": None, "mmproj.gguf": None}}
            manifest_path = root / "manifest.json"
            manifest_path.write_text(json.dumps(manifest))
            args = argparse.Namespace(model_dir=str(model), llama_dir=str(source),
                output_dir=str(output), manifest=str(manifest_path),
                manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                merge_receipt=str(merge_path), timeout_seconds=5)

            def fake_run(command, **_kwargs):
                Path(command[command.index("--outfile") + 1]).write_bytes(b"synthetic")
                return subprocess.CompletedProcess(command, 0)

            with patch.object(launcher.importlib.metadata, "distributions", return_value=[]):
                with patch.object(launcher.subprocess, "run", side_effect=fake_run) as run:
                    self.assertEqual(launcher.run(args), 0)
                    self.assertEqual(run.call_count, 2)
            receipt = json.loads((output / "diagnostic-receipt.json").read_bytes())
            self.assertEqual(receipt["status"], "CANDIDATE_CONVERSION_HASHES_RECORDED")
            self.assertFalse(receipt["production_ready"])
            self.assertFalse(receipt["publication_eligible"])
            self.assertEqual(set(receipt["actual_outputs_sha256"]), {"text.gguf", "mmproj.gguf"})

    def test_bad_manifest_never_invokes_converter(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("model", "llama", "output"):
                (root / name).mkdir(mode=0o700)
            manifest = root / "manifest.json"
            receipt = root / "receipt.json"
            manifest.write_bytes(b"{}")
            receipt.write_bytes(b"{}")
            args = argparse.Namespace(model_dir=str(root / "model"),
                llama_dir=str(root / "llama"), output_dir=str(root / "output"),
                manifest=str(manifest), manifest_sha256="0" * 64,
                merge_receipt=str(receipt), timeout_seconds=5)
            with patch.object(launcher.subprocess, "run") as run:
                with self.assertRaisesRegex(ValueError, "manifest SHA-256 mismatch"):
                    launcher.run(args)
                run.assert_not_called()
            self.assertEqual(list((root / "output").iterdir()), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
