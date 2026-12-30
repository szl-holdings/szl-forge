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

    def test_fifo_is_rejected_without_waiting_for_writer(self):
        with tempfile.TemporaryDirectory() as tmp:
            fifo = Path(tmp) / "input"
            os.mkfifo(fifo)
            with self.assertRaises(ValueError):
                launcher.digest(fifo)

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
