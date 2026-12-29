"""CPU diagnostic rejection checks; no model libraries are loaded."""
import argparse
import hashlib
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cpu_attachment_probe as probe


class ProbeRejectionTests(unittest.TestCase):
    def test_only_default_adapter_is_admitted(self):
        probe.require_single_adapter({"adapter_activation": {"available_adapters": ["default"]}})
        for available in ([], ["other"], ["default", "other"]):
            with self.subTest(available=available), self.assertRaises(probe.Reject):
                probe.require_single_adapter({"adapter_activation": {"available_adapters": available}})

    def test_wrong_python_fails_before_files_or_model(self):
        with self.assertRaises(probe.Reject):
            probe.run(argparse.Namespace(python_version="0.0.0"))

    def test_symlink_and_nonregular_inputs_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            (path / "file").write_bytes(b"data")
            (path / "link").symlink_to(path / "file")
            with self.assertRaises(OSError):
                probe.open_nofollow(str(path / "link"))
            fifo = path / "fifo"
            os.mkfifo(fifo)
            with self.assertRaises(probe.Reject):
                probe.open_nofollow(str(fifo))

    def test_mutation_and_replacement_fail(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "input"
            path.write_bytes(b"one")
            with self.assertRaises(probe.Reject):
                with probe.checked_file(str(path)):
                    path.write_bytes(b"two")
            other = Path(root) / "other"
            other.write_bytes(b"two")
            with self.assertRaises(probe.Reject):
                with probe.checked_file(str(path)):
                    os.replace(other, path)

    def test_directory_allowlist_and_hash(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            item = path / "data"
            item.write_bytes(b"abc")
            probe.directory_contents(root, {"data"})
            with probe.checked_file(str(item)) as handle:
                self.assertEqual(probe.digest(handle), hashlib.sha256(b"abc").hexdigest())
            (path / "extra").write_bytes(b"")
            with self.assertRaises(probe.Reject):
                probe.directory_contents(root, {"data"})

    def test_wrong_base_digest_fails_before_model_import(self):
        with tempfile.TemporaryDirectory() as root:
            base, adapter = Path(root) / "base", Path(root) / "adapter"
            base.mkdir()
            adapter.mkdir()
            for file in (base / "config.json", base / "model.safetensors",
                         adapter / "adapter_config.json", adapter / "adapter_model.safetensors"):
                file.write_bytes(b"incorrect")
            guard = Path(root) / "guard.py"
            guard.write_bytes(b"incorrect")
            names = ("torch", "transformers", "peft", "safetensors", "accelerate")
            values = {"python_version": probe.platform.python_version(),
                      "base_dir": str(base), "adapter_dir": str(adapter),
                      "forge_guard": str(guard), "base_config_sha256": "0" * 64}
            values.update({name + "_version": "1.0" for name in names})
            with patch.object(probe.importlib.metadata, "version", return_value="1.0"):
                with self.assertRaisesRegex(probe.Reject, "base_weights SHA-256 mismatch"):
                    probe.run(argparse.Namespace(**values))


if __name__ == "__main__":
    unittest.main(verbosity=2)
