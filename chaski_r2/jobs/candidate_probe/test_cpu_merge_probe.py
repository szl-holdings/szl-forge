"""Small, CPU-only negative tests for merge diagnostic; no model load."""
import argparse
import importlib.util
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cpu_merge_probe as merge


class MergeProbeRejectionTests(unittest.TestCase):
    def test_helper_pin_and_bad_helper(self):
        helper = merge.load_helper()
        self.assertEqual(helper.BASE_REPO, "Qwen/Qwen3.5-0.8B")
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            (path / "cpu_attachment_probe.py").write_text("raise RuntimeError('not trusted')")
            with patch.object(merge, "__file__", str(path / "cpu_merge_probe.py")):
                with self.assertRaisesRegex(RuntimeError, "SHA-256 mismatch"):
                    merge.load_helper()

    def test_output_directory_symlink_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            (path / "real").mkdir()
            (path / "link").symlink_to(path / "real", target_is_directory=True)
            with self.assertRaises(OSError):
                merge.open_directory(str(path / "link"))

    def test_changed_output_path_is_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            output = path / "out"
            output.mkdir()
            fd = merge.open_directory(str(output))
            try:
                output.rename(path / "old")
                output.mkdir()
                with self.assertRaisesRegex(RuntimeError, "output directory path changed"):
                    merge.check_directory_identity(str(output), fd)
            finally:
                os.close(fd)

    def test_nonempty_output_rejected_before_model_load(self):
        helper = merge.load_helper()
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            base, adapter, output = path / "base", path / "adapter", path / "out"
            for directory in (base, adapter, output):
                directory.mkdir()
            for file in (base / "config.json", base / "model.safetensors",
                         adapter / "adapter_config.json", adapter / "adapter_model.safetensors"):
                file.write_bytes(b"not loaded")
            (output / "occupied").write_bytes(b"preserve")
            values = {"python_version": merge.platform.python_version(),
                      "base_dir": str(base), "adapter_dir": str(adapter),
                      "output_dir": str(output), "forge_guard": str(path / "guard"),
                      "base_config_sha256": "0" * 64}
            values.update({p + "_version": "1.0" for p in helper.PACKAGES})
            with patch.object(merge.importlib.metadata, "version", return_value="1.0"):
                with self.assertRaisesRegex(helper.Reject, "output directory must be empty"):
                    merge.run(argparse.Namespace(**values), helper)
            self.assertEqual((output / "occupied").read_bytes(), b"preserve")

    def test_normalized_config_only_discards_model_path(self):
        self.assertEqual(merge.normalized_config({"a": {"_name_or_path": "x", "b": 3}}),
                         {"a": {"b": 3}})


if __name__ == "__main__":
    unittest.main(verbosity=2)
