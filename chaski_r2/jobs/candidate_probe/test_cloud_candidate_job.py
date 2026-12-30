"""Offline synthetic tests for the R2 cloud job's acquisition boundaries.

No model, torch, converter, network, credentials, or provider infrastructure.
"""
import hashlib
import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch

import cloud_candidate_job as job


def sha(data):
    return hashlib.sha256(data).hexdigest()


def blob(data):
    return hashlib.sha1(("blob %d\0" % len(data)).encode("ascii") + data).hexdigest()


def write_tar(path, entries):
    with tarfile.open(path, "w:gz") as archive:
        for name, content, kind in entries:
            info = tarfile.TarInfo(name)
            if kind == "dir":
                info.type = tarfile.DIRTYPE
                archive.addfile(info)
            elif kind == "link":
                info.type = tarfile.SYMTYPE
                info.linkname = "../../escape"
                archive.addfile(info)
            else:
                info.size = len(content)
                archive.addfile(info, io.BytesIO(content))


class AcquisitionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.dest = self.root / "inputs"
        self.dest.mkdir()
        self.metadata = self.root / "metadata.json"
        self.repo = "org/public"
        self.rev = "a" * 40
        self.data = {"config.json": b'{"x":1}\n', "tokenizer.json": b"tokenizer fixture"}
        self.entries = [
            {"rfilename": "config.json", "size": len(self.data["config.json"]),
             "blobId": blob(self.data["config.json"])},
            {"rfilename": "tokenizer.json", "size": len(self.data["tokenizer.json"]),
             "lfs": {"sha256": sha(self.data["tokenizer.json"])}},
        ]
        self.names = {
            "config.json": ("config.json", "config.json", sha(self.data["config.json"]), 1024),
            "tokenizer.json": ("tokenizer.json", "tokenizer.json", sha(self.data["tokenizer.json"]), 1024),
        }

    def fake_fetch(self, url, target, cap):
        if "/api/models/" in url:
            data = json.dumps({"sha": self.rev, "siblings": self.entries}).encode()
        else:
            data = self.data[url.rsplit("/", 1)[-1]]
        self.assertLessEqual(len(data), cap)
        with target.open("xb") as out:
            out.write(data)

    def run_stage(self):
        with patch.object(job, "fetch", side_effect=self.fake_fetch):
            return job.stage_hf(self.repo, self.rev, self.names, self.dest, self.metadata)

    def test_checks_hub_git_blob_lfs_and_known_sha(self):
        result = self.run_stage()
        self.assertEqual(result["config.json"]["verification"], "hub_revision_git_blob")
        self.assertEqual(result["tokenizer.json"]["verification"], "hub_revision_lfs_sha256")
        self.assertEqual(result["tokenizer.json"]["sha256"], sha(self.data["tokenizer.json"]))

    def test_rejects_wrong_lfs_digest(self):
        self.entries[1]["lfs"]["sha256"] = "f" * 64
        with self.assertRaisesRegex(RuntimeError, "Hub LFS digest mismatch"):
            self.run_stage()

    def test_rejects_wrong_git_blob(self):
        self.entries[0]["blobId"] = "f" * 40
        with self.assertRaisesRegex(RuntimeError, "Hub Git blob mismatch"):
            self.run_stage()

    def test_rejects_known_sha_mismatch_even_when_hub_metadata_matches(self):
        original = self.names["config.json"]
        self.names["config.json"] = (original[0], original[1], "f" * 64, original[3])
        with self.assertRaisesRegex(RuntimeError, "independent known digest mismatch"):
            self.run_stage()

    def test_rejects_duplicate_filename_in_metadata(self):
        self.entries.append(dict(self.entries[0]))
        with self.assertRaisesRegex(RuntimeError, "duplicate or invalid Hub sibling filename"):
            self.run_stage()

    def test_rejects_missing_file_in_metadata(self):
        self.entries.pop()
        with self.assertRaisesRegex(RuntimeError, "required file absent"):
            self.run_stage()


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.archive = self.root / "source.tar.gz"
        self.dest = self.root / "converter"
        self.dest.mkdir()
        self.good = [
            ("source/convert_hf_to_gguf.py", b"source", "file"),
            ("source/conversion/qwen.py", b"conversion", "file"),
            ("source/gguf-py/gguf/__init__.py", b"gguf", "file"),
        ]

    def test_extracts_only_converter_subtrees(self):
        write_tar(self.archive, self.good + [("source/README.md", b"not selected", "file")])
        job.extract_llama(self.archive, self.dest)
        self.assertEqual((self.dest / "conversion/qwen.py").read_bytes(), b"conversion")
        self.assertFalse((self.dest / "README.md").exists())

    def test_rejects_symlink_in_selected_tree(self):
        write_tar(self.archive, self.good + [("source/conversion/link", b"", "link")])
        with self.assertRaisesRegex(RuntimeError, "link, special or duplicate"):
            job.extract_llama(self.archive, self.dest)

    def test_rejects_traversal_in_archive_even_outside_selected_tree(self):
        write_tar(self.archive, self.good + [("source/../escape", b"x", "file")])
        with self.assertRaisesRegex(RuntimeError, "unsafe archive path"):
            job.extract_llama(self.archive, self.dest)

    def test_rejects_duplicate_selected_entry(self):
        write_tar(self.archive, self.good + [self.good[1]])
        with self.assertRaisesRegex(RuntimeError, "link, special or duplicate"):
            job.extract_llama(self.archive, self.dest)

    def test_rejects_incomplete_tree(self):
        write_tar(self.archive, self.good[:2])
        with self.assertRaisesRegex(RuntimeError, "incomplete converter tree"):
            job.extract_llama(self.archive, self.dest)


    def test_accepts_archive_root_directory(self):
        write_tar(self.archive, [("source/", b"", "dir")] + self.good)
        job.extract_llama(self.archive, self.dest)
        self.assertTrue((self.dest / "convert_hf_to_gguf.py").is_file())

    def test_rejects_nondirectory_archive_root(self):
        write_tar(self.archive, [("source", b"bad", "file")] + self.good)
        with self.assertRaisesRegex(RuntimeError, "unsafe archive root"):
            job.extract_llama(self.archive, self.dest)


if __name__ == "__main__":
    unittest.main(verbosity=2)
