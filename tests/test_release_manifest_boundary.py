"""Exercise the real manifest assembler and optimized CLI; never grant publication."""
from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import traceback

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "emit_run_manifest.py"
RUN = "https://github.com/szl-holdings/szl-forge/actions/runs/123456"
VALID = {"pass_rate": 0.9, "heldout_passed": True, "refusal_no_regression": True}
ARCHIVE = "spaces/szl-foundation-confirmation/release.zip"
FORGE_LAB_ARCHIVE = "spaces/szl-forge-lab/foundation/data/release.zip"
FROZEN_ARCHIVE_SHA256 = "869e318dd5f328205dd181ee836ef267bd2ae278f6430a9e8ddc661fbc689d03"
SPEC = importlib.util.spec_from_file_location("release_manifest_boundary_subject", SCRIPT)
EMITTER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(EMITTER)


class ReleaseManifestBoundaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, timeout=10
        ).strip()

    def invoke(self, *, evaluation=None, raw=None, sha=None, run=RUN, previous=None,
               previous_output=None, optimized=False):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = root / "model"
            model.mkdir()
            ev = root / "eval.json"
            if raw is None:
                raw = json.dumps(VALID if evaluation is None else evaluation).encode()
            ev.write_bytes(raw)
            bom = root / "bom.json"
            bom.write_text('{"bomFormat":"CycloneDX"}', encoding="utf-8")
            output = root / "manifest.json"
            if previous_output is not None:
                output.write_bytes(previous_output)
            argv = [sys.executable] + (["-O"] if optimized else []) + [
                str(SCRIPT), "--model-dir", str(model), "--eval", str(ev),
                "--bom", str(bom), "--git-sha", self.revision if sha is None else sha,
                "--workflow-run", run, "--out", str(output),
            ]
            if previous is not None:
                argv.extend(["--prev-hash", previous])
            # Actual assembler entrypoint; the optimized case runs its CLI too.
            env = os.environ.copy()
            if optimized:
                result = subprocess.run(argv, cwd=ROOT, env=env, capture_output=True,
                                        timeout=10, check=False)
            else:
                stdout, stderr = io.StringIO(), io.StringIO()
                with patch.object(sys, "argv", argv[1:]), contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                    try:
                        code = EMITTER.main()
                    except SystemExit as exc:
                        code = exc.code
                    except Exception:
                        code = 1
                        traceback.print_exc()
                result = SimpleNamespace(returncode=code, stdout=stdout.getvalue().encode(),
                                         stderr=stderr.getvalue().encode())
            body = output.read_bytes() if output.exists() else None
            return result, body

    def assert_rejected(self, **kwargs):
        result, body = self.invoke(**kwargs)
        self.assertNotEqual(result.returncode, 0, result.stdout.decode(errors="replace"))
        self.assertEqual(body, kwargs.get("previous_output"))
        self.assertNotIn(b"Traceback", result.stderr)

    def test_valid_report_stays_unsigned_and_nonconformant(self):
        result, body = self.invoke()
        self.assertEqual(result.returncode, 0, result.stderr)
        output = json.loads(body)
        self.assertEqual(output["schema"], "szl.run-manifest/v2")
        self.assertEqual(output["eval"], VALID)
        self.assertEqual(output["subject"]["git_sha"], self.revision)
        self.assertEqual(output["subject"]["workflow_run"], RUN)
        self.assertIs(output["signatures"]["manifest"], False)
        self.assertIs(output["conformance"]["all_vectors_passed"], False)
        self.assertEqual(output["chain"]["prev_hash"], "genesis")

    def test_subject_records_no_host_path(self):
        result, body = self.invoke()
        self.assertEqual(result.returncode, 0, result.stderr)
        output = json.loads(body)
        self.assertNotIn("model_dir", output["subject"])
        path = output["subject"]["path"]
        self.assertEqual(path["scope"], "EXTERNAL")
        self.assertIsNone(path["value"])
        self.assertEqual(path["kind"], "directory")
        # Content identity must be present and explicitly null, not silently absent.
        self.assertIn("sha256", path)
        self.assertIsNone(path["sha256"])
        text = body.decode("utf-8")
        self.assertNotIn(str(Path(tempfile.gettempdir())), text)
        self.assertNotIn("Users\\", text)
        self.assertNotIn("Users/", text)
        self.assertNotIn("\\", text)

    def test_repo_relative_target_is_recorded_as_posix_relative(self):
        record = EMITTER.receipt_path(ROOT / "scripts")
        self.assertEqual(record["scope"], "REPO")
        self.assertEqual(record["value"], "scripts")
        self.assertEqual(record["kind"], "directory")
        self.assertIsNone(record["sha256"])
        self.assertNotIn(str(ROOT), json.dumps(record))

    def test_file_target_carries_content_identity(self):
        record = EMITTER.receipt_path(SCRIPT)
        self.assertEqual(record["scope"], "REPO")
        self.assertEqual(record["value"], "scripts/emit_run_manifest.py")
        self.assertEqual(record["kind"], "file")
        self.assertEqual(record["sha256"], hashlib.sha256(SCRIPT.read_bytes()).hexdigest())

    def test_false_is_preserved_not_promoted(self):
        result, body = self.invoke(evaluation={**VALID, "heldout_passed": False,
                                              "refusal_no_regression": False})
        self.assertEqual(result.returncode, 0, result.stderr)
        output = json.loads(body)
        self.assertIs(output["eval"]["heldout_passed"], False)
        self.assertIs(output["eval"]["refusal_no_regression"], False)

    def test_truthy_nonboolean_flags_cannot_become_pass(self):
        for key in ("heldout_passed", "refusal_no_regression"):
            for value in ("false", "true", 1, 0, [], [False], {}, {"x": False}, None):
                with self.subTest(key=key, value=value):
                    self.assert_rejected(evaluation={**VALID, key: value})

    def test_pass_rate_requires_finite_unit_interval_number(self):
        for value in (True, False, "0.9", None, [], {}, -0.001, 1.001,
                      float("nan"), float("inf"), -float("inf")):
            with self.subTest(value=value):
                self.assert_rejected(evaluation={**VALID, "pass_rate": value})

    def test_numeric_boundaries_are_accepted_without_inventing_threshold(self):
        for value in (0, 1, 0.0, 1.0):
            with self.subTest(value=value):
                result, body = self.invoke(evaluation={**VALID, "pass_rate": value,
                                                      "heldout_passed": False})
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(json.loads(body)["eval"]["pass_rate"], value)

    def test_missing_fields_and_wrong_root_fail_closed(self):
        for key in VALID:
            with self.subTest(key=key):
                self.assert_rejected(evaluation={k: v for k, v in VALID.items() if k != key})
        for value in ([], "text", None, 1, True):
            with self.subTest(root=value):
                self.assert_rejected(raw=json.dumps(value).encode())

    def test_duplicate_keys_and_overflow_cannot_be_qualified(self):
        for raw in (
            b'{"pass_rate":0.9,"heldout_passed":false,"heldout_passed":true,"refusal_no_regression":true}',
            b'{"pass_rate":1e400,"heldout_passed":true,"refusal_no_regression":true}',
            b'{"pass_rate":0.9,"heldout_passed":true,"refusal_no_regression":true,"extra":{"x":1,"x":2}}',
            b'{"pass_rate":0.9,"heldout_passed":true,"refusal_no_regression":true,"extra":NaN}',
        ):
            with self.subTest(raw=raw):
                self.assert_rejected(raw=raw)

    def test_invalid_utf8_json_depth_and_size_fail_without_output(self):
        for raw in (b"\xff", b"{", b"[" * 1500 + b"]" * 1500, b" " * (1024 * 1024 + 1)):
            with self.subTest(size=len(raw)):
                self.assert_rejected(raw=raw)

    def test_exact_lowercase_git_sha_required(self):
        for value in ("abcd", "a" * 39, "a" * 41, "a" * 64, "A" * 40,
                      " " + self.revision, self.revision + "\n", "main"):
            with self.subTest(sha=value):
                self.assert_rejected(sha=value)

    def test_full_length_wrong_source_is_rejected(self):
        wrong = "b" * 40 if self.revision != "b" * 40 else "c" * 40
        self.assert_rejected(sha=wrong)

    def test_workflow_identity_is_canonical_and_repository_specific(self):
        for value in (
            "http://github.com/szl-holdings/szl-forge/actions/runs/123456",
            "https://github.com/other/repo/actions/runs/123456",
            "https://github.com.example/szl-holdings/szl-forge/actions/runs/123456",
            "https://user@github.com/szl-holdings/szl-forge/actions/runs/123456",
            RUN + "?branch=main", RUN + "#proof", RUN + "/jobs/1", RUN + "\n",
            "https://github.com/szl-holdings/szl-forge/actions/runs/0",
        ):
            with self.subTest(run=value):
                self.assert_rejected(run=value)

    def test_chain_accepts_only_genesis_or_exact_digest(self):
        for previous in ("genesis", "a" * 64):
            with self.subTest(previous=previous):
                result, body = self.invoke(previous=previous)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(json.loads(body)["chain"]["prev_hash"], previous)
        for previous in ("", "abc", "a" * 63, "A" * 64, "genesis "):
            with self.subTest(previous=previous):
                self.assert_rejected(previous=previous)

    def test_invalid_input_does_not_overwrite_previous_evidence(self):
        self.assert_rejected(evaluation={**VALID, "heldout_passed": "false"},
                             previous_output=b"preserved-existing-evidence")

    def test_dirty_source_is_not_assigned_a_clean_revision(self):
        with patch.object(EMITTER.subprocess, "check_output", side_effect=[self.revision + "\n", " M scripts/emit_run_manifest.py\n"]):
            self.assert_rejected()

    def assert_rejected_with(self, code, **kwargs):
        result, body = self.invoke(**kwargs)
        self.assertNotEqual(result.returncode, 0)
        self.assertIsNone(body)
        self.assertIn(code.encode(), result.stderr)

    def test_real_checkout_binds_lfs_archive_and_is_clean(self):
        evidence = EMITTER.LFS_BINDING.verify_registered(ROOT)
        # verify_registered sorts the registry. Both archives are the same
        # sealed bytes; each pointer oid must be that digest, and the
        # checkout must still be clean once both are bound.
        self.assertEqual(
            [item["path"] for item in evidence],
            [FORGE_LAB_ARCHIVE, ARCHIVE],
        )
        self.assertEqual(
            [item["pointer_oid"] for item in evidence],
            [FROZEN_ARCHIVE_SHA256, FROZEN_ARCHIVE_SHA256],
        )
        result, _ = self.invoke()
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_lfs_pointer_bound_to_frozen_digest_is_not_dirty(self):
        # A smudged LFS file is reported ` M` against its pointer; it is clean
        # only because the binding proved oid == ARCHIVE_SHA256 == bytes digest.
        bound = [{"path": ARCHIVE, "pointer_oid": FROZEN_ARCHIVE_SHA256}]
        with patch.object(EMITTER.subprocess, "check_output", side_effect=[self.revision + "\n", f" M {ARCHIVE}\n"]), \
                patch.object(EMITTER.LFS_BINDING, "verify_registered", return_value=bound):
            result, body = self.invoke()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(body)["subject"]["git_sha"], self.revision)

    def test_lfs_binding_failures_fail_closed(self):
        for code in ("POINTER_OID_MISMATCH", "WORKTREE_DIGEST_MISMATCH", "MISSING", "UNTRACKED",
                     "STAGED_CHANGE", "WORKTREE_POINTER_MISMATCH", "LFS_FILTER_DISABLED",
                     "COMMITTED_NOT_LFS_POINTER", "FROZEN_DIGEST_UNREADABLE"):
            with self.subTest(code=code), \
                    patch.object(EMITTER.subprocess, "check_output", side_effect=[self.revision + "\n", ""]), \
                    patch.object(EMITTER.LFS_BINDING, "verify_registered",
                                 side_effect=EMITTER.LFS_BINDING.BindingError(code, ARCHIVE)):
                self.assert_rejected_with("LFS_ARCHIVE_BINDING_" + code)

    def test_only_worktree_modification_of_a_bound_archive_is_excused(self):
        bound = [{"path": ARCHIVE}]
        for status in (f"M  {ARCHIVE}", f"MM {ARCHIVE}", f" D {ARCHIVE}", f" T {ARCHIVE}", f"UU {ARCHIVE}",
                       f" M {ARCHIVE}\n M scripts/emit_run_manifest.py", f" M {ARCHIVE}.bak",
                       " M spaces/szl-foundation-confirmation/.gitattributes"):
            with self.subTest(status=status), \
                    patch.object(EMITTER.subprocess, "check_output", side_effect=[self.revision + "\n", status + "\n"]), \
                    patch.object(EMITTER.LFS_BINDING, "verify_registered", return_value=bound):
                self.assert_rejected_with("TRACKED_CHECKOUT_DIRTY")

    def test_unbound_archive_modification_stays_dirty(self):
        with patch.object(EMITTER.subprocess, "check_output", side_effect=[self.revision + "\n", f" M {ARCHIVE}\n"]), \
                patch.object(EMITTER.LFS_BINDING, "verify_registered", return_value=[]):
            self.assert_rejected_with("TRACKED_CHECKOUT_DIRTY")

    def test_unexplained_dirty_entries_is_exact(self):
        bound = {ARCHIVE}
        self.assertEqual(EMITTER.unexplained_dirty_entries("", bound), [])
        self.assertEqual(EMITTER.unexplained_dirty_entries(f" M {ARCHIVE}\n", bound), [])
        self.assertEqual(EMITTER.unexplained_dirty_entries(f" M {ARCHIVE}\n", set()), [f" M {ARCHIVE}"])
        self.assertEqual(EMITTER.unexplained_dirty_entries(f"M  {ARCHIVE}\n", bound), [f"M  {ARCHIVE}"])

    def test_unavailable_checkout_is_not_accepted(self):
        with patch.object(EMITTER.subprocess, "check_output", side_effect=OSError("unavailable")):
            self.assert_rejected()

    def test_validation_also_runs_with_python_optimized(self):
        self.assert_rejected(evaluation={**VALID, "refusal_no_regression": "false"}, optimized=True)


if __name__ == "__main__":
    unittest.main()
