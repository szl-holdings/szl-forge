"""No credentials, Hub traffic, owner keys or live visibility changes."""

import contextlib
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from scripts import generate_estate_manifest as estate
from tools import seal_visibility_receipt as seal

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("visibility_writer", ROOT / "tools/enforce_hf_visibility_bulk.py")
writer = importlib.util.module_from_spec(SPEC)
with patch.dict(sys.modules, {"huggingface_hub": Mock(), "huggingface_hub.utils": Mock()}):
    SPEC.loader.exec_module(writer)

ACTION = ROOT / "publishing/hf-visibility-private-bulk-20261220.json"
ROLLBACK = ROOT / "publishing/hf-visibility-private-rollback-20261220.json"
POLICY = "b1baf976f40f0fda7232a782b0bf5f926e787ae8"


class WriterContracts(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.keys = json.loads(ACTION.read_text())["assets"]
        self.first = self.keys[0]
        self.data = self.manifest()
        self.client = Mock()
        self.client.whoami.return_value = {"name": "fixture"}
        self.env = patch.dict(os.environ, {"TEST_VISIBILITY_TOKEN": "synthetic"})
        self.env.start()
        self.addCleanup(self.env.stop)
        for name, obj in (
            ("HfApi", Mock(return_value=self.client)),
            ("hf", Mock(return_value=({"id": self.first.split("/", 1)[1], "private": False, "sha": "a" * 40}, ""))),
            ("set_visibility_private", Mock()),
        ):
            ctx = patch.object(writer, name, obj)
            ctx.start()
            self.addCleanup(ctx.stop)

    def manifest(self):
        rows = {k: [] for k in estate.KINDS}
        for i, key in enumerate(self.keys):
            kind, asset = key.split("/", 1)
            rows[kind].append({"id": asset, "private": bool(i), "sha": "a" * 40,
                               "siblings": [], "files": []})
        coverage = {k: {"state": "COMPLETE", "pages": 1, "observed_rows": len(v)}
                    for k, v in rows.items()}
        coverage["kernel"]["detail_failures"] = 0
        return estate.build_manifest(rows, coverage, {}, authenticated=True)

    def phase(self, stage, expected=0):
        path = self.root / "manifest.json"
        path.write_text(json.dumps(self.data))
        scope = getattr(self, "scope", writer.BATCH_SCOPE)
        policy_commit = writer.DATASET_POLICY_COMMIT if scope == writer.DATASET_SCOPE else POLICY
        args = [
            "--scope", scope, "--phase", stage, "--manifest", str(path), "--action", str(ACTION),
            "--rollback", str(ROLLBACK), "--policy-commit", policy_commit,
            "--token-env", "TEST_VISIBILITY_TOKEN", "--allow-already-private",
            "--receipt", str(self.root / stage), "--preflight", str(self.root / "preflight"),
            "--applied", str(self.root / "apply"),
        ]
        output = io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
            result = writer.main(args)
        self.assertEqual(result, expected, output.getvalue())
        self.assertNotIn("SZLHOLDINGS/", output.getvalue())
        self.assertNotIn("synthetic", output.getvalue())

    def pinned_fixture(self):
        self.target = "dataset/SZLHOLDINGS/example-independent"
        self.keys = [self.target] + self.keys
        self.data = self.manifest()
        self.scope = writer.DATASET_SCOPE
        self.env_pin = patch.dict(os.environ, {
            "GITHUB_EVENT_NAME": "workflow_dispatch", "GITHUB_REF": "refs/heads/main",
            "GITHUB_REF_PROTECTED": "true", "GITHUB_RUN_ATTEMPT": "1",
            "GITHUB_REPOSITORY": "szl-holdings/szl-forge",
            "GITHUB_SHA": "c" * 40, "REVIEWED_SOURCE": "c" * 40,
        })
        self.env_pin.start()
        self.addCleanup(self.env_pin.stop)
        pin = patch.object(writer, "DATASET_COMMITMENT", writer.target_digest(self.target, "a" * 40))
        pin.start()
        self.addCleanup(pin.stop)
        writer.hf.return_value = ({"id": self.target.split("/", 1)[1], "private": False,
                                   "sha": "a" * 40}, "")

    def test_separate_dataset_exact_scope(self):
        self.pinned_fixture()
        self.phase("preflight")
        self.phase("apply")
        writer.set_visibility_private.assert_called_once_with(
            self.client, "synthetic", "dataset", self.target.split("/", 1)[1], "dataset")
        for row in self.data["rows"]:
            if row["asset"] == self.target.split("/", 1)[1]:
                row["private"] = True
        self.phase("verify")
        receipt = json.loads((self.root / "verify").read_text())
        self.assertEqual(receipt["target_count"], 1)
        self.assertEqual(receipt["after"][0]["asset"], self.target)

    def test_separate_dataset_refuses_scope_change(self):
        self.pinned_fixture()
        for key, wrong in (("GITHUB_REF", "refs/heads/topic"), ("GITHUB_REF_PROTECTED", "false"),
                           ("GITHUB_EVENT_NAME", "pull_request"), ("GITHUB_RUN_ATTEMPT", "2"),
                           ("GITHUB_REPOSITORY", "other/repo"), ("REVIEWED_SOURCE", "b" * 40)):
            with patch.dict(os.environ, {key: wrong}):
                self.phase("preflight", 1)
        with patch.object(writer, "DATASET_POLICY_SHA256", "0" * 64):
            self.phase("preflight", 1)
        for key in (self.target, self.keys[1], "dataset/SZLHOLDINGS/other"):
            revision = "b" * 40 if key == self.target else "a" * 40
            with patch.object(writer, "DATASET_COMMITMENT", writer.target_digest(key, revision)):
                self.phase("preflight", 1)
        writer.set_visibility_private.assert_not_called()

    def test_batch_cannot_consume_single_target_receipt(self):
        self.pinned_fixture()
        self.phase("preflight")
        self.scope = writer.BATCH_SCOPE
        self.phase("apply", 1)
        writer.set_visibility_private.assert_not_called()

    def test_dataset_changed_after_preflight(self):
        self.pinned_fixture()
        self.phase("preflight")
        writer.hf.return_value[0]["sha"] = "b" * 40
        self.phase("apply", 1)
        writer.set_visibility_private.assert_not_called()

    def test_single_target_final_receipt_requires_the_original_transition(self):
        self.pinned_fixture()
        self.phase("preflight")
        self.phase("apply")
        path = self.root / "preflight"
        original = path.read_text()
        row = next(r for r in self.data["rows"] if r["asset"] == self.target.split("/", 1)[1])
        self.phase("verify", 1)  # Still public.
        row.update(private=True, hub_revision="e" * 40)
        self.phase("verify", 1)
        row["hub_revision"] = "a" * 40
        for key, wrong in (("type", "model"), ("hub_revision", "b" * 40), ("private", 0)):
            record = json.loads(original)
            record["before"][0][key] = wrong
            path.write_text(json.dumps(record))
            self.phase("verify", 1)
        path.write_text(original)
        self.phase("verify")

    def test_complete_chain_and_already_private_rows(self):
        self.phase("preflight")
        self.phase("apply")
        writer.set_visibility_private.assert_called_once()
        for row in self.data["rows"]:
            row["private"] = True
        self.phase("verify")
        result = json.loads((self.root / "verify").read_text())
        self.assertEqual(len(result["after"]), 386)
        self.assertTrue(all(x["private"] is True for x in result["after"]))

    def test_scope_cannot_be_swapped_in_both_documents(self):
        paths = []
        for original in (ACTION, ROLLBACK):
            blob = json.loads(original.read_text())
            blob["assets"][0] = "dataset/SZLHOLDINGS/00000000"
            path = self.root / original.name
            path.write_text(json.dumps(blob))
            paths.append(path)
        with self.assertRaises(writer.VisibilityError):
            writer.load_bundle(*paths, POLICY)

    def test_missing_target_refuses_before_any_hub_calls(self):
        row = self.data["rows"][0]
        row["asset"] = "SZLHOLDINGS/different"
        self.phase("preflight", 1)
        writer.HfApi.assert_not_called()

    def test_metadata_loss_refuses_preflight(self):
        self.data["counts"]["revision_unavailable"] = 1
        self.phase("preflight", 1)
        writer.HfApi.assert_not_called()

    def test_receipt_from_another_run_cannot_authorize_apply(self):
        self.phase("preflight")
        with patch.dict(os.environ, {"GITHUB_RUN_ID": "different"}):
            self.phase("apply", 1)
        writer.set_visibility_private.assert_not_called()

    def test_new_identity_cannot_authorize_old_preflight(self):
        self.phase("preflight")
        self.client.whoami.return_value = {"name": "other"}
        self.phase("apply", 1)
        writer.set_visibility_private.assert_not_called()

    def test_change_after_preflight_stops_before_write(self):
        self.phase("preflight")
        writer.hf.return_value[0]["sha"] = "b" * 40
        self.phase("apply", 1)
        writer.set_visibility_private.assert_not_called()
        self.assertEqual(json.loads((self.root / "apply").read_text())["status"], "FAIL")

    def test_forged_apply_partition_is_rejected(self):
        self.phase("preflight")
        self.phase("apply")
        path = self.root / "apply"
        data = json.loads(path.read_text())
        data["applied"] = []
        path.write_text(json.dumps(data))
        for row in self.data["rows"]:
            row["private"] = True
        self.phase("verify", 1)

    def test_protected_dispatch_and_only_sealed_paths(self):
        workflow = (ROOT / ".github/workflows/enforce-hf-visibility.yml").read_text()
        contracts, enforce = workflow.split("\n  enforce:\n")
        self.assertNotIn("secrets.", contracts)
        self.assertNotIn("default: PRIVATE_UNDECLARED_PUBLIC", workflow)
        self.assertIn("github.ref == 'refs/heads/main' && github.ref_protected", enforce)
        self.assertIn("github.event_name == 'workflow_dispatch'", enforce)
        self.assertIn("ref: ${{ github.sha }}", enforce)
        self.assertIn("github.sha == inputs.source_sha", enforce)
        paths = [line.strip() for line in enforce.splitlines() if line.strip().startswith("path:")]
        self.assertEqual(paths, ["path: ${{ runner.temp }}/hf-visibility-" + p + ".cms"
                                 for p in ("preflight", "apply", "final")])
        self.assertLess(enforce.index("Retain sealed preflight"), enforce.index("--phase apply"))
        check = enforce.index("branches/main")
        self.assertLess(enforce.index("Retain sealed preflight"), check)
        self.assertLess(check, enforce.index("--phase apply"))
        self.assertIn("select(.protected == true)", enforce)
        self.assertIn('test "$current" = "$GITHUB_SHA"', enforce)


@unittest.skipUnless(sys.platform.startswith("linux") or shutil.which("openssl"), "OpenSSL CLI required")
class SealedEvidence(unittest.TestCase):
    def test_authorized_recipient_can_read_only_the_selected_receipt(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            key, cert = base / "fixture.key", base / "fixture.pem"
            subprocess.run(
                ["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes",
                 "-keyout", str(key), "-out", str(cert), "-subj", "/CN=fixture", "-days", "2"],
                capture_output=True, check=True, timeout=30,
            )
            pem = cert.read_text()
            digest = hashlib.sha256(seal.openssl("x509", "-outform", "DER", data=pem.encode())).hexdigest()
            raw = b'{"phase":"PREFLIGHT","status":"PASS","actor":"synthetic-sensitive-marker"}'
            (base / "hf-visibility-preflight-receipt.json").write_bytes(raw)
            with self.assertRaises(ValueError):
                seal.seal(base, "preflight", pem, "0" * 64)
            with self.assertRaises(ValueError):
                seal.seal(base, "postflight", pem, digest)
            output = seal.seal(base, "preflight", pem, digest)
            self.assertNotIn(b"synthetic-sensitive-marker", output.read_bytes())
            restored = seal.openssl("cms", "-decrypt", "-binary", "-inform", "DER",
                                    "-recip", str(cert), "-inkey", str(key), data=output.read_bytes())
            self.assertEqual(restored, raw)
            with self.assertRaises(FileExistsError):
                seal.seal(base, "preflight", pem, digest)
