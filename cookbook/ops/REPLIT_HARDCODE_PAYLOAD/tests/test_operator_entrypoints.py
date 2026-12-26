# SPDX-License-Identifier: Apache-2.0
"""Verify operator entry points without GitHub requests or execute permissions."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
STEPS = [
    "pull_pr_state", "check_ci_status", "check_doctrine", "verify_anatomy_pushes",
    "verify_doi_gate_fix", "check_zenodo_dois", "check_phd_defects",
]


@unittest.skipUnless(shutil.which("bash") and shutil.which("jq"), "bash and jq required")
class Entrypoints(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / "scripts").mkdir()
        (self.root / "data").mkdir()
        (self.root / "data/all_open_prs.json").write_text("[]")
        for path in ("bootstrap.sh", "scripts/verify_all.sh", "scripts/_lib.sh"):
            shutil.copyfile(ROOT / path, self.root / path)
        for step in STEPS:
            script = self.root / "scripts" / (step + ".sh")
            script.write_text('echo "$(basename "$0" .sh)" >> "$PAYLOAD_ROOT/calls"\n'
                              '[[ "$FAIL_STEP" != "$(basename "$0" .sh)" ]]\n')
            script.chmod(0o644)
        gh = self.root / "gh"
        gh.write_text("#!/usr/bin/env bash\necho stephenlutar2-hash\n")
        gh.chmod(0o755)

    def run_script(self, name, fail=""):
        return subprocess.run(
            ["bash", str(self.root / name)], cwd=self.root,
            env=dict(os.environ, PAYLOAD_ROOT=str(self.root), OUT_DIR=str(self.root / "out"),
                     PATH=str(self.root) + os.pathsep + os.environ["PATH"], FAIL_STEP=fail),
            capture_output=True, text=True, timeout=15,
        )

    def test_nonexecutable_files_run_and_report_incomplete_audit(self):
        result = self.run_script("scripts/verify_all.sh", "check_phd_defects")
        self.assertEqual(result.returncode, 1)
        self.assertIn("6/7 checks passed", result.stdout)
        self.assertEqual((self.root / "calls").read_text().splitlines(), STEPS)

    def test_verifier_aborts_on_unavailable_snapshot(self):
        result = self.run_script("scripts/verify_all.sh", "pull_pr_state")
        self.assertEqual(result.returncode, 1)
        self.assertEqual((self.root / "calls").read_text().splitlines(), ["pull_pr_state"])

    def test_dashboard_never_labels_a_failed_refresh_live(self):
        result = self.run_script("bootstrap.sh", "pull_pr_state")
        self.assertEqual(result.returncode, 1)
        self.assertNotIn("Live open PRs", result.stderr)
        self.assertIn("Previous snapshot is stale", result.stderr)
