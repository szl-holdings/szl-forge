# SPDX-License-Identifier: Apache-2.0
"""Offline regression coverage for the GitHub snapshot and release report."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


@unittest.skipUnless(shutil.which("bash") and shutil.which("jq"), "bash and jq required")
class StatusTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / "data").mkdir()
        self.snapshot = self.root / "data" / "all_open_prs.json"
        self.env = dict(os.environ, PAYLOAD_ROOT=str(self.root), OUT_DIR=str(self.root / "out"))
        self.env["PATH"] = str(self.root) + os.pathsep + self.env["PATH"]
        mock = self.root / "gh"
        mock.write_text("""#!/usr/bin/env bash
if [[ $1 == api ]]; then echo stephenlutar2-hash; exit 0; fi
[[ $1 == pr && $2 == list && $3 == --repo ]] || exit 1
echo "$4" >> "$PAYLOAD_ROOT/calls"
if [[ $4 == */a11oy ]]; then
    case "$MODE" in
      fail) exit 1 ;;
      malformed) echo 'null'; exit 0 ;;
      truncated) jq -nc '[range(1000)|{number:.,isDraft:false}]'; exit 0 ;;
    esac
    echo '[{"number":12,"isDraft":false}]'
else
    echo '[]'
fi
""", encoding="utf-8")
        mock.chmod(0o755)

    def execute(self, script, **overrides):
        return subprocess.run(
            ["bash", str(SCRIPTS / script)], env={**self.env, **overrides},
            capture_output=True, text=True, timeout=15,
        )

    def test_reports_and_exit_agree(self):
        cases = [
            ([{"conclusion": "CANCELLED"}], "CANCELLED"),
            ([{"conclusion": "ACTION_REQUIRED"}], "ACTION_REQ"),
            ([{"conclusion": "TIMED_OUT"}], "TIMEOUT"),
            ([{"conclusion": "SKIPPED"}], "NONE"),
            ([{"state": "ERROR"}], "FAIL"),
            ([{"conclusion": "", "status": "IN_PROGRESS"}], "PENDING"),
            ([{"state": "SUCCESS"}, {"conclusion": "NEUTRAL"}], "PASS"),
            ([{"state": "SUCCESS"}, {"conclusion": "FAILURE"}], "FAIL"),
            ([{"conclusion": "NEW_STATE"}], "MIXED"),
            ([], "NONE"),
        ]
        for checks, label in cases:
            for draft in (True, False):
                with self.subTest(checks=checks, draft=draft):
                    row = dict(repo="example", number=1, isDraft=draft, title="a|b", statusCheckRollup=checks)
                    self.snapshot.write_text(json.dumps([row]))
                    result = self.execute("check_ci_status.sh")
                    self.assertEqual(result.returncode, int(not draft and label != "PASS"), result.stderr)
                    report = self.root / "out"
                    self.assertEqual(json.loads((report / "ci_status.json").read_text())[0]["ci_rollup"], label)
                    self.assertIn(f"| {label} |", (report / "ci_status.md").read_text())

    def test_inventory_single_pass(self):
        result = self.execute("pull_pr_state.sh", MODE="ok")
        self.assertEqual(result.returncode, 0, result.stderr)
        calls = (self.root / "calls").read_text().splitlines()
        self.assertEqual(len(calls), len(set(calls)))
        self.assertEqual(json.loads(self.snapshot.read_text()), [{"number": 12, "isDraft": False, "repo": "a11oy"}])

    def test_unavailable_or_partial_input_keeps_prior_snapshot(self):
        self.snapshot.write_text("[]")
        for mode in ("fail", "malformed", "truncated"):
            with self.subTest(mode=mode):
                self.assertNotEqual(self.execute("pull_pr_state.sh", MODE=mode).returncode, 0)
                self.assertEqual(self.snapshot.read_text(), "[]")

    def test_corrupt_rollup_input_fails(self):
        for text in ("", "{}", "[{}]", "[] []"):
            with self.subTest(text=text):
                self.snapshot.write_text(text)
                self.assertNotEqual(self.execute("check_ci_status.sh").returncode, 0)


if __name__ == "__main__":
    unittest.main()
