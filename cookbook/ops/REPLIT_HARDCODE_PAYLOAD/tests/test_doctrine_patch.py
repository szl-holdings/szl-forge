# SPDX-License-Identifier: Apache-2.0
"""Offline checks for complete review evidence and patch inspection."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


@unittest.skipUnless(shutil.which("bash") and shutil.which("jq"), "bash and jq required")
class DoctrineTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / "data").mkdir()
        self.snapshot = self.root / "data" / "all_open_prs.json"
        self.snapshot.write_text(json.dumps([{"repo": "example", "number": 3}]))
        self.env = dict(os.environ, PAYLOAD_ROOT=str(self.root), OUT_DIR=str(self.root / "out"))
        self.env["PATH"] = str(self.root) + os.pathsep + self.env["PATH"]
        mock = self.root / "gh"
        mock.write_text("""#!/usr/bin/env bash
if [[ $1 == api ]]; then echo stephenlutar2-hash; exit 0; fi
if [[ $2 == diff ]]; then
    [[ $MODE == nodiff ]] && exit 1
    echo 1 >> "$PAYLOAD_ROOT/diff_calls"
    echo "$PATCH_TEXT"
elif [[ $2 == view && $7 == headRefOid ]]; then
    if [[ $MODE == stale ]]; then echo old; else echo "$SHA"; fi
elif [[ $2 == view ]]; then
    [[ $MODE == noview ]] && exit 1
    echo "$DETAILS"
else
    exit 1
fi
""", encoding="utf-8")
        mock.chmod(0o755)

    def run_sweep(self, patch="+ok", mode="ok", message="ok"):
        sha = "a" * 40
        author = {"name": "Stephen P. Lutar Jr.", "email": "stephen@szlholdings.com"}
        commit = {"authors": [author], "messageHeadline": "ok", "messageBody": message}
        details = dict(title="ok", body="Lambda MIN 0.99", commits=[commit], headRefOid=sha)
        return subprocess.run(
            ["bash", str(SCRIPTS / "check_doctrine.sh")],
            env=dict(self.env, MODE=mode, PATCH_TEXT=patch, SHA=sha, DETAILS=json.dumps(details)),
            capture_output=True, text=True, timeout=10,
        )

    def test_clean_probe_reads_diff_once(self):
        result = self.run_sweep()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual((self.root / "diff_calls").read_text(), "1\n")

    def test_detects_patch_and_commit_body(self):
        for field in ("patch", "message"):
            with self.subTest(field=field):
                self.assertNotEqual(self.run_sweep(**{field: "+Glass Wing"}).returncode, 0)
                self.assertIn("FAIL:Glass Wing", (self.root / "out/doctrine_report.md").read_text())

    def test_unavailable_or_changed_head_fails(self):
        for mode in ("nodiff", "noview", "stale"):
            with self.subTest(mode=mode):
                self.assertNotEqual(self.run_sweep(mode=mode).returncode, 0)
                self.assertIn("UNKNOWN", (self.root / "out/doctrine_report.md").read_text())

    def test_unpinned_step_fails(self):
        self.assertNotEqual(self.run_sweep(patch="+  - uses: actions/checkout@main").returncode, 0)


if __name__ == "__main__":
    unittest.main()
