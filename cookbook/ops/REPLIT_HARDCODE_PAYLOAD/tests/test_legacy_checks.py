# SPDX-License-Identifier: Apache-2.0
"""Offline checks for audit coverage and operator script behavior."""
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


@unittest.skipUnless(shutil.which("bash") and shutil.which("jq"), "bash and jq required")
class LegacyChecks(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.env = dict(os.environ, PAYLOAD_ROOT=str(self.root), OUT_DIR=str(self.root / "out"))
        self.env["PATH"] = str(self.root) + os.pathsep + self.env["PATH"]
        mock = self.root / "gh"
        mock.write_text("""#!/usr/bin/env bash
echo "$*" >> "$PAYLOAD_ROOT/calls"
if [[ $1 == api && $2 == /user ]]; then echo stephenlutar2-hash; exit 0; fi
if [[ $MODE == deny ]]; then exit 1; fi
if [[ $1 == search ]]; then echo '[]'; exit 0; fi
if [[ $1 == pr && $2 == view ]]; then
  if [[ $MODE == blocked ]]; then echo '{"state":"OPEN","isDraft":false,"mergeStateStatus":"BLOCKED"}'; else echo "$SHA"; fi
  exit 0
fi
if [[ $1 == api && $2 == */git/trees/* ]]; then echo "$TREE"; exit 0; fi
exit 99
""", encoding="utf-8")
        mock.chmod(0o755)

    def run_script(self, script, *args, mode="ok"):
        names = ["anatomy_brain.pdf", "anatomy_wires.pdf", "anatomy_full_body.pdf", "hatun_body_graph.pdf"]
        tree = {"truncated": mode == "partial", "tree": [
            {"type": "blob", "path": "docs/anatomy/4-pdfs/" + name} for name in names
        ]}
        return subprocess.run(
            ["bash", str(SCRIPTS / script), *args],
            env=dict(self.env, MODE=mode, TREE=json.dumps(tree), SHA="a" * 40),
            text=True, capture_output=True, timeout=15,
        )

    def test_denied_reads_cannot_clear_defects(self):
        result = self.run_script("check_phd_defects.sh", mode="deny")
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertNotIn("RESOLVED", result.stdout)
        self.assertEqual(set(re.findall(r"^\| D([0-9]+)", result.stdout, re.M)), {str(i) for i in range(1, 19)})

    def test_recursive_pdf_probe(self):
        result = self.run_script("verify_anatomy_pushes.sh")
        self.assertEqual(result.returncode, 0, result.stderr)
        for mode in ("partial", "deny"):
            self.assertEqual(self.run_script("verify_anatomy_pushes.sh", mode=mode).returncode, 1)

    def test_wave_one_preview_and_blocked_candidates_do_not_write(self):
        args = ["--i-am-the-operator", "--wave"]
        self.assertEqual(self.run_script("merge_wave.sh", *args, "1").returncode, 0)
        self.assertEqual(self.run_script("merge_wave.sh", *args, "1", "--execute").returncode, 1)
        self.assertEqual(self.run_script("merge_wave.sh", *args, "3", "--execute", mode="blocked").returncode, 1)
        calls = (self.root / "calls").read_text()
        self.assertIn("search prs", calls)
        self.assertNotIn("pr merge", calls)
        self.assertNotIn("pr ready", calls)


if __name__ == "__main__":
    unittest.main()
