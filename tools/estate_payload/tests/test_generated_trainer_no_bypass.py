# SPDX-License-Identifier: Apache-2.0
"""Regression: generated frontier trainers hold before any access and keep no owner-confirmation bypass.

confirmed_by_owner, --confirm-binding and SZL_CONFIRM_BINDINGS must never grant training authority.
Every generated trainer must call the admission hold as the first statement of main() and exit 3.
"""
import ast
import os
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
TRAINERS = sorted(ROOT.glob("frontier/*/train_candidate.py"))
EXPECTED = {
    "brain-navigator-r2-candidate-20261001",
    "qwen35-receiptagent-v2",
    "qwen35-receiptagent-v3",
    "szl-triage-qwen3-5-0-8b-lora-candidate-20261001",
    "szl-triage-qwen3-5-0-8b-lora-study5-candidate-20261001",
    "willay-candidate-20261001",
}


def _main_func(tree):
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "main":
            return node
    raise AssertionError("no main()")


class GeneratedTrainerNoBypassTests(unittest.TestCase):
    def test_all_six_generated_trainers_present(self):
        self.assertEqual({p.parent.name for p in TRAINERS}, EXPECTED)

    def test_hold_is_first_statement_of_main(self):
        for path in TRAINERS:
            with self.subTest(trainer=path.parent.name):
                main = _main_func(ast.parse(path.read_text(encoding="utf-8")))
                body = [n for n in main.body if not (isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant))]
                first = body[0]
                self.assertIsInstance(first, ast.Expr)
                self.assertIsInstance(first.value, ast.Call)
                self.assertEqual(getattr(first.value.func, "id", None), "_szl_hold_before_any_access")

    def test_no_owner_confirmation_authority_in_code(self):
        for path in TRAINERS:
            with self.subTest(trainer=path.parent.name):
                tree = ast.parse(path.read_text(encoding="utf-8"))
                for node in ast.walk(tree):
                    if isinstance(node, ast.Attribute) and node.attr == "confirm_binding":
                        self.fail(f"{path}: args.confirm_binding is still read")
                    if isinstance(node, ast.Constant) and node.value == "confirmed_by_owner":
                        self.fail(f"{path}: confirmed_by_owner is still read as authority")

    def test_bypass_inputs_still_exit_hold_3(self):
        env = dict(os.environ, SZL_CONFIRM_BINDINGS="1", PYTHONDONTWRITEBYTECODE="1")
        for path in TRAINERS:
            for argv in (["--full", "--confirm-binding"], ["--smoke"], ["--full", "--confirm-binding", "--allow-cpu"]):
                for opt in ([], ["-O"]):
                    with self.subTest(trainer=path.parent.name, argv=argv, opt=opt):
                        proc = subprocess.run(
                            [sys.executable, *opt, str(path), *argv],
                            cwd=str(path.parent), env=env, capture_output=True, text=True, timeout=120,
                        )
                        self.assertEqual(proc.returncode, 3, proc.stderr[-400:])
                        self.assertIn("HOLD_PER_CANDIDATE_REVIEW_NOT_WIRED", proc.stderr)

    def test_readmes_do_not_advertise_confirm_binding(self):
        for path in TRAINERS:
            readme = path.parent / "README.md"
            if readme.is_file():
                with self.subTest(readme=str(readme)):
                    self.assertNotIn("--confirm-binding", readme.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
