"""Credential-free regression tests; extract only source functions, never import the operator."""
import argparse
import ast
import re
import unittest
from pathlib import Path
from unittest.mock import patch

BASE = Path(__file__).resolve().parents[1]
OP = ast.parse((BASE / "szl_payload_v4.py").read_text(encoding="utf-8"))
TRAIN = ast.parse((BASE / "kit" / "train_candidate.py").read_text(encoding="utf-8"))
LIB = ast.parse((BASE / "kit" / "candidate_lib.py").read_text(encoding="utf-8"))


def function(tree, name):
    return next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)


def extracted(tree, names, ns):
    module = ast.Module(body=[function(tree, n) for n in names], type_ignores=[])
    exec(compile(module, "<offline extracted source>", "exec"), ns)
    return ns


def forbidden(*args, **kwargs):
    raise AssertionError("legacy admission performed forbidden work")


class LegacyAdmissionHold(unittest.TestCase):
    def test_both_modes_and_manual_flags_refused(self):
        class Lib:
            load_candidate = staticmethod(forbidden)
        ns = extracted(TRAIN, ["require_training_admission", "main"], {"argparse": argparse, "lib": Lib})
        for args in (["--smoke"], ["--full"], ["--smoke", "--confirm-binding"], ["--full", "--confirm-binding", "--allow-cpu"]):
            with self.subTest(args=args), patch("sys.argv", ["train_candidate.py", *args]):
                with self.assertRaises(SystemExit) as raised:
                    ns["main"]()
                self.assertEqual(raised.exception.code, 3)

    def test_operator_does_not_probe_interpreter_or_run_steps(self):
        ns = extracted(OP, ["train_lane"], {"find_train_python": forbidden, "run_step": forbidden, "CONFIRM": True})
        for mode in ["smoke", "full", "off", "invalid"]:
            for binding in ["BOUND_LOCAL", "BOUND_IN_REPO", "PROPOSED_LOCAL", "UNBOUND"]:
                ns["TRAIN_MODE"] = mode
                result = ns["train_lane"]([{"candidate": "synthetic", "binding": binding, "confirmed_by_owner": True}])
                expected = "TRAIN_MODE_OFF" if mode == "off" else "HOLD_PER_CANDIDATE_REVIEW_NOT_WIRED"
                self.assertEqual(result[0]["outcome"], expected)

    def test_heuristic_binding_is_a_proposal(self):
        fn = function(OP, "gen_candidate")
        candidate_dict = next(n for n in ast.walk(fn) if isinstance(n, ast.Dict) and any(isinstance(k, ast.Constant) and k.value == "binding_mode" for k in n.keys))
        result = eval(compile(ast.Expression(candidate_dict), "<offline>", "eval"),
                      {"bound": {"files": {}, "alternatives": []}})
        self.assertEqual(result["binding_status"], "PROPOSED_LOCAL")
        self.assertEqual(result["rights"], "UNVERIFIED")
        self.assertIs(result["confirmed_by_owner"], False)

    def test_generated_manifest_always_holds(self):
        fn = function(OP, "gen_candidate")
        val = next(v for n in ast.walk(fn) if isinstance(n, ast.Dict)
                   for k, v in zip(n.keys, n.values)
                   if isinstance(k, ast.Constant) and k.value == "training_admission")
        self.assertEqual(ast.literal_eval(val), {"state":"HOLD", "reason":"PER_CANDIDATE_REVIEW_NOT_WIRED"})

    def test_invalid_digest_precedes_path_access(self):
        ns = extracted(LIB, ["curriculum_files"], {"re": re, "Path": forbidden})
        for value in (None, "", "bad", "0"*63, "A"*64, 42):
            with self.subTest(value=value), self.assertRaisesRegex(SystemExit, "missing or invalid pinned sha256"):
                ns["curriculum_files"]({"training_data":{"binding_status":"BOUND_IN_REPO","files":{"train":{"path":"never-read", "sha256":value}}}})

if __name__ == "__main__":
    unittest.main()
