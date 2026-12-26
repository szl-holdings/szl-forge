"""Replay the three offline evidence-lab suites in isolated Python processes."""

import argparse
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import unittest


LAB = Path(__file__).resolve().parents[2] / "operational/evidence_lab"
SUITES = {
    "baseline": ("tests", 103),
    "preview": ("operational/tests", 47),
    "risk": ("risk_kernel/tests", 30),
}


def run_suite(name, reports):
    folder, minimum = SUITES[name]
    suite = unittest.TestLoader().discover(str(LAB / folder), pattern="test_*.py")
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    passed = (
        result.wasSuccessful() and result.testsRun >= minimum and not result.skipped
        and not result.expectedFailures and not result.unexpectedSuccesses
    )
    counts = {
        "tests_run": result.testsRun, "failures": len(result.failures),
        "errors": len(result.errors), "skipped": len(result.skipped),
        "expected_failures": len(result.expectedFailures),
        "unexpected_successes": len(result.unexpectedSuccesses), "minimum_required": minimum,
        "model_inference_performed": False,
        "status": "OFFLINE_CONTRACT_PASSED" if passed else "OFFLINE_CONTRACT_FAILED",
    }
    (reports / f"{name}.json").write_text(json.dumps(counts, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(counts))
    return 0 if passed else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path)
    parser.add_argument("--suite", choices=SUITES)
    args = parser.parse_args()
    reports = args.reports.resolve()
    reports.mkdir(parents=True, exist_ok=True)
    if args.suite:
        return run_suite(args.suite, reports)

    spec = importlib.util.spec_from_file_location("evidence_lab_operator", LAB / "frontier.py")
    operator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(operator)
    operator.verify_source()
    results = [
        subprocess.run(
            [sys.executable, "-I", "-B", __file__, str(reports), "--suite", name],
            cwd=LAB, check=False,
        ).returncode for name in SUITES
    ]
    return int(any(results))


if __name__ == "__main__":
    sys.exit(main())
