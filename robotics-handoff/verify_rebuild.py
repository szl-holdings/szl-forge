"""Check reproducibility of an independently rebuilt synthetic handoff model on this host.

No arguments runs training and the independent qualification generator in a fresh
temporary directory and verifies the results. With --output-dir, use the model
and reports already generated in that directory. Integers, schemas, SHA-256
identifiers and evidence classifications must match exactly. Float measurements
and model coefficients tolerate relative error 1e-9 or absolute error 1e-11.
Shift probabilities stored to nine decimals tolerate one final rounding digit.
Model file identities are checked against each directory's own exact JSON bytes.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import tempfile

from cases import SPLIT_SIZES, VARIANTS
from model import FEATURES, load_model

ROOT = Path(__file__).resolve().parent
REL_TOL = 1e-9
ABS_TOL = 1e-11
SHIFT_ROUNDED_ABS_TOL = 1.00001e-9


def require(condition, message):
    if not condition:
        raise ValueError(message)


def compare(reference, rebuilt, location):
    """Compare the entire document including every key, row and sequence position."""
    if type(reference) is float:
        tolerance = SHIFT_ROUNDED_ABS_TOL if location.endswith(".p_supported") else ABS_TOL
        require(type(rebuilt) in (int, float) and math.isfinite(rebuilt)
                and math.isclose(reference, rebuilt, rel_tol=REL_TOL, abs_tol=tolerance),
                f"{location}: expected {reference!r}, got {rebuilt!r}")
    elif isinstance(reference, dict):
        require(isinstance(rebuilt, dict) and set(reference) == set(rebuilt), f"{location}: fields differ")
        for key, value in reference.items():
            compare(value, rebuilt[key], f"{location}.{key}")
    elif isinstance(reference, list):
        require(isinstance(rebuilt, list) and len(reference) == len(rebuilt), f"{location}: list shape differs")
        for idx, (want, got) in enumerate(zip(reference, rebuilt)):
            compare(want, got, f"{location}[{idx}]")
    else:
        require(type(reference) is type(rebuilt) and reference == rebuilt, f"{location}: value differs")


def check_training(report, model, model_digest):
    require(report["model_sha256"] == model_digest, "training report model-file digest mismatch")
    require(list(FEATURES) == model["features"] == report["features"], "feature schema mismatch")
    cells = report["protocol"]["cross_split_normalized_journal_overlap"]
    require(set(cells) == {"train_validation", "train_test", "validation_test"}
            and all(n == 0 for n in cells.values()), "evidence journals overlap across splits")
    require(set(report["splits"]) == set(SPLIT_SIZES), "split names differ")
    for name, groups in SPLIT_SIZES.items():
        split = report["splits"][name]
        require(split["groups"] == groups and split["rows"] == groups * VARIANTS
                and split["positive"] + split["negative"] == split["rows"]
                and sum(split["oracle_states"].values()) == split["rows"],
                f"{name}: split accounting mismatch")
        if name != "train":
            metric = report[name]
            matrix = metric["confusion"]
            require(matrix["tn"] + matrix["fp"] == split["negative"] and
                    matrix["tp"] + matrix["fn"] == split["positive"] and
                    metric["n"] == split["rows"], f"{name}: confusion matrix mismatch")
    require(report["protocol"]["groups"] == sum(SPLIT_SIZES.values()) and
            report["protocol"]["rows"] == sum(SPLIT_SIZES.values()) * VARIANTS, "corpus dimensions differ")
    require(report["fit"]["converged"] and report["fit"]["stop_reason"] == "CONVERGED"
            and report["fit"]["gradient_max_abs"] < 1e-8, "optimizer did not converge")
    require(model["training_examples_sha256"] == report["splits"]["train"]["ordered_examples_sha256"],
            "model and report training corpus digests differ")
    for filename, expected in report["sources_sha256"].items():
        require(hashlib.sha256((ROOT / filename).read_bytes()).hexdigest() == expected,
                f"{filename}: training source drift")


def check_shift(report, model_digest):
    require(report["model_file_sha256"] == model_digest, "shift report model-file digest mismatch")
    require(report["generator_sha256"] == hashlib.sha256((ROOT / "qualify_shift.py").read_bytes()).hexdigest(),
            "shift generator source drift")
    rows = report["cases"]
    require(len(rows) == report["n"] == report["metrics"]["n"] ==
            report["replay_matches_integer_time_oracle"] == report["replay_storage_order_invariants"],
            "shift case count mismatch")
    counts = Counter(row["evidence_state"] for row in rows)
    require(dict(counts) == report["state_counts"], "shift state counts differ")
    families = Counter(row["family"] for row in rows)
    require(all(families[f] == report["cases_per_family"] for f in report["families"])
            and len(families) == len(report["families"]), "shift family counts differ")
    require(len({(r["family"], r["scenario"]) for r in rows}) == len(rows), "duplicate shift case ID")
    require(len({r["sha256"] for r in rows}) == len(rows), "duplicate shift journal digest")
    ambiguous = any(row["p_supported"] == 0.5 for row in rows)
    if not ambiguous:  # Stored probabilities are rounded; consult unrounded totals at an exact tie.
        fp = sum(r["p_supported"] >= 0.5 and r["evidence_state"] != "supported" for r in rows)
        fn = sum(r["p_supported"] < 0.5 and r["evidence_state"] == "supported" for r in rows)
        require((fp, fn, len(rows) - fp - fn) ==
                (report["advisory_false_support_at_0_5"], report["advisory_missed_support_at_0_5"],
                 report["advisory_agreement_at_0_5"]), "shift threshold counts differ")


def verify(directory, mode):
    reference, ref_hash = load_model(ROOT / "model.json")
    candidate, new_hash = load_model(directory / "model.json")
    compare(reference, candidate, "model")
    reports = []
    if mode in ("all", "training"):
        reports.append(("training_report.json", "model_sha256", check_training))
    if mode in ("all", "shift"):
        reports.append(("shift_report.json", "model_file_sha256", check_shift))
    for filename, hash_key, check in reports:
        old = json.loads((ROOT / filename).read_bytes())
        new = json.loads((directory / filename).read_bytes())
        for doc, weights, digest in ((old, reference, ref_hash), (new, candidate, new_hash)):
            if check is check_training:
                check(doc, weights, digest)
            else:
                check(doc, digest)
        # Each file digest already authenticated its own exact model serialization.
        old.pop(hash_key)
        new.pop(hash_key)
        compare(old, new, filename)
    return {"verified": [name for name, _, _ in reports], "reference_model_sha256": ref_hash,
            "rebuilt_model_sha256": new_hash, "relative_tolerance": REL_TOL, "absolute_tolerance": ABS_TOL,
            "rounded_case_probability_absolute_tolerance": SHIFT_ROUNDED_ABS_TOL}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, help="directory containing independently generated artifacts")
    parser.add_argument("--mode", choices=("all", "training", "shift"), default="all")
    args = parser.parse_args()
    try:
        if args.output_dir is not None:
            require(args.output_dir.resolve() != ROOT, "provide an independent output directory")
            result = verify(args.output_dir, args.mode)
        else:
            from qualify_shift import evaluate
            from train import run
            with tempfile.TemporaryDirectory(prefix="szl-handoff-rebuild-") as tmp:
                directory = Path(tmp)
                run(directory)
                if args.mode in ("all", "shift"):
                    shifted = evaluate(model_path=directory / "model.json")
                    (directory / "shift_report.json").write_text(json.dumps(shifted, allow_nan=False))
                result = verify(directory, args.mode)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        parser.exit(1, f"Rebuild verification failed: {exc}\n")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
