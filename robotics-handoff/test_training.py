"""Model identity, partitioning, feature isolation and integration tests."""
import copy
import hashlib
import json
import math
import tempfile
import unittest
from pathlib import Path

import model
from cases import SPLIT_SIZES, VARIANTS, records, split_ids
from replay import summarize


ROOT = Path(__file__).resolve().parent


class TrainingTests(unittest.TestCase):
    def test_groups_and_variants(self):
        partitions = split_ids()
        all_groups = [group for group_list in partitions.values() for group in group_list]
        self.assertEqual(len(all_groups), len(set(all_groups)))
        self.assertEqual({key: len(ids) for key, ids in partitions.items()}, SPLIT_SIZES)
        group = list(records(all_groups[0]))
        self.assertEqual(len(group), VARIANTS)
        self.assertEqual(len({case["window"]["start"] for case in group}), 1)
        self.assertEqual(len({case["remote_source"] for case in group}), 1)
        self.assertTrue(all(summarize(case)["synthetic"] for case in group))

    def test_features_exclude_identifiers_label_request_names_and_event_order(self):
        original = json.loads((ROOT / "fixtures/intact.json").read_text())
        changed = copy.deepcopy(original)
        changed["case"] = "indeterminate"
        changed["first_remote_issue"] = {"state": "indeterminate"}
        for event in changed["command_audit"]["events"]:
            event["id"] = "redacted-" + event["id"]
            if event["kind"] == "issued":
                event["request"] = "GET_VERSION"
        changed["command_audit"]["events"].reverse()
        self.assertEqual(model.features(original), model.features(changed))
        self.assertEqual(model.predict(original), model.predict(changed))

    def test_multiple_gap_duration_is_reproducible(self):
        # Four disjoint intervals distinguish naive and compensated float summation.
        record = list(records(5))[7]
        vector = model.features(record)
        blind_fraction = vector[model.FEATURES.index("total_blind_time_fraction")]
        self.assertEqual(blind_fraction, 0.19064715914190827)

    def test_report_binds_current_model_and_sources(self):
        report = json.loads((ROOT / "training_report.json").read_text())
        self.assertEqual(report["model_sha256"], model.model_sha256())
        for name, digest in report["sources_sha256"].items():
            self.assertEqual(hashlib.sha256((ROOT / name).read_bytes()).hexdigest(), digest, name)
        self.assertEqual(report["features"], list(model.FEATURES))
        self.assertTrue(report["fit"]["converged"])
        self.assertTrue(all(n == 0 for n in report["protocol"]["cross_split_normalized_journal_overlap"].values()))
        test = report["test"]
        self.assertEqual(sum(test["confusion"].values()), SPLIT_SIZES["test"] * VARIANTS)
        self.assertLess(test["brier"], min(b["brier"] for b in report["test_baselines"].values()))

    def test_fixture_outputs_and_hash(self):
        fixtures = {}
        for name in ("intact", "gap"):
            record = json.loads((ROOT / "fixtures" / (name + ".json")).read_text())
            probability, digest = model.predict_with_identity(record)
            fixtures[name] = probability
            self.assertEqual(digest, model.model_sha256())
            self.assertTrue(math.isfinite(probability) and 0 <= probability <= 1)
        self.assertGreater(fixtures["intact"], 0.5)
        self.assertLess(fixtures["gap"], 0.5)

    def test_rejects_mutated_model_schema_or_nan(self):
        weights = json.loads(model.MODEL_PATH.read_text())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "weights.json"
            weights["weights"][0] = float("nan")
            path.write_text(json.dumps(weights))
            with self.assertRaises(model.ModelUnavailable):
                model.load_model(path)
            weights["weights"][0] = 0
            weights["features"] = list(reversed(weights["features"]))
            path.write_text(json.dumps(weights))
            with self.assertRaises(model.ModelUnavailable):
                model.load_model(path)


if __name__ == "__main__":
    unittest.main()
