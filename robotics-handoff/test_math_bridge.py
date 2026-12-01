import copy
import hashlib
import json
import math
from pathlib import Path
import unittest

from math_bridge import holdout_metrics, review_receipt
from vendor.szl_evidence_core.chain import UnifiedReceiptChain


class HandoffMathTests(unittest.TestCase):
    record = {"events": [], "clock": "simulation"}
    summary = {"first_request": "indeterminate"}
    model = b'{"bias": 0.2, "weights": [1.0]}'

    def receipt(self, **kw):
        return review_receipt(self.record, self.summary, 0.25, model_bytes=self.model, **kw)

    def test_unsigned_chain_and_exact_digest(self):
        a, b = self.receipt(), self.receipt()
        self.assertEqual(a, b)
        self.assertEqual(a["trust"], "UNSIGNED_HONEST")
        self.assertEqual(a["model_file_sha256"], hashlib.sha256(self.model).hexdigest())
        self.assertIsNone(a["input_file_sha256"])
        self.assertFalse(a["execution_authorized"])
        ok, depth, _ = UnifiedReceiptChain.verify_json(
            json.dumps(a["chain"]), expected_head=a["receipt_digest"], expected_depth=2)
        self.assertTrue(ok)
        self.assertEqual(depth, 2)
        tampered = copy.deepcopy(a["chain"])
        tampered["records"][-1]["attrs"]["probability"] = 0.99
        self.assertFalse(UnifiedReceiptChain.verify_json(json.dumps(tampered))[0])

    def test_normalization_and_file_bytes_have_distinct_meanings(self):
        raw = b'{ "events": [], "clock":"simulation" }'
        a, b = self.receipt(), self.receipt(raw_input=raw)
        self.assertEqual(b["input_file_sha256"], hashlib.sha256(raw).hexdigest())
        self.assertEqual(a["input_canonical_sha256"], b["input_canonical_sha256"])
        self.assertNotEqual(a["receipt_digest"], b["receipt_digest"])
        with self.assertRaises(ValueError):
            self.receipt(raw_input=b'{"clock":"other"}')
        with self.assertRaises(ValueError):
            self.receipt(raw_input=b'{"events":[],"clock":1,"clock":"simulation"}')

    def test_receipt_changes_for_model_summary_or_probability(self):
        baseline = self.receipt()["receipt_digest"]
        for model, summary, probability in [
            (b'{"w":1}', self.summary, 0.25),
            (self.model, {"state":"supported"}, 0.25),
            (self.model, self.summary, 0.75),
        ]:
            result = review_receipt(self.record, summary, probability, model_bytes=model)
            self.assertNotEqual(result["receipt_digest"], baseline)
        for probability in [True, float("nan"), 1.1]:
            with self.assertRaises(ValueError):
                review_receipt(self.record, self.summary, probability, model_bytes=self.model)

    def test_metrics_and_one_class_population(self):
        q = holdout_metrics([0.25, 0.75], [0, 1])
        self.assertAlmostEqual(q["brier"], 0.0625)
        self.assertAlmostEqual(q["log_loss"], -math.log(0.75))
        self.assertAlmostEqual(q["ece"], 0.25)
        self.assertEqual(q["auroc"], 1.0)
        self.assertEqual(q["selective_positive_claims"]["coverage"], 0.5)
        self.assertEqual(q["selective_positive_claims"]["selective_error_rate"], 0)
        one = holdout_metrics([0.1, 0.2], [0, 0])
        self.assertIsNone(one["auroc"])
        self.assertIsNone(one["selective_positive_claims"]["selective_error_rate"])
        for ps, ys in [([], []), ([0.5], [True]), ([0.4,0.5],[1])]:
            with self.assertRaises(ValueError):
                holdout_metrics(ps, ys)

    def test_pinned_sources(self):
        root = Path(__file__).parent / "vendor"
        for row in json.loads((root / "szl_math_sources.json").read_bytes()):
            self.assertEqual(hashlib.sha256((root/row["file"]).read_bytes()).hexdigest(), row["sha256"])


if __name__ == "__main__":
    unittest.main()
