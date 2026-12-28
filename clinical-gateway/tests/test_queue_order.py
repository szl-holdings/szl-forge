"""Alert membership and priority comparisons use invented examples."""
import hashlib
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import study_queue_order as queue  # noqa: E402


def example(q, score=1.0, urgent=False):
    x = [0.0] * (1 + len(queue.study.NAMES))
    x[0] = 1.0
    x[queue.study.QUEUE] = q
    return queue.study.Row(tuple(x), urgent, score, score >= 0.16, 0)


class AlertOrderTests(unittest.TestCase):
    def test_no_suppression_even_at_full_utilization(self):
        rows = [example(1.0)] * queue.WINDOW
        for method in queue.ORDERS:
            self.assertEqual(queue.order(rows, queue.weights(), method), list(range(queue.WINDOW)))

    def test_critical_fifo_and_cutoff(self):
        rows = [example(0.6), example(0, 0.16, True), example(0.9), example(0.99, 0.15),
                example(0.2, 0.3, True), example(0.6)]
        self.assertEqual(queue.order(rows, queue.weights(), "refit_score"), [1, 4, 2, 0, 5])

    def test_invalid_input_never_causes_a_partial_queue(self):
        for rows in ([], [example(1)] * 101, [example(float("nan"))], [example(0, float("inf"))]):
            with self.assertRaises(ValueError):
                queue.order(rows, queue.weights(), "refit_score")

    def test_relabeling_never_changes_order(self):
        rows = [example(0.1), example(0.5), example(0.9)]
        for method in queue.ORDERS:
            before = queue.order(rows, queue.weights(), method)
            self.assertEqual(before, queue.order([r._replace(y=1) for r in rows], queue.weights(), method))

    def test_new_streams_exclude_fit_and_calibration(self):
        self.assertGreater(queue.FIRST_SEED, max(queue.study.START.values()) + 1000)
        self.assertLess(queue.TRIALS, 1000)

    def test_evidence_counts_and_scope(self):
        folder = queue.WEIGHT_SOURCE.parent
        data = json.loads(queue.WEIGHT_SOURCE.read_bytes())
        raw = (folder / "queue-order-results.json").read_bytes().replace(b"\r\n", b"\n")
        self.assertEqual(hashlib.sha256(raw).hexdigest(),
                         "0af8ff84e10892ae31faa0b95405bd7425df6a3199f12ba75832d8dba1913cdb")
        order = json.loads(raw)
        for report in (data, order):
            for key in ("clinical_use_authorized", "production_promotion_allowed", "live_decisions_modified"):
                self.assertIs(report[key], False)
        self.assertEqual(order["source_sha256"], queue.REPORT_DIGEST)
        self.assertEqual(set(data["test"]), set(queue.study.LANES))
        self.assertEqual(set(order["scenarios"]), set(queue.study.LANES))
        for lane, policies in data["test"].items():
            for metrics in policies.values():
                self.assertEqual(sum(metrics["tp_fp_tn_fn"]), 20000)
            ranked = order["scenarios"][lane]
            self.assertLessEqual(ranked["positive_alerts"], ranked["alerts"])
            for result in ranked["prefix_comparison"].values():
                self.assertEqual(set(result["positive_alerts_reviewed"]), set(queue.ORDERS))
                self.assertLessEqual(max(result["positive_alerts_reviewed"].values()),
                                     min(ranked["positive_alerts"], result["slots_used"]))
        saturated = data["test"][queue.study.SAT]
        self.assertEqual(saturated["published"]["priority_rate"], 1)
        self.assertLess(saturated["candidate"]["priority_rate"], 1)
        self.assertGreater(saturated["candidate"]["miss_rate"], 0)
        self.assertEqual(len(data["saturation_by_utilization"]), 4)

    def test_equal_display_scores_have_distinct_original_decisions(self):
        ref = queue.study.reference
        root = queue.study.ROOT
        kernel = ref.OperationalHealthKernel(root / ref.MODEL_FILE, root / ref.MODEL_RECEIPT_FILE)
        f = dict.fromkeys(queue.study.NAMES, 1)
        f.update(consecutive_failures=0, seconds_since_last_success=0)
        rows = [queue.study.observe(dict(f, queue_utilization=q), kernel, 1)
                for q in (0.41097794919307773, 0.4109779491960777)]
        self.assertEqual([r.score for r in rows], [0.16, 0.16])
        self.assertEqual([r.published_alert for r in rows], [False, True])
        for method in queue.ORDERS:
            self.assertEqual(queue.order(rows, queue.weights(), method), [1])
        self.assertEqual(queue.trial(rows, queue.weights())["missed_by_published_rule"], 1)
        with self.assertRaisesRegex(ValueError, "decision"):
            queue.order([rows[0]._replace(published_alert=None)], queue.weights(), "arrival")
