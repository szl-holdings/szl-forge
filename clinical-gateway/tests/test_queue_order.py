"""Alert membership and priority comparisons use invented examples."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import study_queue_order as queue  # noqa: E402


def example(q, score=1.0, urgent=False):
    x = [0.0] * (1 + len(queue.study.NAMES))
    x[0] = 1.0
    x[queue.study.QUEUE] = q
    return queue.study.Row(tuple(x), urgent, score, 0)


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
