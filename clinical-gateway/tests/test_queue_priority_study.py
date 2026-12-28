"""Offline contracts for the queue experiment, independent of the validation seeds."""
import math
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import study_queue_priority as study  # noqa: E402


def row(q, y, urgent=False):
    x = [1.0] * (len(study.NAMES) + 1)
    x[study.QUEUE] = q
    return study.Row(tuple(x), urgent, q, q >= 0.16, y)


class QueueStudyTest(unittest.TestCase):
    def test_no_seed_reuse(self):
        seeds = [study.seed(s, lane, i) for s, n in study.SEEDS.items()
                 for lane in study.LANES for i in range(n)]
        self.assertEqual(len(seeds), len(set(seeds)))
        self.assertTrue(all(s > 27105 for s in seeds))
        with self.assertRaises(ValueError):
            study.seed("calibrate", study.SAT, study.SEEDS["calibrate"])

    def test_urgent_and_inclusive_threshold(self):
        weights = [0.0] * (len(study.NAMES) + 1)
        weights[study.QUEUE] = 1.0
        rule = study.Rule(tuple(weights), 0.5)
        self.assertTrue(study.priority(row(0, 0, True), rule))
        self.assertTrue(study.priority(row(0.5, 0), rule))
        self.assertFalse(study.priority(row(math.nextafter(0.5, 0), 1), rule))

    def test_confusion_order_and_missing_classes(self):
        rows = [row(1, 1), row(1, 0), row(1, 0), row(0, 0)]
        self.assertEqual(study.counts(rows, lambda r: r.score > 0.5), (1, 2, 1, 0))
        with self.assertRaises(ValueError):
            study.metrics((0, 1, 1, 0))

    def test_no_default_when_all_rows_are_urgent(self):
        rows = [row(q, y, True) for q in (0.6, 0.8, 0.95, 1.0) for y in (0, 1) for _ in range(100)]
        with self.assertRaisesRegex(ValueError, "no feasible"):
            study.select(dict.fromkeys(study.LANES, rows), (1.0,) * len(rows[0].x))

    def test_no_hidden_cutoff_for_small_groups(self):
        with self.assertRaisesRegex(ValueError, "support"):
            study.threshold({"small": [row(1, 1)]}, lambda r: r.score)

    def test_missing_inputs_are_fatal(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError):
                study.verify_inputs(Path(directory))

    def test_solver_pivots_and_rejects_singular_system(self):
        self.assertEqual(study.solve([[0.0, 1.0], [1.0, 0.0]], [1.0, 2.0]), [2.0, 1.0])
        with self.assertRaises(ValueError):
            study.solve([[0.0]], [1.0])

    def test_hard_limit_for_collapsed_workload(self):
        point = study.summarize([(10, 8, 0, 0)] * 4)
        self.assertEqual(point["seed_interval_95"]["priority_rate"], [1.0, 1.0])
        self.assertEqual(point["false_positive_rate"], 1.0)

    def test_queue_and_time_monotone_with_no_automatic_full_queue(self):
        w = [0.0] * (len(study.NAMES) + 1)
        w[study.QUEUE] = w[study.AGE] = 1.0
        rule = study.Rule(tuple(w), 0.24, 0.2, 0.25)
        previous = [-math.inf] * 11
        for age in range(11):
            values = []
            for load in range(11):
                example = row(load / 10, 0)
                x = list(example.x)
                x[study.AGE] = age / 10
                example = example._replace(x=tuple(x))
                values.append(study.rank(example, rule))
                self.assertGreaterEqual(values[-1], previous[load])
                if load == 10:
                    self.assertEqual(study.priority(example, rule), age > 0)
            self.assertEqual(sorted(values), values)
            previous = values

    def test_basis_ignores_synthetic_outcome_and_incumbent_score(self):
        rule = study.Rule((1.0,) * (len(study.NAMES) + 1), 10.0, 0.2, 0.5)
        first = row(0.75, 0)
        self.assertEqual(study.rank(first, rule), study.rank(first._replace(y=1, score=0.0), rule))

    def test_insufficient_band_support_cannot_disappear(self):
        rows = [row(0.6, y) for y in (0, 1) for _ in range(100)]
        with self.assertRaisesRegex(ValueError, "support"):
            study.select(dict.fromkeys(study.LANES, rows), (1.0,) * len(rows[0].x))
