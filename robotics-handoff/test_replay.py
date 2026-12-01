"""Regression and counterfactual tests for what a bounded record can establish."""
import copy
import json
import unittest
from pathlib import Path

from replay import moment, read_report, summarize

ROOT = Path(__file__).resolve().parent


def fixture(name="intact"):
    return json.loads((ROOT / "fixtures" / (name + ".json")).read_bytes())


class HandoffReplayTests(unittest.TestCase):
    def test_fixture_pair_changes_only_command_coverage(self):
        intact, gap = fixture(), fixture("gap")
        patch = copy.deepcopy(intact)
        patch["case"] = "gap"
        declaration = gap["command_audit"]["gaps"][0]
        left, right = (moment(declaration[key]) for key in ("start", "end"))
        patch["command_audit"]["events"] = [
            row for row in intact["command_audit"]["events"] if not left <= moment(row["at"]) < right]
        patch["command_audit"]["gaps"] = [declaration]
        self.assertEqual(patch, gap)

    def test_intact_has_linked_receipt(self):
        result = summarize(fixture())
        self.assertEqual(result["first_remote_issue"]["state"], "supported")
        evidence = result["first_remote_issue"]["command"]
        self.assertEqual((evidence["id"], evidence["receipt_ack_at"]), ("req-107", "2026-11-30T12:00:02.180Z"))

    def test_later_ack_does_not_fill_gap(self):
        result = summarize(fixture("gap"))
        self.assertEqual(result["handoff"], summarize(fixture())["handoff"])
        self.assertEqual(result["first_remote_issue"]["state"], "indeterminate")
        self.assertIsNone(result["first_remote_issue"]["command"])
        self.assertEqual(result["earliest_visible_remote_issue"]["id"], "req-108")

    def test_a_gap_before_handoff_is_irrelevant(self):
        item = fixture()
        item["command_audit"]["gaps"] = [{"start": "2026-11-30T12:00:01.900Z", "end": "2026-11-30T12:00:02.000Z"}]
        self.assertEqual(summarize(item)["first_remote_issue"]["state"], "supported")

    def test_a_gap_after_the_first_issue_is_irrelevant(self):
        item = fixture()
        item["command_audit"]["gaps"] = [{"start": "2026-11-30T12:00:02.200Z", "end": "2026-11-30T12:00:02.300Z"}]
        self.assertEqual(summarize(item)["first_remote_issue"]["state"], "supported")

    def test_no_remote_issues_in_continuously_covered_window(self):
        item = fixture()
        item["command_audit"]["events"] = []
        self.assertEqual(summarize(item)["first_remote_issue"]["state"], "none_recorded")

    def test_empty_gapped_log_preserves_uncertainty(self):
        item = fixture("gap")
        item["command_audit"]["events"] = []
        self.assertEqual(summarize(item)["first_remote_issue"]["state"], "indeterminate")

    def test_same_time_commands_have_no_defined_order(self):
        item = fixture()
        other = dict(item["command_audit"]["events"][0], id="another-issue")
        item["command_audit"]["events"].append(other)
        self.assertEqual(summarize(item)["first_remote_issue"]["reason"], "ambiguous_timestamp_order")

    def test_ack_must_match_request_and_receiver(self):
        item = fixture()
        item["command_audit"]["events"][1]["source"] = "unrelated-receiver"
        evidence = summarize(item)["first_remote_issue"]["command"]
        self.assertEqual(evidence["id"], "req-107")
        self.assertIsNone(evidence["receipt_ack_at"])

    def test_rejects_event_inside_gap(self):
        item = fixture()
        item["command_audit"]["gaps"] = fixture("gap")["command_audit"]["gaps"]
        with self.assertRaises(ValueError):
            summarize(item)

    def test_unordered_storage_preserves_timeline(self):
        item = fixture()
        item["command_audit"]["events"].reverse()
        self.assertEqual(summarize(item), summarize(fixture()))

    def test_case_label_has_no_effect_on_findings(self):
        item = fixture("gap")
        item["case"] = "intact"
        self.assertEqual(summarize(item)["first_remote_issue"]["state"], "indeterminate")

    def test_replayed_bytes_match_saved_results(self):
        expected = json.loads((ROOT / "expected-results.json").read_bytes())
        self.assertEqual(expected, [read_report(ROOT / "fixtures" / (name + ".json")) for name in ("intact", "gap")])


if __name__ == "__main__":
    unittest.main()
