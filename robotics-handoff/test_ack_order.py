from copy import deepcopy
from hashlib import sha1, sha256
import inspect
import json
import unittest

import qualify_ack_order as audit


class AckOrderTests(unittest.TestCase):
    def test_role_matching_and_tied_reversed_or_absent_endpoints(self):
        record = json.loads((audit.ROOT / "fixtures" / "intact.json").read_bytes())
        issued_1, ack_1, issued_2, ack_2 = record["command_audit"]["events"]
        ack_1["at"] = issued_1["at"]
        ack_2["at"] = ack_1["at"]
        extra_issue = {**issued_1, "id": "extra"}
        other_source = {**issued_1, "id": "other-source", "source": "diagnostics"}
        unmatched_ack = {**ack_1, "id": "other-source"}
        wrong_receiver = {**ack_1, "id": "extra", "source": "another-receiver"}
        record["command_audit"]["events"] += [extra_issue, other_source, unmatched_ack, wrong_receiver]
        counts, ties = audit.pair_counts(record)
        self.assertEqual((counts["matched_pairs"], counts["same_millisecond"], counts["ack_earlier"]), (2, 1, 1))
        self.assertEqual((counts["issue_without_matching_ack"], counts["ack_without_matching_issue"]), (1, 1))
        self.assertEqual(ties, [issued_1["id"]])

    def test_report_rebuild_and_corpus_binding(self):
        frozen = json.loads((audit.ROOT / "shift_report.json").read_bytes())
        observed = audit.evaluate(frozen)
        self.assertEqual(audit.encoded(observed), (audit.ROOT / "ack_order_report.json").read_bytes())
        frozen["model_file_sha256"] = "unrelated-model"
        self.assertEqual(audit.evaluate(frozen), observed)
        tampered = deepcopy(frozen)
        tampered["cases"][0]["sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "scenario mismatch"):
            audit.evaluate(tampered)
        frozen["generated_input_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "corpus mismatch"):
            audit.evaluate(frozen)

    def test_exact_upstream_fragment_and_license_files(self):
        manifest = json.loads((audit.ORDER / "source.json").read_text())
        fragment = inspect.getsource(audit.seq_strictly_increasing).encode("utf-8")
        self.assertEqual(sha256(fragment).hexdigest(), manifest["fragment_sha256"])
        self.assertEqual(sha256((audit.ORDER / manifest["local_file"]).read_bytes()).hexdigest(),
                         manifest["local_file_sha256"])
        for item in manifest["attribution"]:
            raw = (audit.ORDER / item["file"]).read_bytes()
            self.assertEqual(sha256(raw).hexdigest(), item["sha256"])
            self.assertEqual(sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest(),
                             item["upstream_blob"])


if __name__ == "__main__":
    unittest.main()
