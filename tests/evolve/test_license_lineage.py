"""Offline controls for typed model card fields. No Hub requests."""
import unittest

from szl_evolve.card_lint import lint


def issues(license_yaml, base="Qwen/Qwen2.5-Coder-3B-Instruct", note=""):
    card = f"---\nlicense: {license_yaml}\nbase_model: {base}\n---\n{note}\n"
    return {f["code"] for f in lint(card)["findings"]}


class LicenseChecks(unittest.TestCase):
    def test_qwen_list_keeps_restriction(self):
        self.assertIn("CL005", issues("[apache-2.0, mit]"))

    def test_restricted_base_in_array(self):
        self.assertIn("CL005", issues("apache-2.0", "[a/b, ' Qwen/Qwen2.5-Coder-3B-Instruct ']"))

    def test_other_in_array_needs_evidence(self):
        self.assertIn("CL003", issues("[other, apache-2.0]"))

    def test_other_with_name_is_supported(self):
        codes = issues("other\nlicense_name: qwen-research")
        self.assertFalse({"CL003", "CL005", "CL013"} & codes)

    def test_nemotron_does_not_use_generic_notice_as_evidence(self):
        codes = issues("apache-2.0", "nvidia/Nemotron-Mini-4B-Instruct", "NOTICE of maintenance")
        self.assertIn("CL006", codes)
        self.assertIn("CL014", codes)

    def test_nemotron_license_name_without_body_notice(self):
        codes = issues("other\nlicense_name: nvidia-open-model-license",
                       "nvidia/Nemotron-Mini-4B-Instruct")
        self.assertIn("CL006", codes)
        self.assertFalse({"CL003", "CL014"} & codes)

    def test_explicit_nvidia_notice(self):
        codes = issues("other\nlicense_name: nvidia-open-model-license",
                       "nvidia/Nemotron-Mini-4B-Instruct", "NVIDIA Open Model License")
        self.assertFalse({"CL003", "CL006", "CL014"} & codes)

    def test_community_notice_still_requires_conflict_review(self):
        codes = issues("other\nlicense_name: nvidia-open-model-license",
                       "nvidia/Nemotron-Mini-4B-Instruct", "NVIDIA Community Model License")
        self.assertNotIn("CL006", codes)
        self.assertIn("CL016", codes)

    def test_open_notice_still_requires_conflict_review(self):
        self.assertIn("CL016", issues("other", "nvidia/Nemotron-Mini-4B-Instruct",
                                      "NVIDIA Open Model License"))

    def test_unrelated_nvidia_family_no_automatic_conflict(self):
        self.assertNotIn("CL014", issues("apache-2.0", "nvidia/other-family"))

    def test_bad_base_shapes_fail_without_exceptions(self):
        for value in ("42", "{id: a/b}", "['nvidia/x', null]", "'   '"):
            with self.subTest(value=value):
                self.assertIn("CL015", issues("mit", value))

    def test_bad_license_shapes_fail_without_exceptions(self):
        for value in ("42", "{id: mit}", "[mit, null]", "'   '"):
            with self.subTest(value=value):
                self.assertIn("CL013", issues(value))

    def test_invalid_tags_are_reported(self):
        self.assertIn("CL017", issues("mit\ntags: 14"))

    def test_repo_slug_is_not_a_metric(self):
        self.assertNotIn("CL021", issues("mit", note="org/abstain-retrain-1.5b"))
        self.assertIn("CL021", issues("mit", note="abstained 0.5"))

    def test_compound_metric_labels_still_need_a_sample_size(self):
        for label in ("test-accuracy: 0.85", "accuracy/pass@1: 0.7",
                      "precision/accuracy 0.85", "score/100: 87"):
            with self.subTest(label=label):
                self.assertIn("CL021", issues("mit", note=label))
                self.assertNotIn("CL021", issues("mit", note=f"{label} (n=120)"))

    def test_repo_reference_does_not_hide_an_adjacent_metric(self):
        slug = "https://huggingface.co/org/abstain-retrain-1.5b"
        self.assertNotIn("CL021", issues("mit", note=slug))
        self.assertIn("CL021", issues("mit", note=f"{slug} test-accuracy: 0.85"))
        self.assertNotIn("CL021", issues("mit", note="Based on org/score-adapter-v2."))

    def test_mixed_bad_field_still_detects_conflict(self):
        codes = issues("[null, ' APACHE-2.0 ']", "[null, Qwen/Qwen2.5-3B]")
        self.assertTrue({"CL005", "CL013", "CL015"} <= codes)


if __name__ == "__main__":
    unittest.main()
