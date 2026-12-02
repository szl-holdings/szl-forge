"""Fail-closed A11OY-MINI current Hub evidence, distinct from historical GGUF."""
import copy
import importlib.util
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "a11oy_mini_card_evidence",
    ROOT / "tools" / "validate_a11oy_mini_hub_reconciliation.py",
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
FIXTURE = ROOT / "publishing" / "a11oy-mini-hub-reconciliation.v1.json"


class CurrentHubReconciliation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = json.loads(FIXTURE.read_text(encoding="utf-8"))

    def test_observed_discrepancy_stays_hold(self):
        self.assertEqual(module.validate(self.source), [])
        report = module.summarize(self.source)
        self.assertEqual(report["state"], "HOLD")
        self.assertFalse(report["production_approved"])
        self.assertEqual(report["external_effect"], "NONE")
        self.assertIn("ROOT_CARD_UNDERREPORTS_NESTED_ADAPTER", report["findings"])

    def test_rejects_tampered_well_formed_pinned_identity(self):
        cases = (
            ("hub", "revision", "0" * 40, "HUB_REVISION_PIN_MISMATCH"),
            ("current_artifact", "hub_lfs_sha256", "0" * 64, "ADAPTER_DIGEST_PIN_MISMATCH"),
            ("current_artifact", "size_bytes", 4331745, "ADAPTER_SIZE_PIN_MISMATCH"),
        )
        for section, field, wrong, code in cases:
            with self.subTest(field=field):
                d = copy.deepcopy(self.source)
                d[section][field] = wrong
                self.assertIn(code, module.validate(d))
                report = module.summarize(d)
                self.assertEqual(report["state"], "UNAVAILABLE")
                self.assertFalse(report["production_approved"])
                self.assertEqual(report["external_effect"], "NONE")

    def test_exact_pins_keep_hold_without_production_approval(self):
        self.assertEqual(module.validate(self.source), [])
        report = module.summarize(self.source)
        self.assertEqual(report["state"], "HOLD")
        self.assertEqual(report["hub_revision"], module.PINNED_HUB_REVISION)
        self.assertFalse(report["production_approved"])
        self.assertEqual(report["external_effect"], "NONE")

    def test_missing_adapter_identity_fails_closed(self):
        d = copy.deepcopy(self.source)
        d["current_artifact"]["path"] = ""
        d["current_artifact"]["hub_lfs_sha256"] = ""
        self.assertIn("ADAPTER_PATH_UNAVAILABLE", module.validate(d))
        self.assertEqual(module.summarize(d)["state"], "UNAVAILABLE")

    def test_shipping_and_gpu_claims_are_not_inferred_from_files(self):
        d = copy.deepcopy(self.source)
        d["admission"]["portal_shipping"] = "SHIPPING"
        d["admission"]["live_gpu_inference_verified"] = True
        self.assertEqual(module.summarize(d)["state"], "UNAVAILABLE")
        self.assertFalse(module.summarize(d)["production_approved"])

    def test_cannot_supersede_hub_card_without_publisher(self):
        d = copy.deepcopy(self.source)
        d["source_owner"]["card_supersession"] = "APPROVED"
        self.assertIn("UNAUTHORIZED_CARD_SUPERSESSION", module.validate(d))

    def test_no_writer_granted_by_historical_source_card(self):
        d = copy.deepcopy(self.source)
        d["source_owner"]["current_hub_writable_from_this_path"] = True
        self.assertIn("UNAUTHORIZED_PUBLISHER_EFFECT", module.validate(d))


if __name__ == "__main__":
    unittest.main()
