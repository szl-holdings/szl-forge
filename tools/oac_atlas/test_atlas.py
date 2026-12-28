# SPDX-License-Identifier: Apache-2.0
"""Check every rendered sample against the receipt-verified offline v2 kernel."""
import importlib.util
import json
from pathlib import Path
import shutil
import tempfile
import unittest

HERE = Path(__file__).resolve().parent


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


build = load("atlas_build", HERE / "build.py")


class AtlasTests(unittest.TestCase):
    def test_all_exported_samples_match_the_verified_scorer(self):
        html = build.build().decode()
        self.assertLess(len(html.encode()), 65536)
        self.assertIn("connect-src 'none'", html)
        for token in ("<script src=", "fetch(", "WebSocket(", "localStorage", "__OAC_DATA__"):
            self.assertNotIn(token, html)
        data = json.loads(html.split('id="data" type="application/json">', 1)[1].split("</script>", 1)[0])
        self.assertIs(data["synthetic"], True)
        self.assertIs(data["clinical_use_authorized"], False)
        self.assertIs(data["production_promotion_allowed"], False)
        self.assertEqual(data["hashes"], build.HASHES)
        module = load("verified_reference", build.SOURCE / "ops_health.py")
        reference = module.OpsHealthKernel(build.SOURCE / "model.json", build.SOURCE / "artifact_receipt.json")
        self.assertEqual(len(data["cases"]), 4)
        for s, case in enumerate(data["cases"]):
            self.assertEqual(len(case["scores"]), 441)
            self.assertEqual(len(case["labels"]), 441)
            for i in range(441):
                failures, q = divmod(i, 21)
                features = dict(queue_utilization=q / 20, consecutive_failures=failures,
                                listener_running=int(s != 3), tls_enabled=int(s != 2),
                                seconds_since_last_success=86400 if s == 1 else 0,
                                peer_allowlist_configured=1, ledger_integrity_ok=1, configuration_valid=1)
                expected = reference.advise({"features": features})
                self.assertEqual(data["states"][int(case["labels"][i])], expected["advisory"])
                self.assertEqual(case["scores"][i], round(expected["operator_attention_score"] * 10**12))
        self.assertEqual([data["cases"][0]["labels"].count(k) for k in "012"], [21, 116, 304])

    def test_refuse_each_changed_file_before_using_it(self):
        with tempfile.TemporaryDirectory() as directory:
            for name in build.HASHES:
                root = Path(directory) / name.replace(".", "-")
                shutil.copytree(build.SOURCE, root)
                with (root / name).open("ab") as handle:
                    handle.write(b"\n")
                with self.assertRaisesRegex(ValueError, "digest"):
                    build.kernel(root)


if __name__ == "__main__":
    unittest.main()
