"""Exercise the local dashboard and API at their real HTTP entry points."""
from __future__ import annotations

import hashlib
import http.client
import json
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch
from urllib.parse import urlencode

import app


class QuietHandler(app.Handler):
    def log_message(self, fmt, *args):
        pass


class AppContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), QuietHandler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join()

    def request(self, path, body=None, mime="application/json"):
        method = "GET" if body is None else "POST"
        conn = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=5)
        try:
            conn.request(method, path, body, {"Content-Type": mime})
            res = conn.getresponse()
            return res.status, res.read(), res.headers
        finally:
            conn.close()

    def test_health_and_model_readiness_are_separate(self):
        self.assertEqual(json.loads(self.request("/healthz")[1])["scope"], "liveness")
        self.assertEqual(self.request("/readyz")[0], 200)
        with patch.object(app.model, "predict_with_identity", side_effect=app.model.ModelUnavailable("offline")):
            self.assertEqual(self.request("/healthz")[0], 200)
            self.assertEqual(self.request("/readyz")[0], 503)
            self.assertEqual(self.request("/api/review", app.example("intact"))[0], 503)

    def test_examples_through_api(self):
        self.assertEqual(json.loads(self.request("/api/examples")[1])["examples"], ["intact", "gap", "late"])
        for name, expected_state in [("intact", "supported"), ("gap", "indeterminate"), ("late", "supported")]:
            with self.subTest(name=name):
                status, raw, _ = self.request("/api/examples/" + name)
                self.assertEqual(status, 200)
                status, data, _ = self.request("/api/review", raw)
                self.assertEqual(status, 200, data)
                result = json.loads(data)
                self.assertEqual(result["summary"]["first_remote_issue"]["state"], expected_state)
                self.assertIsNotNone(result["summary"]["earliest_visible_remote_issue"])
                self.assertEqual(result["model"]["agrees_with_replay"], name != "late")
                if name == "late":
                    self.assertLess(result["model"]["p_supported"], 0.5)
                    self.assertEqual(result["summary"]["first_remote_issue"]["command"]["id"], "req-late")
                    self.assertEqual(result["summary"]["command_gap_count"], 0)
                self.assertEqual(result["model"]["advisory_only"], True)
                self.assertTrue(0 <= result["model"]["p_supported"] <= 1)
                self.assertEqual(result["receipt"]["input_file_sha256"], hashlib.sha256(raw).hexdigest())
                self.assertEqual(result["receipt"]["model_file_sha256"], app.model.model_sha256())
                self.assertRegex(result["receipt"]["receipt_digest"], r"^[0-9a-f]{64}$")

    def test_boundary_and_validation_pages(self):
        status, data, _ = self.request("/?example=late")
        self.assertEqual(status, 200)
        self.assertIn(b"Model and replay disagree at 0.50", data)
        self.assertIn(b"First request: req-late", data)
        self.assertIn(b"+3997 ms", data)
        self.assertIn(b'link rel="stylesheet" href="review.css"', data)
        self.assertEqual(self.request("/review.css")[0], 200)
        status, page, _ = self.request("/validation")
        self.assertEqual(status, 200, page)
        reports = {}
        for route in app.REPORTS:
            self.assertIn(route.encode(), page)
            status, raw, _ = self.request(route)
            self.assertEqual(status, 200)
            reports[route] = json.loads(raw)
        training = reports["/reports/training_report.json"]
        shift = reports["/reports/shift_report.json"]
        timing = reports["/reports/ack_order_report.json"]
        self.assertEqual(timing["shift_corpus_sha256"], shift["generated_input_sha256"])
        counts = timing["counts"]
        self.assertIn(f'{counts["matched_pairs"]:,} request and acknowledgment pairs'.encode(), page)
        for label, key in [("Later millisecond", "ack_strictly_later"), ("Same millisecond", "same_millisecond"),
                           ("Earlier millisecond", "ack_earlier")]:
            self.assertIn(f"<td>{label}</td><td>{counts[key]:,}</td>".encode(), page)
        for metrics in (training["test"], shift["metrics"], *training["test_baselines"].values()):
            self.assertIn(format(metrics["brier"], ".5f").encode(), page)
        for metrics in (training["test"], shift["metrics"]):
            for bucket in metrics["bins"]:
                self.assertIn(format(bucket["mean_probability"], ".1%").encode(), page)
        self.assertIn(app.model.model_sha256().encode(), page)
        with patch.object(app.model, "model_sha256", return_value="f" * 64):
            self.assertEqual(self.request("/validation")[0], 503)

    def test_validation_rejects_mismatched_timing_corpus(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for filename in [*app.REPORTS.values(), "validation.html"]:
                (root / filename).write_bytes((app.ROOT / filename).read_bytes())
            report = root / "ack_order_report.json"
            altered = json.loads(report.read_bytes())
            with patch.object(app, "ROOT", root):
                self.assertEqual(self.request("/validation")[0], 200)
                altered["shift_corpus_sha256"] = "f" * 64
                report.write_text(json.dumps(altered))
                status, body, _ = self.request("/validation")
                self.assertEqual(status, 503)
                self.assertIn("error", json.loads(body))

    def test_changed_artifact_fails_closed(self):
        with patch.object(app.model, "predict_with_identity", return_value=(0.5, "0" * 64)):
            status, data, _ = self.request("/api/review", app.example("intact"))
        self.assertEqual(status, 503)
        self.assertNotIn("receipt", json.loads(data))

    def test_dashboard_and_form(self):
        status, data, headers = self.request("/")
        self.assertEqual(status, 200, data)
        self.assertIn("text/html", headers["Content-Type"])
        for phrase in ("Capture timeline", "Capture gap begins", "Indeterminate", "req-108", "UNSIGNED_HONEST"):
            self.assertIn(phrase.encode(), data)
        self.assertIn(b"Supported", self.request("/?example=intact")[1])
        record = json.loads(app.example("intact"))
        record["case"] = "<script>illustration</script>"
        form = urlencode({"record": json.dumps(record)})
        status, markup, _ = self.request("/review", form, "application/x-www-form-urlencoded")
        self.assertEqual(status, 200, markup)
        self.assertIn(b"&lt;script&gt;illustration&lt;/script&gt;", markup)
        self.assertNotIn(record["case"].encode(), markup)
        self.assertIn(b"First request: req-107", markup)

    def test_invalid_input_and_unsupported_route(self):
        safe = app.example("gap").lstrip()
        for prefix in (b'"extra":{"v":0,"v":1}', b'"v":Infinity', b'"v":NaN',
                       b'"v":-Infinity', b'"v":1e999', b'"v":"\\udc81"', b'"v":"\xff"'):
            with self.subTest(prefix=prefix):
                self.assertEqual(self.request("/api/review", b"{" + prefix + b"," + safe[1:])[0], 400)
        nested = b'{"extra":' + b"[" * 100 + b"0" + b"]" * 100 + b"," + safe[1:]
        for raw in (nested, b"[]", b"{}", b"{", safe.replace(b'"synthetic": true', b'"synthetic": false')):
            self.assertEqual(self.request("/api/review", raw)[0], 400)
        self.assertEqual(self.request("/api/review", b"X" * (app.MAX_JSON + 1))[0], 413)
        self.assertEqual(self.request("/api/review", safe, "text/plain")[0], 415)
        self.assertEqual(self.request("/api/examples/unknown")[0], 404)
        self.assertEqual(self.request("/?example=unknown")[0], 400)

    def test_unpublished_example_never_touches_filesystem(self):
        with patch.object(Path, "read_bytes") as read:
            with self.assertRaises(app.InvalidInput):
                app.example("unpublished")
            self.assertEqual(self.request("/?example=unpublished")[0], 400)
            self.assertEqual(self.request("/api/examples/unpublished")[0], 404)
            read.assert_not_called()

    def test_length_framing(self):
        for extra_header in (("Content-Length", "0"), ("Transfer-Encoding", "chunked")):
            with self.subTest(header=extra_header):
                conn = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=5)
                try:
                    conn.putrequest("POST", "/api/review")
                    conn.putheader("Content-Type", "application/json")
                    conn.putheader("Content-Length", "0")
                    conn.putheader(*extra_header)
                    conn.endheaders()
                    res = conn.getresponse()
                    self.assertEqual(res.status, 400)
                    res.read()
                finally:
                    conn.close()


if __name__ == "__main__":
    unittest.main()
