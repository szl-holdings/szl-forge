# SPDX-License-Identifier: Apache-2.0
"""Offline contracts for the private-only OAC observer, with no credential or live requests."""
import contextlib
import io
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import verify_oac_private_space as observer

PARENT, SOURCE = "e" * 40, "a" * 40
FAKE = "fixture_value"
FILES = {"app.py": b"source", "artifacts/v2/model.json": b"fixture"}


def info():
    return {
        "id": observer.TARGET, "host": observer.live.DEFAULT_ORIGIN,
        "private": True, "visibility": "private", "sdk": "docker", "sha": PARENT,
        "disabled": False, "gated": False,
        "siblings": [{"rfilename": f} for f in [*FILES, ".gitattributes"]],
        "runtime": {"stage": "RUNNING", "sha": PARENT, "devMode": False,
                    "hardware": {"current": "cpu-basic", "requested": "cpu-basic"}},
    }


def report():
    return {
        "status": "PASS", "complete": True, "observation_scope": "PRIVATE_SYNTHETIC_PROBE",
        "expected_application_source_sha": SOURCE, "synthetic_case_count": 2,
        "v2_synthetic_case_count": 3, "receipt_minted": False,
        "production_promotion_allowed": False, "clinical_use_authorized": False,
        "checks": [{"name": path, "method": method, "http_status": code, "status": "PASS"}
                   for path, method, code in observer.expected_checks()],
    }


class Contract(unittest.TestCase):
    def simulate(self, metadata=None, files=None, result=None, anonymous=404):
        self.hub = Mock()
        self.hub.info.side_effect = metadata if metadata is not None else [info(), info(), info()]
        self.hub.read.side_effect = (FILES if files is None else files).__getitem__
        with (patch.object(observer, "expected_files", return_value=FILES),
              patch.object(observer.live.Transport, "request") as probe,
              patch.object(observer.live, "verify_live", return_value=result or report()) as witness):
            self.witness = witness
            probe.return_value.status = anonymous
            return observer.check(SOURCE, PARENT, self.hub, object())

    def test_receipt_only_after_full_verification(self):
        result = self.simulate()
        self.assertEqual(self.hub.info.call_count, 3)
        self.assertEqual(self.hub.read.call_count, 2)
        self.assertTrue(self.witness.call_args.kwargs["verify_v2"])
        self.assertEqual(result["status"], "VERIFIED_PRIVATE_PREVIEW")
        self.assertEqual(result["synthetic_checks"], 14)
        self.assertIs(result["production_promotion_allowed"], False)
        self.assertIs(result["visibility_change_authorized"], False)
        self.assertEqual(len(list(observer.expected_checks())), 14)
        for value in (PARENT, SOURCE, FAKE, observer.TARGET, "app.py", "model.json"):
            self.assertNotIn(value, json.dumps(result))

    def test_identity_before_during_and_after(self):
        for field, bad in (("private", False), ("private", 1), ("visibility", "protected"),
                           ("id", "other"), ("host", "https://example.org"), ("sha", SOURCE),
                           ("sdk", "static"), ("disabled", True), ("siblings", [])):
            for index in (0, 1, 2):
                metadata = [info(), info(), info()]
                metadata[index][field] = bad
                with self.subTest(field=field, index=index), self.assertRaises(ValueError):
                    self.simulate(metadata=metadata)
                if index == 0:
                    self.hub.read.assert_not_called()
                if index < 2:
                    self.witness.assert_not_called()

    def test_runtime_rejects_unreviewed_code_and_hardware(self):
        for key, bad in (("sha", SOURCE), ("stage", "BUILDING"), ("devMode", True),
                         ("hardware", {"current": "cpu-basic", "requested": "a10g-small"}),
                         ("hardware", {}), ("volumes", ["disk"]), ("storage", "medium")):
            metadata = info()
            metadata["runtime"][key] = bad
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.simulate(metadata=[metadata])
            self.hub.read.assert_not_called()

    def test_anonymous_success_redirect_or_transient_error_is_never_privacy(self):
        for code in (200, 301, 302, 429, 500, 503):
            with self.subTest(code=code), self.assertRaises(ValueError):
                self.simulate(anonymous=code)
            self.witness.assert_not_called()

    def test_inventory_duplicate_surplus_missing_and_drift(self):
        for rows in (["app.py"], [*FILES, "extra"], [*FILES, "app.py"]):
            metadata = info()
            metadata["siblings"] = [{"rfilename": r} for r in rows]
            with self.assertRaises(ValueError):
                self.simulate(metadata=[metadata])
        with self.assertRaises(ValueError):
            self.simulate(files={**FILES, "app.py": b"changed"})
        self.witness.assert_not_called()

    def test_no_partial_or_mislabelled_witness(self):
        for key, value in (("status", "FAIL"), ("complete", 1), ("receipt_minted", 0),
                           ("expected_application_source_sha", PARENT),
                           ("observation_scope", "PUBLIC_SYNTHETIC_PROBE"),
                           ("v2_synthetic_case_count", 2), ("production_promotion_allowed", True)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.simulate(result={**report(), key: value})
        for fault in ("missing", "duplicate", "wrong_status", "failed"):
            data = report()
            if fault == "missing": data["checks"].pop()
            if fault == "duplicate": data["checks"][1] = data["checks"][0]
            if fault == "wrong_status": data["checks"][-1]["http_status"] = 200
            if fault == "failed": data["checks"][0]["status"] = "FAIL"
            with self.assertRaises(ValueError):
                self.simulate(result=data)

    def test_reader_is_fixed_origin_only(self):
        transport = observer.ReaderTransport(FAKE)
        self.assertEqual(transport._headers()["Authorization"], "Bearer " + FAKE)
        self.assertNotIn("Authorization", observer.live.Transport(observer.live.DEFAULT_ORIGIN)._headers())
        for key, value in (("host", "example.org"), ("port", 80), ("scheme", "http")):
            with patch.object(transport, key, value), self.assertRaises(ValueError):
                transport._headers()
        for bad in ("", "bad\nvalue", "a b"):
            with self.assertRaises(ValueError):
                observer.ReaderTransport(bad)

    def test_no_follow_and_no_retries(self):
        with patch.object(observer.http.client, "HTTPSConnection") as https:
            conn = https.return_value
            conn.getresponse.return_value.__enter__.return_value.status = 302
            with self.assertRaises(ValueError):
                observer.Hub(FAKE, PARENT).info()
            self.assertEqual(https.call_count, 1)
            self.assertEqual(https.call_args.args[0], "huggingface.co")
            conn.close.assert_called_once()

    def test_failures_are_aggregate_only(self):
        buf = io.StringIO()
        with (contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf),
              patch.object(observer, "measure", side_effect=RuntimeError(FAKE + PARENT))):
            self.assertEqual(observer.main(), 1)
        self.assertEqual(json.loads(buf.getvalue())["status"], "HOLD")
        self.assertNotIn(FAKE, buf.getvalue())
        self.assertNotIn(PARENT, buf.getvalue())

    def test_dispatch_binds_reader_and_parent_without_public_fallback(self):
        env = {
            "GITHUB_REPOSITORY": observer.REPO, "GITHUB_REF_PROTECTED": "true",
            "GITHUB_REF": "refs/heads/main", "GITHUB_EVENT_NAME": "workflow_dispatch",
            "GITHUB_WORKFLOW_REF": observer.WORKFLOW, "GITHUB_SHA": SOURCE,
            "REVIEWED_SOURCE": SOURCE, "REVIEWED_SPACE_PARENT": PARENT,
            "OAC_SPACE_READ_TOKEN": FAKE, "HF_TOKEN": "ignored",
        }
        for key, value in (("GITHUB_REF_PROTECTED", "false"), ("GITHUB_EVENT_NAME", "pull_request"),
                           ("GITHUB_SHA", PARENT), ("REVIEWED_SOURCE", "main"),
                           ("REVIEWED_SPACE_PARENT", "main"), ("OAC_SPACE_READ_TOKEN", "")):
            with (self.subTest(key=key), patch.dict(observer.os.environ, {**env, key: value}, clear=True),
                  patch.object(observer, "check") as check, self.assertRaises(ValueError)):
                observer.measure()
            check.assert_not_called()
        with patch.dict(observer.os.environ, env, clear=True), patch.object(observer, "check") as check:
            observer.measure()
            self.assertEqual(check.call_args.args[:2], (SOURCE, PARENT))
            self.assertIsInstance(check.call_args.args[3], observer.ReaderTransport)

    def test_workflow_never_exposes_a_reader_to_pull_requests(self):
        raw = (ROOT / ".github/workflows/oac-private-preview.yml").read_text(encoding="utf-8")
        first, protected = raw.split("\n  observe:\n")
        self.assertNotIn("secrets.", first)
        for marker in ("github.event_name == 'workflow_dispatch'", "github.ref_protected",
                       "github.sha == inputs.reviewed_source", "github.ref == 'refs/heads/main'"):
            self.assertIn(marker, protected)
        self.assertEqual(protected.count("secrets."), 1)
        self.assertIn("secrets.OAC_SPACE_READ_TOKEN", protected)
        self.assertNotIn("upload-artifact", raw)
        self.assertNotIn("pull_request_target", raw)

    def test_real_application_and_both_scoring_paths_through_private_transport(self):
        # Redirect only the test connection to loopback. No externally supplied
        # reader, redirect, network destination or provider API is involved.
        import http.client
        import subprocess
        import threading
        import app

        source = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        files = observer.expected_files(source)
        hub = Mock()
        metadata = info()
        metadata["siblings"] = [{"rfilename": name} for name in files]
        hub.info.return_value = metadata
        hub.read.side_effect = files.__getitem__
        auth_requests = []
        denied = []

        with app.create_server(("127.0.0.1", 0), app.Application(observer.SPACE, source)) as server:
            worker = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
            worker.start()
            try:
                class Connection(http.client.HTTPConnection):
                    def __init__(self, host, port, timeout):
                        if (host, port) != (observer.live.PUBLIC_HOST, 443):
                            raise AssertionError("unexpected destination")
                        super().__init__(*server.server_address, timeout=timeout)
                        self.denied = False

                    def request(self, method, url, body=None, headers=None):
                        if "Authorization" not in headers:
                            self.denied = True
                            denied.append(url)
                            return
                        if headers["Authorization"] != "Bearer " + FAKE:
                            raise AssertionError("unexpected fixture reader")
                        auth_requests.append((method, url))
                        super().request(method, url, body=body, headers=headers)

                    def getresponse(self):
                        if self.denied:
                            return Mock(status=403, read=Mock(return_value=b""))
                        return super().getresponse()

                with patch.object(http.client, "HTTPSConnection", Connection):
                    result = observer.check(source, PARENT, hub, observer.ReaderTransport(FAKE))
                self.assertEqual(result["synthetic_checks"], 14)
                self.assertEqual(result["matched_files"], len(files))
                self.assertEqual(len(denied), 4)
                self.assertEqual(len(auth_requests), 14)
                self.assertEqual(auth_requests.count(("POST", "/api/score")), 3)
                self.assertEqual(auth_requests.count(("POST", "/api/v2/score")), 4)
                self.assertNotIn(FAKE, json.dumps(result))
            finally:
                server.shutdown()
                worker.join(2)
        self.assertFalse(worker.is_alive())

    def test_wrong_event_cannot_start_probe(self):
        with patch.dict(observer.os.environ, {"GITHUB_EVENT_NAME": "pull_request"}, clear=True):
            with self.assertRaises(ValueError):
                observer.measure()


if __name__ == "__main__":
    unittest.main()
