# SPDX-License-Identifier: Apache-2.0
"""Full-history integration test for both immutable OAC scorer revisions."""
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_oac_private_space import FAKE, PARENT, ROOT, info, observer


class FullHistory(unittest.TestCase):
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

if __name__ == "__main__":
    unittest.main()
