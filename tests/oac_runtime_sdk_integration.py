# SPDX-License-Identifier: Apache-2.0
"""Exercise the pinned SDK with a synthetic transport and no network."""
from pathlib import Path
import sys
import unittest

import httpx
from huggingface_hub import HfApi, set_client_factory
from huggingface_hub.utils import get_session

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import oac_private_deploy as pub


class RuntimeTransport(unittest.TestCase):
    def test_one_bounded_non_factory_request_even_on_redirect(self):
        seen = []

        receipt = dict(start_requested=True, phase='start_requested')

        def reply(request):
            seen.append(request)
            if len(seen) != 1:
                self.fail('unexpected request sequence: ' + repr([item.method for item in seen]))
            return httpx.Response(307, headers={'Location': '/second'}, json={})

        set_client_factory(lambda: pub.runtime_client(receipt, transport=httpx.MockTransport(reply)))
        with self.assertRaises(httpx.HTTPError):
            HfApi(token=False).restart_space(repo_id=pub.TARGET, factory_reboot=False)
        self.assertTrue(receipt['start_sent'])
        self.assertFalse(get_session().follow_redirects)
        with self.assertRaises(ValueError):
            HfApi(token=False).restart_space(repo_id=pub.TARGET, factory_reboot=False)
        self.assertEqual(len(seen), 1)
        self.assertEqual(seen[0].method, 'POST')
        self.assertEqual(str(seen[0].url), 'https://huggingface.co/api/spaces/' + pub.TARGET + '/restart')
        self.assertTrue(all(v == 15.0 for v in seen[0].extensions['timeout'].values()))

    def test_inspection_and_unrelated_writes_blocked_before_network(self):
        def reject(request):
            self.fail('unexpected network request')

        for state, method, url in [
            ({}, 'POST', 'https://huggingface.co/api/spaces/' + pub.TARGET + '/restart'),
            (dict(phase='start_requested', start_requested=True), 'POST',
             'https://huggingface.co/api/spaces/' + pub.TARGET + '/restart?factory=true'),
            ({}, 'GET', 'https://example.org/'),
        ]:
            with pub.runtime_client(state, transport=httpx.MockTransport(reject)) as client:
                with self.assertRaises(ValueError):
                    client.request(method, url)


if __name__ == '__main__':
    unittest.main()
