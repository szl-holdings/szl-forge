# SPDX-License-Identifier: Apache-2.0
import os
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
with patch.dict(sys.modules, {'huggingface_hub': Mock(), 'huggingface_hub.utils': Mock()}):
    from tools import oac_containment as ops


class Containment(unittest.TestCase):
    def setUp(self):
        self.env = dict(GITHUB_REPOSITORY=ops.REPO, GITHUB_REF='refs/heads/main',
                        GITHUB_EVENT_NAME='workflow_dispatch', GITHUB_REF_PROTECTED='true',
                        GITHUB_WORKFLOW_REF=ops.WORKFLOW, GITHUB_RUN_ATTEMPT='1',
                        GITHUB_ACTOR='fixture', GITHUB_SHA='f'*40, GITHUB_RUN_ID='42',
                        REVIEWED_SOURCE='f'*40, REVIEWED_PARENT=ops.PARENT, ACTION='contain',
                        RECEIPT_CERT_SHA256='1'*64)
        self.api = Mock()
        self.api.whoami.return_value = {'name': 'fixture'}
        self.info = SimpleNamespace(id=ops.TARGET, sha=ops.PARENT, private=False,
                                    sdk='docker', disabled=False)
        self.api.space_info.return_value = self.info
        patches = [patch.dict(os.environ, self.env, clear=True),
                   patch.object(ops, 'current'), patch.object(ops.writer, 'set_visibility_private')]
        for p in patches:
            self.settings = p.start()
            self.addCleanup(p.stop)
        self.settings.side_effect = lambda *a: setattr(self.info, 'private', True)

    def run_apply(self, **kwargs):
        vars(self.info).update(kwargs)
        return ops.apply_one(self.api, 'fixture', False)

    def test_apply_wrong_id_raises_value_error(self):
        with self.assertRaises(ValueError):
            self.run_apply(id="wrong-id")
        self.settings.assert_not_called()

    def test_apply_private_flag_zero_raises_value_error(self):
        with self.assertRaises(ValueError):
            self.run_apply(private=0)
        self.settings.assert_not_called()

    def test_dispatch(self):
        ops.guard(self.env, 'f'*40)
        for key in ('GITHUB_REF_PROTECTED', 'REVIEWED_PARENT', 'GITHUB_WORKFLOW_REF',
                    'GITHUB_EVENT_NAME', 'REVIEWED_SOURCE', 'GITHUB_RUN_ATTEMPT', 'ACTION'):
            with self.subTest(key=key), self.assertRaises(ValueError):
                ops.guard({**self.env, key: 'wrong'}, 'f'*40)

    def test_no_drift_or_retry(self):
        for change in ({'sha': 'b'*40}, {'private': True}, {'disabled': True}, {'sdk': 'static'}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.run_apply(**(dict(sha=ops.PARENT, private=False, sdk='docker', disabled=False) | change))
        self.settings.assert_not_called()
        self.settings.side_effect = None
        with self.assertRaises(ValueError):
            self.run_apply(sdk='docker')
        self.settings.assert_called_once()

    def test_idempotent(self):
        self.info.private = True
        self.assertEqual(ops.apply_one(self.api, 'fixture', True), 'ALREADY_PRIVATE')
        self.settings.assert_not_called()

    def test_exact_flow(self):
        def inventory(token):
            items = {k: [] for k in ops.estate.KINDS}
            for kind, name, state in [('space', ops.TARGET, self.info.private),
                                      ('model', ops.V1.split('/', 1)[1], True)]:
                items[kind].append(dict(id=name, private=state, sha=ops.PARENT, siblings=[]))
            coverage = {k: dict(state='COMPLETE', pages=1, observed_rows=len(v))
                        for k, v in items.items()}
            coverage['kernel']['detail_failures'] = 0
            return items, coverage

        with tempfile.TemporaryDirectory() as tmp, patch.object(
                ops.estate, 'collect_inventory', side_effect=inventory), patch.object(
                ops.estate, 'load_kernel_sources', return_value={}):
            for phase in ('preflight', 'apply', 'final'):
                ops.run(phase, Path(tmp), self.api, 'fixture')
            self.settings.assert_called_once_with(self.api, 'fixture', 'space', ops.TARGET, 'space')
            self.assertTrue(self.info.private)
            self.assertTrue(ops.writer.read_json(
                Path(tmp) / 'hf-visibility-final-receipt.json')['after'][0]['private'])

    def test_receipt_identity(self):
        before = [{'private': False}]
        with tempfile.TemporaryDirectory() as tmp, patch.object(ops, 'observe', return_value=before):
            ops.run('preflight', Path(tmp), self.api, 'fixture')
            with self.assertRaises(ValueError):
                ops.run('apply', Path(tmp), self.api, 'different')
            self.settings.assert_not_called()

    def test_inspect_only(self):
        with patch.dict(os.environ, ACTION='inspect'), self.assertRaises(ValueError):
            self.run_apply()
        self.settings.assert_not_called()


if __name__ == '__main__':
    unittest.main()
