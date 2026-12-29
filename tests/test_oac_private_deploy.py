# SPDX-License-Identifier: Apache-2.0
import copy
from pathlib import Path
import sys
from types import SimpleNamespace as Record
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import oac_private_deploy as pub

PARENT, SOURCE, CHILD, PRIOR = pub.ORIGINAL, 'a'*40, 'b'*40, 'c'*40


class Publisher(unittest.TestCase):
    def setUp(self):
        self.api = Mock()
        raw = dict(devMode=False, stage='RUNNING', sha=CHILD,
                   hardware={'current': 'cpu-basic', 'requested': 'cpu-basic'})
        runtime = Record(hardware='cpu-basic', requested_hardware='cpu-basic', raw=raw)
        self.private = Record(private=True, sha=PARENT, sdk='docker', disabled=False,
                              id=pub.TARGET, runtime=runtime)
        self.api.space_info.return_value = self.private
        self.api.whoami.return_value = {'orgs': [{'name': 'SZLHOLDINGS', 'plan': 'team'}]}
        self.api.get_space_runtime.return_value = runtime
        self.api.list_repo_files.return_value = ['app.py', '.gitattributes']
        self.variable = dict(value=PRIOR)
        self.api.get_space_variables.return_value = {pub.SOURCE_VARIABLE: self.variable}
        self.api.add_space_variable.side_effect = lambda **kw: self.variable.update(value=kw['value'])

        def commit(**kwargs):
            self.private.sha = CHILD
            return Record(oid=CHILD)

        self.api.create_commit.side_effect = commit
        for name in ('current', 'Hub'):
            mock = patch.object(pub, name)
            self.helper = mock.start()
            self.addCleanup(mock.stop)
        self.helper.return_value.read.return_value = b'fixture'
        self.receipt = {}

    def deploy(self, mode='deploy', parent=PARENT):
        pub.deploy(self.api, SOURCE, parent, PRIOR, mode, {'app.py': b'fixture'}, dict, self.receipt)

    def test_private_docker_publisher_rejects_public_target(self):
        self.private.private = False
        with self.assertRaises(ValueError):
            self.deploy()
        self.api.create_commit.assert_not_called()
        self.api.add_space_variable.assert_not_called()

    def test_private_docker_publisher_rejects_parent_drift_on_second_read(self):
        drifted = copy.copy(self.private)
        drifted.sha = 'a' * 40
        self.api.space_info.side_effect = [self.private, drifted]
        with self.assertRaises(ValueError):
            self.deploy()
        self.api.create_commit.assert_not_called()
        self.api.add_space_variable.assert_not_called()

    def test_exact_cas_and_readback(self):
        self.deploy()
        self.api.create_commit.assert_called_once()
        args = self.api.create_commit.call_args.kwargs
        self.assertEqual(args['parent_commit'], PARENT)
        self.assertEqual(args['repo_id'], pub.TARGET)
        self.assertEqual(args['operations'], [dict(path_in_repo='app.py', path_or_fileobj=b'fixture')])
        self.assertEqual(self.helper.return_value.read.call_count, 2)
        self.assertEqual(self.receipt['status'], 'PRIVATE_CONTENT_VERIFIED')

    def test_inspection_never_writes(self):
        self.deploy('inspect')
        self.api.create_commit.assert_not_called()
        self.api.add_space_variable.assert_not_called()

    def test_extra_file_is_not_deleted(self):
        self.api.list_repo_files.return_value.append('other')
        with self.assertRaises(ValueError):
            self.deploy()
        self.api.create_commit.assert_not_called()

    def test_changed_variable(self):
        self.variable.update(value='d'*40)
        with self.assertRaises(ValueError):
            self.deploy()
        self.api.create_commit.assert_not_called()

    def test_paid_or_unreviewed_runtime(self):
        self.private.runtime.raw['hardware']['requested'] = 'gpu'
        with self.assertRaises(ValueError):
            self.deploy()
        self.api.create_commit.assert_not_called()

    def test_recover_exact_child_with_no_commit(self):
        self.private.sha = CHILD
        self.deploy('resume', CHILD)
        self.api.create_commit.assert_not_called()
        self.assertEqual(self.receipt['hub_revision'], CHILD)

    def test_drift_during_recovery(self):
        self.private.sha = CHILD
        self.helper.return_value.read.return_value = b'other'
        with self.assertRaises(ValueError):
            self.deploy('resume', CHILD)
        self.api.create_commit.assert_not_called()
        self.api.add_space_variable.assert_not_called()

    def test_failed_cas_does_not_bind_or_retry(self):
        self.api.create_commit.side_effect = ValueError()
        with self.assertRaises(ValueError):
            self.deploy()
        self.api.create_commit.assert_called_once()
        self.api.add_space_variable.assert_not_called()

    def test_drift_after_commit(self):
        self.helper.return_value.read.return_value = b'changed'
        with self.assertRaises(ValueError):
            self.deploy()
        self.api.add_space_variable.assert_not_called()
        self.assertEqual(self.receipt['hub_revision'], CHILD)


if __name__ == '__main__':
    unittest.main()
