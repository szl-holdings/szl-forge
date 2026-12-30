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
from publish_space import PublicationRefused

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

    def runtime(self, mode='wake_sleeping'):
        with patch.object(pub, 'reviewed_runtime'):
            pub.runtime_operation(self.api, SOURCE, PARENT, PRIOR, mode,
                                  {'app.py': b'fixture'}, self.receipt)

    def sleeping(self):
        self.private.runtime.raw.update(stage='SLEEPING', sha=PARENT)

    def assert_no_content_writes(self):
        self.api.create_commit.assert_not_called()
        self.api.add_space_variable.assert_not_called()
        self.api.request_space_hardware.assert_not_called()
        self.api.update_repo_settings.assert_not_called()
        self.api.set_space_sleep_time.assert_not_called()

    def test_sleeping_inventory_only(self):
        self.sleeping()
        self.private.runtime.raw['hardware']['current'] = None
        self.private.runtime.raw.pop('sha')
        self.runtime('inspect_runtime')
        self.assertEqual(self.receipt['status'], 'PRIVATE_RUNTIME_INVENTORY_VERIFIED')
        self.assertEqual(self.receipt['observed_stage'], 'SLEEPING')
        self.assertFalse(self.receipt['application_verified'])
        self.helper.return_value.read.assert_called_once_with('app.py')
        self.api.restart_space.assert_not_called()
        self.assert_no_content_writes()

    def test_running_is_never_restarted(self):
        self.private.runtime.raw['sha'] = PARENT
        self.runtime()
        self.assertFalse(self.receipt['start_requested'])
        self.api.restart_space.assert_not_called()
        self.assert_no_content_writes()

    def test_refuse_unreviewed_runtime(self):
        self.sleeping()
        for field, bad in [('stage', 'PAUSED'), ('stage', 'BUILDING'), ('stage', 'APP_STARTING'),
                           ('stage', 'STOPPED'), ('stage', 'RUNNING_APP_STARTING'),
                           ('stage', 'RUNTIME_ERROR'), ('sha', CHILD), ('devMode', 0),
                           ('volumes', ['disk']), ('storage', 'large'),
                           ('hardware', {'current': 'cpu-basic', 'requested': 'gpu'}),
                           ('hardware', {'current': 'gpu', 'requested': 'cpu-basic'}),
                           ('hardware', {})]:
            with (self.subTest(field=field, value=bad), self.assertRaises(ValueError),
                  patch.dict(self.private.runtime.raw, {field: bad})):
                self.runtime()
        self.api.restart_space.assert_not_called()
        self.assert_no_content_writes()

    def test_running_requires_explicit_identity_and_hardware(self):
        self.private.runtime.raw['sha'] = PARENT
        for update in ({'sha': None}, {'hardware': {'requested': 'cpu-basic'}}):
            with (self.assertRaises(ValueError), patch.dict(self.private.runtime.raw, update)):
                self.runtime()
        self.api.restart_space.assert_not_called()

    def test_start_once_then_check_the_active_package(self):
        self.sleeping()
        def start(**kwargs):
            self.private.runtime.raw.update(stage='RUNNING', sha=PARENT)
        self.api.restart_space.side_effect = start
        self.runtime()
        self.api.restart_space.assert_called_once_with(repo_id=pub.TARGET, factory_reboot=False)
        self.assertEqual(self.helper.return_value.read.call_count, 2)
        self.assertEqual(self.receipt['status'], 'PRIVATE_CPU_RUNNING')
        self.assertFalse(self.receipt['application_verified'])
        self.assert_no_content_writes()

    def test_provider_startup_sequence(self):
        self.sleeping()
        asleep = self.private.runtime
        starting, running = copy.deepcopy(asleep), copy.deepcopy(asleep)
        starting.raw.update(stage='APP_STARTING', sha=None)
        active = copy.deepcopy(asleep)
        active.raw.update(stage='RUNNING_APP_STARTING')
        running.raw.update(stage='RUNNING')
        def launch(**kwargs):
            startup = []
            for runtime in (asleep, starting, active):
                item = copy.copy(self.private)
                item.runtime = runtime
                startup.append(item)
            self.api.space_info.side_effect = lambda *a, **kw: startup.pop(0) if startup else self.private
            self.private.runtime = running
            self.api.get_space_runtime.return_value = running
        self.api.restart_space.side_effect = launch
        with patch.object(pub.time, 'sleep') as wait:
            self.runtime()
        self.assertEqual(self.receipt['status'], 'PRIVATE_CPU_RUNNING')
        self.api.restart_space.assert_called_once_with(repo_id=pub.TARGET, factory_reboot=False)
        self.assertEqual(wait.call_count, 3)
        self.assert_no_content_writes()

    def test_wait_for_exact_metadata_then_strict_confirmation(self):
        self.sleeping()
        def launch(**kwargs):
            snapshots = []
            for raw in (None, {'stage': 'BUILDING'}, {'stage': 'APP_STARTING', 'sha': None},
                        {'stage': 'RUNNING_BUILDING'}, {'stage': 'RUNNING'}):
                item = copy.copy(self.private)
                item.runtime = Record(raw=raw) if raw else None
                snapshots.append(item)
            self.private.runtime.raw['stage'] = 'RUNNING'
            self.api.space_info.side_effect = lambda *a, **kw: snapshots.pop(0) if snapshots else self.private
        self.api.restart_space.side_effect = launch
        with patch.object(pub.time, 'sleep') as wait:
            self.runtime()
        self.assertEqual(wait.call_count, 5)
        self.assertEqual(self.receipt['status'], 'PRIVATE_CPU_RUNNING')
        self.api.restart_space.assert_called_once()
        self.assert_no_content_writes()

    def test_transitional_contradictions_fail_closed(self):
        for update in [{'stage': 'PAUSED'}, {'stage': 'RUNTIME_ERROR'}, {'stage': 'other'},
                       {'stage': 'BUILDING', 'sha': CHILD}, {'devMode': True}, {'devMode': 0},
                       {'hardware': {'requested': 'a10g-small'}}, {'storage': 'large'}]:
            self.sleeping()
            with (self.subTest(change=update), patch.dict(self.private.runtime.raw, update),
                  self.assertRaises((ValueError, PublicationRefused))):
                pub.startup_ready(self.api, PARENT, self.receipt)
        self.api.restart_space.assert_not_called()

    def test_readiness_signal_cannot_replace_the_strict_runtime_check(self):
        self.sleeping()
        def launch(**kwargs):
            self.private.runtime.raw['stage'] = 'RUNNING'
            self.private.runtime.raw.pop('devMode')
        self.api.restart_space.side_effect = launch
        with self.assertRaises(ValueError):
            self.runtime()
        self.assertEqual(self.receipt['phase'], 'verify_started_cpu')
        self.assertNotIn('status', self.receipt)
        self.api.restart_space.assert_called_once()
        self.assert_no_content_writes()

    def test_drift_at_final_read_refuses_start(self):
        self.sleeping()
        for update in [{'stage': 'RUNNING'}, {'stage': 'PAUSED'}, {'sha': CHILD}]:
            active = copy.deepcopy(self.private.runtime)
            active.raw.update(update)
            self.api.get_space_runtime.side_effect = [self.private.runtime, self.private.runtime, active]
            with self.subTest(update=update), self.assertRaises(ValueError):
                self.runtime()
        self.api.restart_space.assert_not_called()
        self.assert_no_content_writes()

    def test_record_checked_before_live_calls(self):
        with (patch.object(pub, 'reviewed_runtime', side_effect=ValueError),
              self.assertRaises(ValueError)):
            pub.runtime_operation(self.api, SOURCE, PARENT, PRIOR, 'wake_sleeping',
                                  {'app.py': b'fixture'}, self.receipt)
        self.api.space_info.assert_not_called()
        self.api.restart_space.assert_not_called()

    def test_deployment_record_and_binding(self):
        import oac_deployed_preview as proof
        files = {'app.py': b'fixture'}
        with (patch.object(proof, 'RECORD') as record, patch.object(proof, 'pin') as pin,
              patch.object(proof, 'package', return_value=files),
              patch.object(proof, 'github', side_effect=[{'run': 1}, {'job': 2}]),
              patch.object(proof, 'validate_deployment') as validate):
            item = dict(source=PRIOR, run_id=1, job_id=2)
            record.read_text.return_value = pub.json.dumps(item)
            pub.reviewed_runtime(SOURCE, PARENT, PRIOR, files)
            pin.assert_called_once_with(item, PARENT)
            validate.assert_called_once_with(item, {'run': 1}, {'job': 2})
            with self.assertRaises(ValueError):
                pub.reviewed_runtime(SOURCE, PARENT, CHILD, files)
            with self.assertRaises(ValueError):
                pub.reviewed_runtime(SOURCE, PARENT, PRIOR, {})

    def test_bad_bytes_or_variable_prevent_start(self):
        self.sleeping()
        self.helper.return_value.read.return_value = b'changed'
        with self.assertRaises(ValueError):
            self.runtime()
        self.helper.return_value.read.return_value = b'fixture'
        self.variable['value'] = CHILD
        with self.assertRaises(ValueError):
            self.runtime()
        self.api.restart_space.assert_not_called()
        self.assert_no_content_writes()

    def test_no_replay_after_provider_failure_or_timeout(self):
        self.sleeping()
        self.api.restart_space.side_effect = TimeoutError()
        with self.assertRaises(TimeoutError):
            self.runtime()
        self.api.restart_space.assert_called_once()
        self.assertTrue(self.receipt['start_requested'])
        self.assert_no_content_writes()

    def test_start_timeout_remains_unverified(self):
        self.sleeping()
        with (patch.object(pub.time, 'monotonic', side_effect=[0, 241]), self.assertRaises(ValueError)):
            self.runtime()
        self.api.restart_space.assert_called_once()
        self.assertNotIn('status', self.receipt)
        self.assertFalse(self.receipt['application_verified'])

    def test_post_start_runtime_drift_is_not_success(self):
        self.sleeping()
        def start(**kwargs):
            self.private.runtime.raw.update(stage='RUNNING', sha=CHILD)
        self.api.restart_space.side_effect = start
        with self.assertRaises(ValueError):
            self.runtime()
        self.api.restart_space.assert_called_once()
        self.assertNotIn('status', self.receipt)
        self.assert_no_content_writes()


if __name__ == '__main__':
    unittest.main()

