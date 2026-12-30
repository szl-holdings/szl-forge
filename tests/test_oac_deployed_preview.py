# SPDX-License-Identifier: Apache-2.0
"""No network or live credentials. Real Git parity plus injected GitHub and Space responses."""
import contextlib
from copy import deepcopy
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import oac_deployed_preview as d
from oac_deployed_preview import validate_run


class Deployment(unittest.TestCase):
    def setUp(self):
        self.record = json.loads(d.RECORD.read_text(encoding='utf-8'))
        self.source = self.record['source']
        self.parent = 'b' * 40
        self.record['hub_sha256'] = hashlib.sha256(self.parent.encode()).hexdigest()
        self.current = 'a' * 40
        self.run_data = dict(id=self.record['run_id'], run_attempt=1, head_sha=self.source,
                             head_branch='main', event='workflow_dispatch', status='completed',
                             conclusion='success', path=d.WORKFLOW, workflow_id=d.WORKFLOW_ID,
                             repository={'full_name': d.REPO}, head_repository={'full_name': d.REPO})
        self.job = dict(id=self.record['job_id'], run_id=self.record['run_id'], run_attempt=1,
                        head_sha=self.source, head_branch='main', status='completed', name='private',
                        conclusion='success', steps=[dict(status='completed', conclusion='success',
                            name='Inspect or publish private content without changing access')])
        self.env = dict(GITHUB_REPOSITORY=d.REPO, GITHUB_REF_PROTECTED='true',
                        GITHUB_REF='refs/heads/main', GITHUB_RUN_ATTEMPT='1',
                        GITHUB_EVENT_NAME='workflow_dispatch', GITHUB_WORKFLOW_REF=d.preview.WORKFLOW,
                        GITHUB_SHA=self.current, REVIEWED_SOURCE=self.current,
                        REVIEWED_SPACE_PARENT=self.parent, OBSERVATION='verify_deployed',
                        DEPLOYMENT_AUDIT='success')
        self.files = {'file' + str(i): b'x' for i in range(self.record['file_count'])}

    def test_validate_run_invalid_repo(self):
        invalid_run = deepcopy(self.run_data)
        invalid_run['repository']['full_name'] = 'wrong/repo'
        with self.assertRaises(ValueError):
            validate_run(invalid_run, self.source)

    def test_validate_run_invalid_sha_and_attempt(self):
        invalid_run = deepcopy(self.run_data)
        invalid_run['head_sha'] = '0' * 40
        with self.subTest(msg='wrong head_sha'):
            with self.assertRaises(ValueError):
                validate_run(invalid_run, self.source)
        invalid_run['head_sha'] = self.source
        invalid_run['run_attempt'] = 2
        with self.subTest(msg='run_attempt 2'):
            with self.assertRaises(ValueError):
                validate_run(invalid_run, self.source)

    def test_run_and_job_identity(self):
        d.validate_deployment(self.record, self.run_data, self.job)
        for key, val in [('id', 1), ('run_attempt', True), ('event', 'push'), ('path', 'other'),
                         ('workflow_id', 42), ('conclusion', 'failure'), ('status', 'queued'),
                         ('head_repository', {'full_name': 'fork/repo'}), ('head_branch', 'dev')]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                d.validate_deployment(self.record, {**self.run_data, key: val}, self.job)
        for key, val in [('id', 1), ('run_id', 1), ('name', 'contracts'), ('run_attempt', True),
                         ('steps', []), ('head_sha', self.current), ('conclusion', 'skipped')]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                d.validate_deployment(self.record, self.run_data, {**self.job, key: val})

    def test_dispatch_and_pins(self):
        with patch.object(d, 'RECORD') as path:
            path.read_text.return_value = json.dumps(self.record)
            self.assertEqual(d.context(self.env), (self.record, self.current, self.parent))
            for key, val in [('GITHUB_SHA', self.source), ('REVIEWED_SPACE_PARENT', 'c' * 40),
                             ('GITHUB_EVENT_NAME', 'pull_request'), ('GITHUB_REF_PROTECTED', 'false'),
                             ('GITHUB_REF', 'refs/heads/dev'), ('GITHUB_RUN_ATTEMPT', '2'),
                             ('GITHUB_REPOSITORY', 'fork/repo'), ('GITHUB_WORKFLOW_REF', 'other')]:
                with self.subTest(key=key), self.assertRaises(ValueError):
                    d.context({**self.env, key: val})
        for key, val in [('job_id', True), ('run_id', '../'), ('source', 'HEAD'), ('file_count', 0)]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                d.pin({**self.record, key: val}, self.parent)

    def test_real_git_checkout(self):
        head = d.output('git', 'rev-parse', 'HEAD')
        tree = d.output('git', 'rev-parse', head + ':' + d.SPACE)
        shallow = d.output('git', 'rev-parse', '--is-shallow-repository') == 'true'
        if shallow or tree != self.record['space_tree']:
            # Partial history and a different Space package must both prevent observation.
            with self.assertRaises(ValueError):
                d.package(self.record, head)
        else:
            files = d.package(self.record, head)
            self.assertIn('app.py', files)
            self.assertIn('artifacts/v2/model.json', files)

    def test_ancestry_checkout_and_tree_must_all_match(self):
        tree = self.record['space_tree']
        with (patch.object(d, 'output', return_value='true') as git, self.assertRaises(ValueError)):
            d.package(self.record, self.current)
        git.assert_called_once_with('git', 'rev-parse', '--is-shallow-repository')
        for results in ([self.source], [self.current, subprocess.CalledProcessError(1, 'git')],
                        [self.current, '', 'x'], [self.current, '', tree, 'x']):
            with (patch.object(d, 'output', side_effect=['false', *results]),
                  patch.object(d.preview, 'expected_files') as read,
                  self.assertRaises((ValueError, subprocess.CalledProcessError))):
                d.package(self.record, self.current)
            read.assert_not_called()
        with (patch.object(d, 'output', side_effect=['false', self.current, '', tree, tree]),
              patch.object(d.preview, 'expected_files', return_value={}), self.assertRaises(ValueError)):
            d.package(self.record, self.current)

    def test_uncredentialed_audit_is_explicitly_partial(self):
        commit = {'sha': self.current}
        for status, last, allowed in [(404, commit, True), (200, commit, False), (302, commit, False),
                                      (503, commit, False), (403, {'sha': self.source}, False)]:
            with (patch.object(d, 'github', side_effect=[commit, self.run_data, self.job, last]),
                  patch.object(d, 'package', return_value=self.files),
                  patch.object(d.preview.live.Transport, 'request', return_value=Mock(status=status)) as req):
                if not allowed:
                    with self.assertRaises(ValueError):
                        d.audit(self.record, self.current)
                    continue
                result = d.audit(self.record, self.current)
                self.assertEqual(result['status'], 'DEPLOYMENT_RECORD_MATCHED')
                self.assertFalse(result['private_runtime_probe_passed'])
                self.assertFalse(result['production_promotion_allowed'])
                self.assertEqual(req.call_count, 4)

    def test_only_the_pinned_identity_reaches_live_verification(self):
        env = {**self.env, 'OAC_SPACE_READ_TOKEN': 'fake'}
        with (patch.dict(d.os.environ, env, clear=True),
              patch.object(d, 'context', return_value=(self.record, self.current, self.parent)),
              patch.object(d, 'package', return_value=self.files) as pack,
              patch.object(d.preview, 'observe_files') as verify):
            d.measure('observe')
            pack.assert_called_once_with(self.record, self.current)
            self.assertEqual(verify.call_args.args[:2], (self.source, self.parent))
            self.assertEqual(verify.call_args.args[-1], self.files)
            self.assertNotIn('OAC_SPACE_READ_TOKEN', d.os.environ)

    def test_no_reader_fallback_or_provider_error_output(self):
        for changes, status in [({'HF_TOKEN': 'forbidden'}, 'READER_MISSING'),
                                ({'OBSERVATION': 'inspect_deployed'}, 'HOLD'),
                                ({'GH_TOKEN': 'forbidden'}, 'HOLD'),
                                ({'DEPLOYMENT_AUDIT': 'skipped'}, 'HOLD'),
                                ({'OAC_SPACE_READ_TOKEN': 'fake'}, 'HOLD')]:
            buf = io.StringIO()
            with (patch.dict(d.os.environ, {**self.env, **changes}, clear=True),
                  patch.object(d, 'context', return_value=(self.record, self.current, self.parent)),
                  patch.object(d, 'package', side_effect=ValueError('do not print')),
                  patch.object(d.preview, 'observe_files') as verify, contextlib.redirect_stdout(buf)):
                self.assertEqual(d.main('observe'), 1)
            verify.assert_not_called()
            self.assertEqual(json.loads(buf.getvalue())['status'], status)
            self.assertNotIn('do not print', buf.getvalue())

    def test_reader_step_requires_successful_audit_in_deployed_mode(self):
        raw = (ROOT / '.github/workflows/oac-private-preview.yml').read_text(encoding='utf-8')
        before, after = raw.split('run: python -I -B tools/oac_deployed_preview.py audit')
        self.assertNotIn('secrets.', before)
        self.assertIn("if: env.OBSERVATION != 'current'", before)
        self.assertIn("if: env.OBSERVATION != 'inspect_deployed'", after)
        self.assertNotIn('continue-on-error', raw)
        self.assertNotIn('GH_TOKEN', after)
        self.assertEqual(raw.count('secrets.'), 1)


if __name__ == '__main__':
    unittest.main()
