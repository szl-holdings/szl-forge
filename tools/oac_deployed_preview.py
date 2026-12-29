# SPDX-License-Identifier: Apache-2.0
"""Observe the reviewed private deployment across unrelated Forge changes."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import verify_oac_private_space as preview
from verify_oac_private_space import REPO, require

RECORD = ROOT / 'publishing/oac-private-deployment.json'
WORKFLOW = '.github/workflows/oac-private-deploy.yml'
WORKFLOW_ID = 472366688
SPACE = 'spaces/oac-system-health-lab'


def number(value):
    return type(value) is int and value > 0


def pin(record, parent):
    require(record['schema'] == 'szl.oac-private-deployment/v1')
    for key in ('run_id', 'job_id', 'file_count'):
        require(number(record[key]))
    for sha in (record['source'], record['space_tree'], parent):
        require(isinstance(sha, str) and re.fullmatch('[0-9a-f]{40}', sha))
    require(hashlib.sha256(parent.encode('ascii')).hexdigest() == record['hub_sha256'])


def validate_run(run, source):
    if not isinstance(run, dict):
        raise ValueError('run must be a dict')
    if not isinstance(source, str) or len(source) != 40 or any(c not in '0123456789abcdef' for c in source):
        raise ValueError('invalid source')
    run_id = run.get('id')
    if not number(run_id):
        raise ValueError('invalid id')
    if run.get('status') != 'completed' or run.get('conclusion') != 'success':
        raise ValueError('run not completed successfully')
    if (type(run.get('run_attempt')) is not int or run['run_attempt'] != 1
            or run.get('event') != 'workflow_dispatch'):
        raise ValueError('invalid attempt or event')
    if run.get('head_branch') != 'main' or run.get('head_sha') != source:
        raise ValueError('invalid branch or sha')
    repository = run.get('repository')
    if not isinstance(repository, dict) or repository.get('full_name') != REPO:
        raise ValueError('invalid repository')
    if run.get('path') != WORKFLOW or run.get('workflow_id') != WORKFLOW_ID:
        raise ValueError('invalid workflow')


def validate_deployment(record, run, job):
    validate_run(run, record['source'])
    require(run['id'] == record['run_id'] and run['head_repository']['full_name'] == REPO)
    for key, value in {'id': record['job_id'], 'run_id': record['run_id'], 'run_attempt': 1,
                       'head_branch': 'main', 'head_sha': record['source'], 'name': 'private',
                       'status': 'completed', 'conclusion': 'success'}.items():
        require(type(job.get(key)) is type(value) and job[key] == value)
    require(any(s['name'] == 'Inspect or publish private content without changing access'
                and s['status'] == 'completed' and s['conclusion'] == 'success' for s in job['steps']))


def output(*args):
    return subprocess.check_output(args, cwd=ROOT, text=True, timeout=25,
                                   stderr=subprocess.DEVNULL).strip()


def github(path):
    return json.loads(output('gh', 'api', 'repos/' + REPO + '/' + path))


def package(record, current):
    source = record['source']
    require(output('git', 'rev-parse', '--is-shallow-repository') == 'false')
    require(output('git', 'rev-parse', 'HEAD') == current)
    output('git', 'merge-base', '--is-ancestor', source, current)
    for sha in (current, source):
        require(output('git', 'rev-parse', sha + ':' + SPACE) == record['space_tree'])
    files = preview.expected_files(current)
    require(len(files) == record['file_count'])
    return files


def context(env):
    require(env.get('GITHUB_REPOSITORY') == REPO and env.get('GITHUB_REF_PROTECTED') == 'true'
            and env.get('GITHUB_REF') == 'refs/heads/main' and env.get('GITHUB_RUN_ATTEMPT') == '1'
            and env.get('GITHUB_EVENT_NAME') == 'workflow_dispatch'
            and env.get('GITHUB_WORKFLOW_REF') == preview.WORKFLOW)
    current, parent = env.get('GITHUB_SHA', ''), env.get('REVIEWED_SPACE_PARENT', '')
    require(re.fullmatch('[0-9a-f]{40}', current) and current == env.get('REVIEWED_SOURCE'))
    record = json.loads(RECORD.read_text(encoding='utf-8'))
    pin(record, parent)
    return record, current, parent


def audit(record, current):
    require(github('commits/main')['sha'] == current)
    run = github('actions/runs/' + str(record['run_id']))
    job = github('actions/jobs/' + str(record['job_id']))
    validate_deployment(record, run, job)
    files = package(record, current)
    anonymous = preview.live.Transport(preview.live.DEFAULT_ORIGIN)
    paths = ('/health', '/readyz', '/api/v2/readyz', '/api/build-info')
    for path in paths:
        require(anonymous.request('GET', path).status in (401, 403, 404))
    require(github('commits/main')['sha'] == current)
    return {**preview.summary('DEPLOYMENT_RECORD_MATCHED'), 'checkout_files': len(files),
            'anonymous_routes_denied': len(paths), 'private_runtime_probe_passed': False}


def measure(phase):
    token = os.environ.pop('OAC_SPACE_READ_TOKEN', '')
    record, current, parent = context(os.environ)
    mode = os.environ.get('OBSERVATION')
    require(mode in ('inspect_deployed', 'verify_deployed'))
    if phase == 'audit':
        require(not token)
        return audit(record, current)
    require(phase == 'observe' and mode == 'verify_deployed' and not os.environ.get('GH_TOKEN'))
    require(os.environ.get('DEPLOYMENT_AUDIT') == 'success')
    if not token:
        return preview.summary('READER_MISSING')
    files = package(record, current)
    return preview.observe_files(record['source'], parent, preview.Hub(token, parent),
                                 preview.ReaderTransport(token), files)


def main(phase):
    try:
        result = measure(phase)
    except Exception:
        result = preview.summary('HOLD')
    print(json.dumps(result, sort_keys=True))
    return 0 if result['status'] in ('DEPLOYMENT_RECORD_MATCHED', 'VERIFIED_PRIVATE_PREVIEW') else 1


if __name__ == '__main__':
    sys.exit(main(sys.argv[1]))
