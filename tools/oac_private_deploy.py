# SPDX-License-Identifier: Apache-2.0
"""Publish a reviewed source only to the existing private OAC Docker Space."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
SPACE = ROOT / 'spaces/oac-system-health-lab'
sys.path[:0] = [str(SPACE), str(ROOT / 'tools'), str(ROOT)]
from publish_space import TARGET, SOURCE_VARIABLE, validate_space_readme, verify_entitlement, verify_hardware
from verify_release import verify_release, verify_v2_release
from verify_oac_private_space import Hub, expected_files
from scripts.check_estate_visibility import load_policy

REPO = 'szl-holdings/szl-forge'
WORKFLOW = REPO + '/.github/workflows/oac-private-deploy.yml@refs/heads/main'
ORIGINAL = 'bcd464e8d7d9bf5dcd1125c954771f53a4038c67'


def require(value):
    if not value:
        raise ValueError('private deployment refused')


def revision(value):
    require(isinstance(value, str) and re.fullmatch('[a-f0-9]{40}', value))
    return value


def current(source):
    env = os.environ
    require(env.get('GITHUB_REF_PROTECTED') == 'true' and env.get('GITHUB_RUN_ATTEMPT') == '1'
            and env.get('GITHUB_REPOSITORY') == REPO and env.get('GITHUB_REF') == 'refs/heads/main'
            and env.get('GITHUB_EVENT_NAME') == 'workflow_dispatch'
            and env.get('GITHUB_WORKFLOW_REF') == WORKFLOW
            and env.get('GITHUB_SHA') == env.get('REVIEWED_SOURCE') == revision(source))
    latest = subprocess.check_output(
        ['gh', 'api', 'repos/' + REPO + '/commits/main', '--jq', '.sha'],
        text=True, timeout=15, stderr=subprocess.DEVNULL).strip()
    require(latest == source)


def package(source):
    # Exact checked-out tree, both immutable historical revisions and pinned release bytes.
    allowed, pending = load_policy(json.loads(
        (ROOT / 'publishing/estate-visibility-policy.json').read_text(encoding='utf-8')))
    for key in ('space/' + TARGET, 'model/SZLHOLDINGS/oac-system-health-v1',
                'model/SZLHOLDINGS/oac-ops-health-v2'):
        require(key in pending and key not in allowed)
    for verify in (verify_release, verify_v2_release):
        require(verify(SPACE, ROOT)['status'] == 'PASS')
    files = expected_files(source)
    require(validate_space_readme(files['README.md'])['state'] == 'VALIDATED')
    return files


def identity(api, parent):
    info = api.space_info(TARGET)
    require(info.id == TARGET and info.sha == revision(parent) and info.sdk == 'docker'
            and info.private is True and info.disabled is False)
    return info


def hardware(api):
    runtime = api.get_space_runtime(TARGET)
    verify_hardware(runtime, running=True)
    raw = runtime.raw
    require(raw.get('devMode') is False and raw['hardware']['requested'] == 'cpu-basic'
            and raw['hardware']['current'] == 'cpu-basic' and raw.get('storage') is None)


def inventory(api, parent, files):
    names = api.list_repo_files(repo_id=TARGET, repo_type='space', revision=parent)
    require(len(names) == len(set(names))
            and set(names) in (set(files), set(files) | {'.gitattributes'}))


def compare(api, parent, files):
    inventory(api, parent, files)
    hub = Hub(api.token, parent)
    for path, data in sorted(files.items()):
        require(hub.read(path) == data)
    identity(api, parent)


def variable(api):
    item = api.get_space_variables(repo_id=TARGET)[SOURCE_VARIABLE]
    return revision(item.get('value') if isinstance(item, dict) else item.value)


def deploy(api, source, parent, prior, mode, files, add, receipt):
    require(mode in ('inspect', 'deploy', 'resume'))
    require(mode != 'deploy' or parent == ORIGINAL)
    current(source)
    identity(api, parent)
    verify_entitlement(api.whoami())
    hardware(api)
    api.auth_check(repo_id=TARGET, repo_type='space', write=True)
    inventory(api, parent, files)
    require(variable(api) == revision(prior))
    identity(api, parent)
    receipt.update(status='PREFLIGHT_PASSED', owned_files=len(files))
    if mode == 'inspect':
        return
    head = parent
    if mode == 'deploy':
        operations = [add(path_in_repo=name, path_or_fileobj=data)
                      for name, data in sorted(files.items())]
        current(source)
        identity(api, parent)
        receipt.update(status='COMMIT_ATTEMPTED')
        commit = api.create_commit(repo_id=TARGET, repo_type='space', operations=operations,
                                   parent_commit=parent,
                                   commit_message='deploy: reviewed private OAC preview ' + source[:12])
        head = revision(commit.oid)
        receipt.update(status='COMMITTED', hub_revision=head)
    # Recovery binds an exact reviewed child and all bytes. Never re-send a commit.
    compare(api, head, files)
    current(source)
    require(variable(api) == prior)
    identity(api, head)
    if prior != source:
        receipt.update(status='SETTING_REVISION')
        api.add_space_variable(repo_id=TARGET, key=SOURCE_VARIABLE, value=source)
    require(variable(api) == source)
    receipt.update(status='AWAITING_PRIVATE_RUNTIME')
    deadline = time.monotonic() + 780
    while time.monotonic() < deadline:
        info = identity(api, head)
        runtime = info.runtime
        if runtime is not None and runtime.raw.get('stage') == 'RUNNING' and runtime.raw.get('sha') == head:
            break
        time.sleep(10)
    else:
        raise ValueError('private runtime not confirmed')
    hardware(api)
    current(source)
    require(variable(api) == source)
    compare(api, head, files)
    receipt.update(status='PRIVATE_CONTENT_VERIFIED', hub_revision=head)


def main():
    result = dict(status='REFUSED', private_runtime_probe_passed=False,
                  clinical_use_authorized=False, production_promotion_allowed=False)
    try:
        from huggingface_hub import CommitOperationAdd, HfApi
        from acquire_hf_publisher_token import select_credential
        env = os.environ
        source = revision(env['REVIEWED_SOURCE'])
        parent = revision(env['REVIEWED_PARENT'])
        prior = revision(env['REVIEWED_VARIABLE'])
        mode = env['ACTION']
        current(source)
        files = package(source)
        token, _, _ = select_credential(resource=None, target_repo=TARGET, target_type='space',
                                         allow_create=False, environment=env)
        result.update(source=source, reviewed_parent=parent)
        deploy(HfApi(token=token), source, parent, prior, mode, files, CommitOperationAdd, result)
        result['complete'] = True
        return 0
    except (Exception, SystemExit):
        result['complete'] = False
        return 1
    finally:
        print(json.dumps(result, sort_keys=True))


if __name__ == '__main__':
    sys.exit(main())
