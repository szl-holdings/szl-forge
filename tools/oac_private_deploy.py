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


def runtime_client(receipt, *, transport=None):
    import httpx

    def limit(request):
        url = request.url
        require((url.scheme, url.host, url.port) == ('https', 'huggingface.co', None))
        if request.method in ('GET', 'HEAD'):
            return
        require(request.method == 'POST' and str(url) == 'https://huggingface.co/api/spaces/' + TARGET + '/restart'
                and receipt.get('phase') == 'start_requested' and receipt.get('start_requested') is True
                and not receipt.get('start_sent'))
        # One permit per invocation, including when the SDK refreshes its client.
        receipt['start_sent'] = True

    def reject_redirect(response):
        if 300 <= response.status_code < 400:
            response.raise_for_status()

    return httpx.Client(follow_redirects=False, timeout=15.0, transport=transport,
                        event_hooks={'request': [limit], 'response': [reject_redirect]})


def checked_stage(raw, parent, allowed):
    """Permit only a private CPU Basic deployment, including during cold start."""
    require(isinstance(raw, dict) and raw.get('devMode') is False
            and raw.get('storage') is None and not raw.get('volumes'))
    stage = raw.get('stage')
    require(stage in ('SLEEPING', 'APP_STARTING', 'RUNNING_APP_STARTING', 'RUNNING')
            and stage in allowed)
    hw = raw.get('hardware')
    require(isinstance(hw, dict) and hw.get('requested') == 'cpu-basic')
    if stage == 'RUNNING':
        require(raw.get('sha') == parent and hw.get('current') == 'cpu-basic')
    else:
        # An inactive Space can have no assigned container. Never accept a conflicting one.
        require(raw.get('sha') in (None, parent) and hw.get('current') in (None, 'cpu-basic'))
    return stage


def runtime_state(api, parent, allowed):
    identity(api, parent)
    runtime = api.get_space_runtime(TARGET)
    verify_hardware(runtime, running=False)
    return checked_stage(runtime.raw, parent, allowed)


def startup_ready(api, parent, receipt):
    """Observe startup progress only. Never grant a pass from partial provider data."""
    receipt.update(phase='observe_startup', observed_stage='PENDING')
    runtime = identity(api, parent).runtime
    if runtime is None:
        return False
    raw = runtime.raw
    require(isinstance(raw, dict))
    stage = raw.get('stage')
    known = ('SLEEPING', 'BUILDING', 'RUNNING_BUILDING', 'APP_STARTING',
             'RUNNING_APP_STARTING', 'RUNNING')
    if stage not in known:
        receipt['observed_stage'] = 'UNEXPECTED'
        raise ValueError('unexpected startup stage')
    receipt['observed_stage'] = stage
    verify_hardware(runtime, running=False)
    require(raw.get('devMode') is None or raw['devMode'] is False)
    require(raw.get('storage') is None and not raw.get('volumes')
            and raw.get('sha') in (None, parent))
    hw = raw.get('hardware')
    if hw is not None:
        require(isinstance(hw, dict) and hw.get('requested') in (None, 'cpu-basic')
                and hw.get('current') in (None, 'cpu-basic'))
    # Use the same launch signal as the existing content publisher. A second
    # independent runtime read must still pass all strict checks before success.
    return stage == 'RUNNING' and raw.get('sha') == parent


def reviewed_runtime(source, parent, prior, files):
    import oac_deployed_preview as proof

    record = json.loads(proof.RECORD.read_text(encoding='utf-8'))
    proof.pin(record, parent)
    require(record['source'] == prior and proof.package(record, source) == files)
    proof.validate_deployment(record, proof.github('actions/runs/' + str(record['run_id'])),
                              proof.github('actions/jobs/' + str(record['job_id'])))


def runtime_operation(api, source, parent, prior, mode, files, receipt):
    """Hub-only runtime check or one manual start. Never send a publisher to the app."""
    require(mode in ('inspect_runtime', 'wake_sleeping'))
    receipt.update(phase='verify_record', start_requested=False, content_changed=False,
                   application_verified=False, visibility_change_authorized=False)
    current(source)
    reviewed_runtime(source, parent, prior, files)
    receipt.update(phase='verify_private_cpu')
    verify_entitlement(api.whoami())
    stage = runtime_state(api, parent, ('SLEEPING', 'RUNNING'))
    receipt.update(phase='check_binding_and_bytes', initial_stage=stage)
    require(variable(api) == prior)
    compare(api, parent, files)
    current(source)
    require(variable(api) == prior)
    require(runtime_state(api, parent, (stage,)) == stage)
    receipt.update(owned_files=len(files), phase='runtime_checked', observed_stage=stage)
    if mode == 'inspect_runtime' or stage == 'RUNNING':
        receipt.update(status='PRIVATE_RUNTIME_INVENTORY_VERIFIED')
        return

    # A Space restart has no provider-side conditional flag. Never retry it, or
    # restart a paused, building, running, changed or otherwise ambiguous target.
    api.auth_check(repo_id=TARGET, repo_type='space', write=True)
    receipt.update(phase='before_start')
    current(source)
    require(variable(api) == prior)
    runtime_state(api, parent, ('SLEEPING',))
    receipt.update(phase='start_requested', start_requested=True)
    api.restart_space(repo_id=TARGET, factory_reboot=False)
    receipt.update(phase='waiting_for_cpu')
    deadline = time.monotonic() + 240
    while time.monotonic() < deadline:
        if startup_ready(api, parent, receipt):
            break
        time.sleep(8)
    else:
        raise ValueError('runtime start unconfirmed')
    receipt.update(phase='verify_started_cpu')
    runtime_state(api, parent, ('RUNNING',))
    receipt.update(phase='verify_started_content')
    current(source)
    compare(api, parent, files)
    require(variable(api) == prior)
    runtime_state(api, parent, ('RUNNING',))
    current(source)
    receipt.update(phase='runtime_checked', status='PRIVATE_CPU_RUNNING')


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
        if mode in ('inspect_runtime', 'wake_sleeping'):
            from huggingface_hub import set_client_factory
            set_client_factory(lambda: runtime_client(result))
        token, _, _ = select_credential(resource=None, target_repo=TARGET, target_type='space',
                                         allow_create=False, environment=env)
        result.update(source=source, reviewed_parent=parent)
        api = HfApi(token=token)
        if mode in ('inspect_runtime', 'wake_sleeping'):
            runtime_operation(api, source, parent, prior, mode, files, result)
        else:
            deploy(api, source, parent, prior, mode, files, CommitOperationAdd, result)
        result['complete'] = True
        return 0
    except (Exception, SystemExit):
        result['complete'] = False
        return 1
    finally:
        print(json.dumps(result, sort_keys=True))


if __name__ == '__main__':
    sys.exit(main())
